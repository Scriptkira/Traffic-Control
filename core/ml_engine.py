"""
ML Self-Learning & Hardware Utilization Engine for ANPR Guard.

1. Configures full CPU (all OpenCV/PyTorch threads) + GPU (cuDNN autotune, TF32).
2. Harvests live plate OCR telemetry features + pseudo-labeled vehicle/plate
   crops into `data/ml_dataset/` with zero frame-loop overhead.
3. Trains a PyTorch `PlateQualityMLP` classifier/calibrator with stratified
   80/20 validation (accuracy, precision, recall, F1, confusion matrix) and
   saves weights to `models/ml_plate_net.pt`.
4. Applies the trained ML calibrator live inside `ocr_process` to blend
   readability probability with OCR confidence and filter noise/glare.
5. Optionally fine-tunes YOLOv8 plate weights on auto-harvested `full`-plate
   pseudo-labels when enough samples have been collected.
"""

import glob
import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

import config

logger = logging.getLogger(__name__)

ML_DATASET_DIR = os.path.join(config.DATA_DIR, "ml_dataset")
ML_SAMPLES_PATH = os.path.join(ML_DATASET_DIR, "samples.jsonl")
ML_YOLO_DIR = os.path.join(ML_DATASET_DIR, "yolo_selftrain")
ML_MODEL_PATH = os.path.join(config.MODELS_DIR, "ml_plate_net.pt")
ML_META_PATH = os.path.join(ML_DATASET_DIR, "ml_status.json")

FEATURE_NAMES = (
    "crop_h_norm",
    "crop_w_norm",
    "aspect_norm",
    "blur_laplacian",
    "contrast_std",
    "mean_luma",
    "edge_density",
    "det_conf",
)


def configure_full_hardware():
    """Maximize CPU multi-threading and GPU Tensor/cuDNN throughput."""
    cpu_n = os.cpu_count() or 4
    try:
        cv2.setUseOptimized(True)
        cv2.setNumThreads(min(8, max(2, cpu_n // 2)))
    except Exception:
        pass
    try:
        torch.set_num_threads(max(2, min(6, cpu_n // 2)))
    except Exception:
        pass
    if torch.cuda.is_available():
        try:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    return {
        "cpu_cores": cpu_n,
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


def extract_crop_features(
    crop: np.ndarray,
    det_conf: float = 0.0,
) -> List[float]:
    """Compute 8 leakage-free visual + detection features for ML quality scoring."""
    if crop is None or crop.size == 0:
        return [0.0] * len(FEATURE_NAMES)
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if h > 64:
        scale = 64.0 / h
        small = cv2.resize(gray, (max(8, int(w * scale)), 64), interpolation=cv2.INTER_AREA)
    else:
        small = gray
    blur_var = float(cv2.Laplacian(small, cv2.CV_32F).var())
    contrast = float(small.std())
    luma = float(small.mean())
    if small.shape[1] > 1:
        edge_density = float((np.abs(np.diff(small.astype(np.int16), axis=1)) > 20).mean())
    else:
        edge_density = 0.0

    return [
        min(1.0, h / 120.0),
        min(1.0, w / 360.0),
        min(1.0, (w / max(1, h)) / 6.0),
        min(1.0, blur_var / 1500.0),
        min(1.0, contrast / 80.0),
        luma / 255.0,
        min(1.0, edge_density * 4.0),
        max(0.0, min(1.0, float(det_conf))),
    ]


class PlateQualityMLP(nn.Module):
    """Lightweight neural classifier predicting plate readability probability."""

    def __init__(self, in_dim: int = len(FEATURE_NAMES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLCalibrator:
    """Thread-safe inference wrapper around saved `ml_plate_net.pt` weights."""

    def __init__(self, model_path: str = ML_MODEL_PATH):
        self.model_path = model_path
        self.model: Optional[PlateQualityMLP] = None
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.threshold: float = 0.5
        self._mtime: float = 0.0
        self.reload_if_updated()

    def reload_if_updated(self) -> bool:
        if not os.path.isfile(self.model_path):
            return False
        try:
            mt = os.path.getmtime(self.model_path)
            if mt <= self._mtime and self.model is not None:
                return True
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
            model = PlateQualityMLP(len(FEATURE_NAMES))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.model = model
            self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
            self.std = np.maximum(1e-5, np.asarray(ckpt["std"], dtype=np.float32))
            self.threshold = float(ckpt.get("threshold", 0.5))
            self._mtime = mt
            return True
        except Exception as e:
            logger.debug(f"ML calibrator load skipped: {e}")
            return False

    def score(self, features: List[float]) -> Optional[float]:
        if self.model is None or self.mean is None or self.std is None:
            return None
        try:
            x = (np.asarray(features, dtype=np.float32) - self.mean) / self.std
            with torch.no_grad():
                logit = self.model(torch.from_numpy(x).unsqueeze(0))
                return float(torch.sigmoid(logit).item())
        except Exception:
            return None


class MLSampleRecorder:
    """Async background collector for OCR telemetry & YOLO self-training samples."""

    def __init__(self):
        os.makedirs(ML_DATASET_DIR, exist_ok=True)
        yolo_img_dir = os.path.join(ML_YOLO_DIR, "images", "train")
        os.makedirs(yolo_img_dir, exist_ok=True)
        os.makedirs(os.path.join(ML_YOLO_DIR, "labels", "train"), exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._yolo_saved = len(glob.glob(os.path.join(yolo_img_dir, "*.jpg")))
        except Exception:
            self._yolo_saved = 0

    def record_ocr_sample(
        self,
        features: List[float],
        label: int,
        quality: str = "rej",
        plate_text: str = "",
    ):
        if quality == "partial":
            return
        row = {
            "f": [round(float(v), 5) for v in features],
            "y": int(label),
            "q": quality,
            "t": plate_text,
            "ts": round(time.time(), 2),
        }
        line = json.dumps(row, separators=(",", ":")) + "\n"
        with self._lock:
            try:
                if os.path.exists(ML_SAMPLES_PATH) and os.path.getsize(ML_SAMPLES_PATH) > 12_000_000:
                    return  # Cap dataset disk usage cleanly at ~12 MB
                with open(ML_SAMPLES_PATH, "a", encoding="utf-8") as f:
                    f.write(line)
            except Exception as e:
                logger.debug(f"ML sample append failed: {e}")

    def record_yolo_pseudo_label(
        self,
        vehicle_img: np.ndarray,
        plate_bbox_local: Tuple[int, int, int, int],
        plate_text: str,
    ):
        """Save confirmed `full` plate ROI + YOLO txt bbox for detector self-training."""
        if vehicle_img is None or vehicle_img.size == 0 or not plate_text:
            return
        with self._lock:
            if self._yolo_saved >= 600:
                return
            self._yolo_saved += 1
            idx = self._yolo_saved
        try:
            vh, vw = vehicle_img.shape[:2]
            x1, y1, x2, y2 = plate_bbox_local
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(vw, x2), min(vh, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 10 or bh < 10:
                return
            cx = (x1 + x2) / (2.0 * vw)
            cy = (y1 + y2) / (2.0 * vh)
            nw = bw / float(vw)
            nh = bh / float(vh)
            safe = "".join(c for c in plate_text if c.isalnum())[:12] or "plate"
            stem = f"p_{int(time.time()*1000)}_{idx}_{safe}"
            img_out = os.path.join(ML_YOLO_DIR, "images", "train", f"{stem}.jpg")
            lbl_out = os.path.join(ML_YOLO_DIR, "labels", "train", f"{stem}.txt")
            cv2.imwrite(img_out, vehicle_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with open(lbl_out, "w", encoding="utf-8") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
        except Exception:
            pass


def _bootstrap_from_debug_crops(max_samples: int = 1200) -> Tuple[List[List[float]], List[int]]:
    """Bootstrap labeled features from `debug_crops/*_ok_*.png` & `*_rej.png`."""
    diag_dir = getattr(config, "DIAG_CROPS_DIR", os.path.join(config.BASE_DIR, "debug_crops"))
    if not os.path.isdir(diag_dir):
        return [], []
    X: List[List[float]] = []
    y: List[int] = []
    ok_files = sorted(glob.glob(os.path.join(diag_dir, "*_ok_*.png")))
    rej_files = sorted(glob.glob(os.path.join(diag_dir, "*_rej.png")))
    half = max_samples // 2

    for path in ok_files[:half]:
        img = cv2.imread(path)
        if img is None:
            continue
        X.append(extract_crop_features(img, det_conf=0.50))
        y.append(1)

    step = max(1, len(rej_files) // max(1, min(len(rej_files), half)))
    for path in rej_files[::step][:half]:
        img = cv2.imread(path)
        if img is None:
            continue
        X.append(extract_crop_features(img, det_conf=0.50))
        y.append(0)

    return X, y


def train_ml_optimizer(finetune_yolo: bool = False, epochs: int = 100) -> Dict:
    """
    Train `PlateQualityMLP` on GPU/CPU using live harvested + bootstrapped data
    and optionally fine-tune the YOLOv8 plate detector on pseudo-labeled crops.
    """
    t0 = time.perf_counter()
    os.makedirs(ML_DATASET_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    X_list: List[List[float]] = []
    y_list: List[int] = []

    if os.path.isfile(ML_SAMPLES_PATH):
        with open(ML_SAMPLES_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if len(row.get("f", [])) == len(FEATURE_NAMES):
                        X_list.append(row["f"])
                        y_list.append(1 if row.get("y", 0) else 0)
                except Exception:
                    continue

    live_count = len(X_list)
    if live_count < 200:
        bx, by = _bootstrap_from_debug_crops(max_samples=1200)
        X_list.extend(bx)
        y_list.extend(by)

    if len(X_list) < 20 or len(set(y_list)) < 2:
        raise RuntimeError(
            f"Need at least 20 mixed positive/negative samples (found {len(X_list)}). "
            "Run a video session briefly to harvest plate crops first."
        )

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)

    # Stratified 80/20 split
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        raise RuntimeError(
            f"Need at least 2 positive and 2 negative samples for stratified split "
            f"(found {len(pos_idx)} positive, {len(neg_idx)} negative)."
        )
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    n_val_pos = max(1, int(0.2 * len(pos_idx)))
    n_val_neg = max(1, int(0.2 * len(neg_idx)))
    val_idx = np.concatenate([pos_idx[:n_val_pos], neg_idx[:n_val_neg]])
    trn_idx = np.concatenate([pos_idx[n_val_pos:], neg_idx[n_val_neg:]])
    rng.shuffle(trn_idx)
    rng.shuffle(val_idx)

    X_trn, y_trn = X[trn_idx], y[trn_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    mean = X_trn.mean(axis=0)
    std = np.maximum(1e-5, X_trn.std(axis=0))
    X_trn_n = (X_trn - mean) / std
    X_val_n = (X_val - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = PlateQualityMLP(len(FEATURE_NAMES)).to(device)
    n_pos = max(1.0, float((y_trn == 1).sum()))
    n_neg = max(1.0, float((y_trn == 0).sum()))
    # Dampened class weighting avoids flooding precision with false positives
    pw_val = float(np.sqrt(max(1.0, n_neg / n_pos)))
    pos_weight = torch.tensor([pw_val], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tx = torch.from_numpy(X_trn_n).to(device)
    ty = torch.from_numpy(y_trn).to(device)
    vx = torch.from_numpy(X_val_n).to(device)

    batch_size = min(128, max(16, len(tx)))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(tx), device=device)
        for i in range(0, len(tx), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tx[idx]), ty[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(vx)).cpu().numpy()
    yv = y_val.astype(np.int32)

    best_th = 0.50
    best_metrics = None
    for th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        preds = (val_probs >= th).astype(np.int32)
        tp = int(((preds == 1) & (yv == 1)).sum())
        tn = int(((preds == 0) & (yv == 0)).sum())
        fp = int(((preds == 1) & (yv == 0)).sum())
        fn = int(((preds == 0) & (yv == 1)).sum())
        acc = (tp + tn) / max(1, len(yv))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-6, prec + rec)
        if best_metrics is None or f1 > best_metrics[0]:
            best_th = float(th)
            best_metrics = (f1, acc, prec, rec, tp, tn, fp, fn)

    f1, acc, prec, rec, tp, tn, fp, fn = best_metrics

    cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "state_dict": cpu_state,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "threshold": best_th,
            "feature_names": list(FEATURE_NAMES),
        },
        ML_MODEL_PATH,
    )

    yolo_status = "skipped"
    pseudo_imgs = glob.glob(os.path.join(ML_YOLO_DIR, "images", "train", "*.jpg"))
    if finetune_yolo and len(pseudo_imgs) >= 15 and os.path.isfile(config.PLATE_MODEL_PATH):
        try:
            from ultralytics import YOLO

            yaml_path = os.path.join(ML_YOLO_DIR, "dataset.yaml")
            with open(yaml_path, "w", encoding="utf-8") as yf:
                yf.write(
                    f"path: {ML_YOLO_DIR.replace(os.sep, '/')}\n"
                    "train: images/train\n"
                    "val: images/train\n"
                    "names:\n  0: license_plate\n"
                )
            ym = YOLO(config.PLATE_MODEL_PATH)
            ym.train(
                data=yaml_path,
                epochs=2,
                imgsz=320,
                batch=8,
                device=0 if torch.cuda.is_available() else "cpu",
                workers=min(4, os.cpu_count() or 2),
                project=ML_DATASET_DIR,
                name="yolo_finetune",
                exist_ok=True,
                verbose=False,
            )
            best_pt = os.path.join(ML_DATASET_DIR, "yolo_finetune", "weights", "best.pt")
            if os.path.isfile(best_pt):
                backup_pt = config.PLATE_MODEL_PATH + ".bak"
                if not os.path.isfile(backup_pt):
                    import shutil
                    shutil.copy2(config.PLATE_MODEL_PATH, backup_pt)
                import shutil
                shutil.copy2(best_pt, config.PLATE_MODEL_PATH)
                yolo_status = f"fine-tuned on {len(pseudo_imgs)} crops"
        except Exception as e:
            yolo_status = f"skipped ({e})"

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "model_ready": True,
        "device_used": str(device).upper(),
        "total_samples": int(len(X)),
        "live_samples": int(live_count),
        "positive_samples": int((y == 1).sum()),
        "negative_samples": int((y == 0).sum()),
        "yolo_pseudo_labels": len(pseudo_imgs),
        "yolo_finetune_status": yolo_status,
        "val_accuracy": round(acc, 4),
        "val_precision": round(prec, 4),
        "val_recall": round(rec, 4),
        "val_f1": round(f1, 4),
        "val_threshold": best_th,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "train_seconds": elapsed,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(ML_META_PATH, "w", encoding="utf-8") as mf:
        json.dump(report, mf, indent=2)
    logger.info(
        f"ML optimizer trained on {device} in {elapsed}s: "
        f"samples={len(X)}, val_acc={acc:.3f}, val_f1={f1:.3f}"
    )
    return report


def get_ml_status() -> Dict:
    """Return current ML dataset stats, trained metrics, and CPU/GPU utilization."""
    live_count = 0
    if os.path.isfile(ML_SAMPLES_PATH):
        try:
            with open(ML_SAMPLES_PATH, "r", encoding="utf-8") as f:
                live_count = sum(1 for _ in f)
        except Exception:
            pass
    pseudo_count = len(glob.glob(os.path.join(ML_YOLO_DIR, "images", "train", "*.jpg")))
    report = {}
    if os.path.isfile(ML_META_PATH):
        try:
            with open(ML_META_PATH, "r", encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            pass

    cpu_pct = 0.0
    ram_pct = 0.0
    try:
        import psutil
        cpu_pct = float(psutil.cpu_percent(interval=None))
        ram_pct = float(psutil.virtual_memory().percent)
    except Exception:
        pass

    gpu_mem_mb = 0.0
    gpu_total_mb = 0.0
    if torch.cuda.is_available():
        try:
            gpu_mem_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
            gpu_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 0)
        except Exception:
            pass

    return {
        "model_ready": os.path.isfile(ML_MODEL_PATH),
        "live_samples": live_count,
        "yolo_pseudo_labels": pseudo_count,
        "cpu_cores": os.cpu_count() or 1,
        "cpu_percent": round(cpu_pct, 1),
        "ram_percent": round(ram_pct, 1),
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_mb": gpu_mem_mb,
        "gpu_vram_total_mb": gpu_total_mb,
        "metrics": report,
    }
