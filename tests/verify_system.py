"""
End-to-end verification suite for ANPR Guard:
  1. Nepali plate grammar snapping, signboard rejection, and consensus logic
  2. AES-256-GCM AEAD encryption, PBKDF2 authentication, and MongoDB HMAC integrity
  3. FastAPI server endpoints, static UI assets, and SessionManager pipeline execution

Usage:
    .venv\\Scripts\\python.exe tests\\verify_system.py
"""

import json
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import uvicorn  # noqa: E402

import config  # noqa: E402
from core.database import PlateDatabase  # noqa: E402
from core.security import AuthManager, CipherManager  # noqa: E402
from core.vehicle_record import VehicleRecord  # noqa: E402
from ocr.fast_plate_ocr import FastPlateReader, classify_plate_read, snap_to_plate_grammar  # noqa: E402
from ocr.text_normalize import clean_raw_reading  # noqa: E402
from server import app  # noqa: E402


def test_plate_grammar_and_signboards():
    # Valid zonal & provincial plates
    assert snap_to_plate_grammar("BA1HA4099") == ("BA1HA4099", True)
    assert snap_to_plate_grammar("BA7CHA5183") == ("BA7CHA5183", True)
    assert snap_to_plate_grammar("BA1HA4O99") == ("BA1HA4099", True)
    assert snap_to_plate_grammar("002JA8480") == ("002JA8480", True)
    assert classify_plate_read("BA21CHA1710") == "full"
    assert classify_plate_read("BATHA4099") == "full"
    assert snap_to_plate_grammar("BATHA4099") == ("BA1HA4099", True)
    assert classify_plate_read("XXKA4162") == "digits"

    # Devanagari transliteration
    cleaned = clean_raw_reading("बा ७ च ५१८३", 4, 15)
    assert cleaned == "BA7CHA5183", f"unexpected transliteration: {cleaned}"

    # Signboard & long-word noise filtering
    class _DummyReader:
        min_length = 3
        max_length = 11
        _score_lines = FastPlateReader._score_lines

    dummy = _DummyReader()
    for noise in ("SANANGANGA997", "2SINAMANGAL", "SAMA99", "NAGARPALIKA", "BAHC462MAIT"):
        assert dummy._score_lines([(noise, 0.90)]) is None, f"failed to filter noise: {noise}"

    # Full, 3-digit half-plate, and consensus upgrade checks
    rec = VehicleRecord(track_id=1)
    assert rec.update_plate("399", 0.45) is True
    assert rec.update_plate("4099", 0.50) is True
    assert rec.update_plate("BA1HA4099", 0.65) is True
    assert rec.best_plate_text == "BA1HA4099"
    assert rec.plate_quality == "full"
    print("[PASS] Plate grammar, Devanagari transliteration, signboard filter, half/full consensus")


def test_security_and_mongodb():
    with tempfile.TemporaryDirectory() as tmp:
        cipher = CipherManager(os.path.join(tmp, ".test_aes256.key"))
        ct = cipher.encrypt_text("BA1HA4099")
        assert ct != "BA1HA4099" and cipher.decrypt_text(ct) == "BA1HA4099"

        blob = b"\xff\xd8\xff\xe0TESTJPEGDATA"
        enc_blob = cipher.encrypt_bytes(blob)
        assert enc_blob.startswith(b"V2GCM")
        assert cipher.decrypt_bytes(enc_blob) == blob

        auth = AuthManager(cipher, auth_path=os.path.join(tmp, ".test_auth.json"))
        auth.set_password("StrongPass#2026", "operator1")
        assert auth.is_enabled()
        assert auth.verify_password("StrongPass#2026", "127.0.0.1")
        assert not auth.verify_password("wrongpass", "127.0.0.1")
        tok = auth.create_session_token("operator1")
        assert auth.verify_session_token(tok) is True
        assert auth.verify_session_token(tok + "tamper") is False

    # Verify live MongoDB connection info and isolated scratch DB CRUD + integrity
    live_db = PlateDatabase()
    conn = live_db.get_connection_info()
    assert conn["mongo_connected"], f"MongoDB not connected: {conn}"
    live_integrity = live_db.verify_integrity()
    assert live_integrity["verified"], f"Live DB integrity failed: {live_integrity}"

    snap_name = "__verify_test_snap.jpg.enc"
    live_db.save_snapshot(snap_name, b"\xff\xd8\xff\xe0VERIFY", "image/jpeg")
    dec, mime = live_db.read_snapshot(snap_name)
    assert dec == b"\xff\xd8\xff\xe0VERIFY" and mime == "image/jpeg"
    live_db.active.snapshots.delete_one({"filename": snap_name})
    print(f"[PASS] AES-256-GCM cipher, PBKDF2 auth, and MongoDB ({conn['database']}) integrity")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(url: str, payload: dict = None):
    if payload is None:
        with _LOCAL_OPENER.open(url, timeout=5) as r:
            return r.status, json.loads(r.read())
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _LOCAL_OPENER.open(req, timeout=10) as r:
        return r.status, json.loads(r.read())


def test_fastapi_and_pipeline():
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    uv_srv = uvicorn.Server(uv_cfg)
    uv_srv.install_signal_handlers = lambda: None
    t = threading.Thread(target=uv_srv.run, daemon=True)
    t.start()
    try:
        for _ in range(120):
            try:
                code, health = _http_json(f"{base}/api/health")
                if code == 200 and health.get("model_status") == "ready":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        code, health = _http_json(f"{base}/api/health")
        assert code == 200 and health["model_status"] == "ready"

        with _LOCAL_OPENER.open(f"{base}/", timeout=5) as r:
            assert r.status == 200
        with _LOCAL_OPENER.open(f"{base}/static/app.js?v=7", timeout=5) as r:
            assert r.status == 200

        _, ml_st = _http_json(f"{base}/api/ml/status")
        assert ml_st["cpu_cores"] >= 1 and "gpu_available" in ml_st

        _, sec = _http_json(f"{base}/api/security/status")
        assert sec["integrity"]["verified"] is True
        assert sec["connection"]["mongo_connected"] is True

        code, cfg = _http_json(f"{base}/api/config", {"perf_mode": "auto"})
        assert code == 200 and cfg["state"]["config"]["perf_mode"] == "auto"

        code, start = _http_json(
            f"{base}/api/session/start",
            {
                "source_type": "file",
                "source": "video2.mp4",
                "camera_id": "CAM-VERIFY",
                "loop": False,
                "record": False,
            },
        )
        assert code == 200 and start["ok"] is True

        for _ in range(30):
            _, state_wrap = _http_json(f"{base}/api/state")
            if state_wrap["state"]["status"] not in ("starting", "running"):
                break
            time.sleep(0.2)
        st = _http_json(f"{base}/api/state")[1]["state"]
        assert st["status"] == "idle", f"unexpected session status: {st}"
        assert st["frames_processed"] > 0
    finally:
        uv_srv.should_exit = True
        t.join(timeout=8.0)

    print("[PASS] FastAPI endpoints, static UI, and SessionManager pipeline run")


if __name__ == "__main__":
    test_plate_grammar_and_signboards()
    test_security_and_mongodb()
    test_fastapi_and_pipeline()
    print("\nALL SYSTEM VERIFICATION CHECKS PASSED!")
