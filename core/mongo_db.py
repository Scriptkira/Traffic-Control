"""
High-Security MongoDB Storage Backend for ANPR Guard.

Everything is stored inside MongoDB:
- plate_detections : AES-256-GCM encrypted plate text + HMAC-SHA256 hash chain
- snapshots        : AES-256-GCM encrypted binary image crops (JPEG/PNG)
- watchlist        : Flagged plate patterns for live BOLO alerts
- audit_logs       : Immutable security audit trail
- counters         : Atomic integer ID sequences
"""

import csv
import io
import logging
import threading
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from bson.binary import Binary
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument

from core.security import CipherManager, compute_row_hash

logger = logging.getLogger(__name__)


class MongoPlateDatabase:
    """Thread-safe high-security MongoDB backend."""

    def __init__(
        self,
        uri: str,
        db_name: str = "anpr_guard",
        cipher: Optional[CipherManager] = None,
        timeout_ms: int = 4000,
    ):
        self.uri = uri
        self.db_name = db_name
        self.cipher = cipher or CipherManager()
        self._lock = threading.Lock()

        kwargs = {
            "serverSelectionTimeoutMS": timeout_ms,
            "connectTimeoutMS": timeout_ms,
        }
        if "mongodb+srv://" in uri or "tls=true" in uri.lower():
            kwargs["tls"] = True

        self.client = MongoClient(uri, **kwargs)
        # Verify server connectivity & authentication upfront
        self.client.admin.command("ping")
        self.db = self.client[db_name]

        self.detections = self.db["plate_detections"]
        self.snapshots = self.db["snapshots"]
        self.watchlist = self.db["watchlist"]
        self.audit_logs = self.db["audit_logs"]
        self.counters = self.db["counters"]
        self._ensure_indexes()

    def _ensure_indexes(self):
        self.detections.create_index([("id", DESCENDING)], unique=True)
        self.detections.create_index(
            [("session_id", ASCENDING), ("track_id", ASCENDING)], unique=True
        )
        self.detections.create_index([("detected_at", DESCENDING)])
        self.snapshots.create_index([("filename", ASCENDING)], unique=True)
        self.watchlist.create_index([("id", DESCENDING)], unique=True)
        self.watchlist.create_index([("plate_pattern", ASCENDING)], unique=True)
        self.audit_logs.create_index([("id", DESCENDING)], unique=True)

    def _next_seq(self, name: str) -> int:
        doc = self.counters.find_one_and_update(
            {"_id": name},
            {"$inc": {"seq": 1}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
        return int(doc["seq"])

    def _last_hash(self) -> str:
        doc = self.detections.find_one(sort=[("id", DESCENDING)], projection={"row_hash": 1})
        return doc["row_hash"] if doc else ("0" * 64)

    def _decode_doc(self, doc: Dict) -> Dict:
        out = {
            "id": int(doc["id"]),
            "session_id": doc["session_id"],
            "detected_at": doc["detected_at"],
            "camera_id": doc["camera_id"],
            "source_name": doc["source_name"],
            "track_id": int(doc["track_id"]),
            "vehicle_class": doc.get("vehicle_class", "Vehicle"),
            "plate_text": self.cipher.decrypt_text(doc.get("plate_text_enc", "")),
            "quality": doc["quality"],
            "confidence": float(doc["confidence"]),
            "snapshot_file": doc.get("snapshot_file"),
            "prev_hash": doc["prev_hash"],
            "row_hash": doc["row_hash"],
        }
        return out

    # ── Detections ──────────────────────────────────────────────────

    def upsert_detection(
        self,
        session_id: str,
        camera_id: str,
        source_name: str,
        track_id: int,
        plate_text: str,
        quality: str,
        confidence: float,
        snapshot_file: Optional[str] = None,
        vehicle_class: str = "Vehicle",
    ) -> Dict:
        detected_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        enc_plate = self.cipher.encrypt_text(plate_text)

        with self._lock:
            existing = self.detections.find_one(
                {"session_id": session_id, "track_id": int(track_id)}
            )
            if existing:
                prev_hash = existing["prev_hash"]
                row_hash = compute_row_hash(
                    prev_hash, session_id, detected_at, camera_id,
                    int(track_id), plate_text, quality, float(confidence),
                    chain_key=self.cipher.chain_key,
                )
                snap = snapshot_file or existing.get("snapshot_file")
                self.detections.update_one(
                    {"_id": existing["_id"]},
                    {
                        "$set": {
                            "detected_at": detected_at,
                            "vehicle_class": vehicle_class,
                            "plate_text_enc": enc_plate,
                            "quality": quality,
                            "confidence": float(confidence),
                            "snapshot_file": snap,
                            "row_hash": row_hash,
                        }
                    },
                )
                self._rechain_from(int(existing["id"]))
                updated = self.detections.find_one({"id": int(existing["id"])})
                return self._decode_doc(updated)

            doc_id = self._next_seq("plate_detections")
            prev_hash = self._last_hash()
            row_hash = compute_row_hash(
                prev_hash, session_id, detected_at, camera_id,
                int(track_id), plate_text, quality, float(confidence),
                chain_key=self.cipher.chain_key,
            )
            doc = {
                "id": doc_id,
                "session_id": session_id,
                "detected_at": detected_at,
                "camera_id": camera_id,
                "source_name": source_name,
                "track_id": int(track_id),
                "vehicle_class": vehicle_class,
                "plate_text_enc": enc_plate,
                "quality": quality,
                "confidence": float(confidence),
                "snapshot_file": snapshot_file,
                "prev_hash": prev_hash,
                "row_hash": row_hash,
            }
            self.detections.insert_one(doc)
            return self._decode_doc(doc)

    def _rechain_from(self, start_id: int):
        docs = list(self.detections.find({"id": {"$gte": start_id}}).sort("id", ASCENDING))
        if not docs:
            return
        prev = docs[0]["row_hash"]
        for d in docs[1:]:
            plate = self.cipher.decrypt_text(d.get("plate_text_enc", ""))
            new_hash = compute_row_hash(
                prev, d["session_id"], d["detected_at"], d["camera_id"],
                int(d["track_id"]), plate, d["quality"], float(d["confidence"]),
                chain_key=self.cipher.chain_key,
            )
            self.detections.update_one(
                {"_id": d["_id"]},
                {"$set": {"prev_hash": prev, "row_hash": new_hash}},
            )
            prev = new_hash

    def verify_integrity(self) -> Dict:
        with self._lock:
            docs = list(self.detections.find().sort("id", ASCENDING))

        expected_prev = "0" * 64
        broken_ids: List[int] = []
        for d in docs:
            plate = self.cipher.decrypt_text(d.get("plate_text_enc", ""))
            if plate == "[DECRYPT_ERROR]" or d["prev_hash"] != expected_prev:
                broken_ids.append(int(d["id"]))
            else:
                expected_hash = compute_row_hash(
                    expected_prev, d["session_id"], d["detected_at"], d["camera_id"],
                    int(d["track_id"]), plate, d["quality"], float(d["confidence"]),
                    chain_key=self.cipher.chain_key,
                )
                if d["row_hash"] != expected_hash:
                    broken_ids.append(int(d["id"]))
            expected_prev = d["row_hash"]

        return {
            "verified": len(broken_ids) == 0,
            "total_records": len(docs),
            "tampered_ids": broken_ids,
            "backend": "MongoDB",
            "database": self.db_name,
            "encryption": "AES-256-GCM (AEAD)",
            "hash_chain": "HMAC-SHA256",
        }

    def query_detections(
        self,
        search: str = "",
        quality: str = "",
        session_id: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict]:
        filt: Dict = {}
        if quality.strip():
            filt["quality"] = quality.strip()
        if session_id.strip():
            filt["session_id"] = session_id.strip()

        fetch_limit = max(int(limit) + int(offset), 1000) if search.strip() else int(limit)
        fetch_skip = 0 if search.strip() else int(offset)

        with self._lock:
            cursor = (
                self.detections.find(filt)
                .sort("id", DESCENDING)
                .skip(fetch_skip)
                .limit(fetch_limit)
            )
            decoded = [self._decode_doc(d) for d in cursor]

        if search.strip():
            q = search.strip().upper()
            decoded = [
                r for r in decoded
                if q in f"{r['plate_text']} {r['camera_id']} {r['source_name']} {r.get('vehicle_class', '')}".upper()
            ]
            decoded = decoded[int(offset):int(offset) + int(limit)]
        return decoded

    def export_csv(self, search: str = "", quality: str = "") -> str:
        rows = self.query_detections(search=search, quality=quality, limit=10000, offset=0)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "ID", "Timestamp", "Camera", "Source", "Track ID",
            "Vehicle Class", "Plate Text", "Quality", "Confidence",
            "Snapshot", "Integrity Hash",
        ])
        for r in rows:
            writer.writerow([
                r["id"], r["detected_at"], r["camera_id"], r["source_name"],
                r["track_id"], r.get("vehicle_class", "Vehicle"), r["plate_text"],
                r["quality"], f"{r['confidence']:.3f}", r["snapshot_file"] or "",
                r["row_hash"][:16],
            ])
        return buf.getvalue()

    def clear_all(self):
        with self._lock:
            self.detections.delete_many({})
            self.snapshots.delete_many({})

    # ── Encrypted Snapshots inside MongoDB ──────────────────────────

    def save_snapshot(self, filename: str, raw_bytes: bytes, mime_type: str = "image/jpeg"):
        enc_blob = self.cipher.encrypt_bytes(raw_bytes)
        self.snapshots.update_one(
            {"filename": filename},
            {
                "$set": {
                    "filename": filename,
                    "mime_type": mime_type,
                    "data_enc": Binary(enc_blob),
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            },
            upsert=True,
        )

    def read_snapshot(self, filename: str) -> Optional[Tuple[bytes, str]]:
        doc = self.snapshots.find_one({"filename": filename})
        if not doc:
            return None
        try:
            raw = self.cipher.decrypt_bytes(bytes(doc["data_enc"]))
            return raw, doc.get("mime_type", "image/jpeg")
        except Exception:
            return None

    # ── Security Audit Logs ─────────────────────────────────────────

    def log_audit(self, actor: str, action: str, detail: str = ""):
        doc = {
            "id": self._next_seq("audit_logs"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "actor": actor,
            "action": action,
            "detail": detail[:500],
        }
        self.audit_logs.insert_one(doc)

    def get_audit_logs(self, limit: int = 50) -> List[Dict]:
        docs = self.audit_logs.find().sort("id", DESCENDING).limit(int(limit))
        return [
            {
                "id": int(d["id"]),
                "timestamp": d["timestamp"],
                "actor": d["actor"],
                "action": d["action"],
                "detail": d["detail"],
            }
            for d in docs
        ]

    # ── Watchlist / BOLO ────────────────────────────────────────────

    def list_watchlist(self) -> List[Dict]:
        docs = self.watchlist.find().sort("id", DESCENDING)
        return [
            {
                "id": int(d["id"]),
                "plate_pattern": d["plate_pattern"],
                "reason": d["reason"],
                "created_at": d["created_at"],
            }
            for d in docs
        ]

    def add_watchlist(self, plate_pattern: str, reason: str = "BOLO Alert") -> Dict:
        clean = "".join(c for c in plate_pattern.upper() if c.isalnum())
        if len(clean) < 3:
            raise ValueError("Plate pattern must contain at least 3 alphanumeric characters.")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        existing = self.watchlist.find_one({"plate_pattern": clean})
        if existing:
            self.watchlist.update_one(
                {"_id": existing["_id"]},
                {"$set": {"reason": (reason or "BOLO Alert").strip()[:120]}},
            )
            doc = self.watchlist.find_one({"_id": existing["_id"]})
        else:
            doc = {
                "id": self._next_seq("watchlist"),
                "plate_pattern": clean,
                "reason": (reason or "BOLO Alert").strip()[:120],
                "created_at": ts,
            }
            self.watchlist.insert_one(doc)
        return {
            "id": int(doc["id"]),
            "plate_pattern": doc["plate_pattern"],
            "reason": doc["reason"],
            "created_at": doc["created_at"],
        }

    def remove_watchlist(self, item_id: int):
        self.watchlist.delete_one({"id": int(item_id)})

    def match_watchlist(self, plate_text: str) -> Optional[str]:
        clean = "".join(c for c in (plate_text or "").upper() if c.isalnum())
        if not clean:
            return None
        for d in self.watchlist.find({}, {"plate_pattern": 1, "reason": 1}):
            pat = d["plate_pattern"]
            if pat == clean or (len(pat) >= 4 and pat in clean):
                return d["reason"]
        return None

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass
