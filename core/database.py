"""
Unified High-Security Database Facade for ANPR Guard.

Primary Backend  : MongoDB (MongoPlateDatabase) with SCRAM-SHA-256 / TLS
                   + application-level AES-256-GCM field & snapshot encryption
                   + HMAC-SHA256 tamper-evident hash chain.
Fallback Backend : Encrypted SQLite (when MongoDB is temporarily unreachable)
                   so live traffic monitoring never drops frames.
"""

import csv
import io
import json
import logging
import os
import re
import sqlite3
import threading
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import config
from core.mongo_db import MongoPlateDatabase
from core.security import CipherManager, compute_row_hash

logger = logging.getLogger(__name__)


class _SQLiteFallbackDatabase:
    """Encrypted SQLite fallback store matching MongoPlateDatabase API."""

    def __init__(self, db_path: str, cipher: CipherManager):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.cipher = cipher
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self):
        with self._lock:
            with self._connect() as conn:
                cols = [
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(plate_detections)").fetchall()
                ]
                if cols and "plate_text_enc" not in cols:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    conn.execute(
                        f"ALTER TABLE plate_detections RENAME TO plate_detections_legacy_{ts}"
                    )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS plate_detections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        detected_at TEXT NOT NULL,
                        camera_id TEXT NOT NULL,
                        source_name TEXT NOT NULL,
                        track_id INTEGER NOT NULL,
                        vehicle_class TEXT NOT NULL DEFAULT 'Vehicle',
                        plate_text_enc TEXT NOT NULL,
                        quality TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        snapshot_file TEXT,
                        prev_hash TEXT NOT NULL,
                        row_hash TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_session_track
                    ON plate_detections(session_id, track_id)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        action TEXT NOT NULL,
                        detail TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS watchlist (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        plate_pattern TEXT NOT NULL UNIQUE,
                        reason TEXT NOT NULL DEFAULT 'BOLO Alert',
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def _last_hash(self, conn: sqlite3.Connection) -> str:
        row = conn.execute(
            "SELECT row_hash FROM plate_detections ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return row["row_hash"] if row else ("0" * 64)

    def _decode_row(self, row: sqlite3.Row) -> Dict:
        d = dict(row)
        d["plate_text"] = self.cipher.decrypt_text(d.pop("plate_text_enc", ""))
        return d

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
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT id, prev_hash, snapshot_file FROM plate_detections "
                    "WHERE session_id = ? AND track_id = ?",
                    (session_id, int(track_id)),
                ).fetchone()

                if existing:
                    prev_hash = existing["prev_hash"]
                    row_hash = compute_row_hash(
                        prev_hash, session_id, detected_at, camera_id,
                        int(track_id), plate_text, quality, float(confidence),
                        chain_key=self.cipher.chain_key,
                    )
                    snap = snapshot_file or existing["snapshot_file"]
                    conn.execute(
                        """
                        UPDATE plate_detections SET
                            detected_at = ?, vehicle_class = ?, plate_text_enc = ?,
                            quality = ?, confidence = ?, snapshot_file = ?, row_hash = ?
                        WHERE id = ?
                        """,
                        (
                            detected_at, vehicle_class, enc_plate,
                            quality, float(confidence), snap, row_hash, existing["id"],
                        ),
                    )
                    self._rechain_from(conn, existing["id"])
                    row = conn.execute(
                        "SELECT * FROM plate_detections WHERE id = ?",
                        (existing["id"],),
                    ).fetchone()
                else:
                    prev_hash = self._last_hash(conn)
                    row_hash = compute_row_hash(
                        prev_hash, session_id, detected_at, camera_id,
                        int(track_id), plate_text, quality, float(confidence),
                        chain_key=self.cipher.chain_key,
                    )
                    cur = conn.execute(
                        """
                        INSERT INTO plate_detections (
                            session_id, detected_at, camera_id, source_name,
                            track_id, vehicle_class, plate_text_enc, quality,
                            confidence, snapshot_file, prev_hash, row_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id, detected_at, camera_id, source_name,
                            int(track_id), vehicle_class, enc_plate, quality,
                            float(confidence), snapshot_file, prev_hash, row_hash,
                        ),
                    )
                    row = conn.execute(
                        "SELECT * FROM plate_detections WHERE id = ?",
                        (cur.lastrowid,),
                    ).fetchone()
                conn.commit()
                return self._decode_row(row)

    def _rechain_from(self, conn: sqlite3.Connection, start_id: int):
        rows = conn.execute(
            "SELECT * FROM plate_detections WHERE id >= ? ORDER BY id ASC",
            (start_id,),
        ).fetchall()
        if not rows:
            return
        prev = rows[0]["row_hash"]
        for r in rows[1:]:
            plate = self.cipher.decrypt_text(r["plate_text_enc"])
            new_hash = compute_row_hash(
                prev, r["session_id"], r["detected_at"], r["camera_id"],
                int(r["track_id"]), plate, r["quality"], float(r["confidence"]),
                chain_key=self.cipher.chain_key,
            )
            conn.execute(
                "UPDATE plate_detections SET prev_hash = ?, row_hash = ? WHERE id = ?",
                (prev, new_hash, r["id"]),
            )
            prev = new_hash

    def verify_integrity(self) -> Dict:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM plate_detections ORDER BY id ASC").fetchall()

        expected_prev = "0" * 64
        broken_ids: List[int] = []
        for r in rows:
            plate = self.cipher.decrypt_text(r["plate_text_enc"])
            if plate == "[DECRYPT_ERROR]" or r["prev_hash"] != expected_prev:
                broken_ids.append(r["id"])
            else:
                expected_hash = compute_row_hash(
                    expected_prev, r["session_id"], r["detected_at"], r["camera_id"],
                    int(r["track_id"]), plate, r["quality"], float(r["confidence"]),
                    chain_key=self.cipher.chain_key,
                )
                if r["row_hash"] != expected_hash:
                    broken_ids.append(r["id"])
            expected_prev = r["row_hash"]

        return {
            "verified": len(broken_ids) == 0,
            "total_records": len(rows),
            "tampered_ids": broken_ids,
            "backend": "SQLite (Fallback)",
            "database": os.path.basename(self.db_path),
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
        clauses = []
        params: list = []
        if quality.strip():
            clauses.append("quality = ?")
            params.append(quality.strip())
        if session_id.strip():
            clauses.append("session_id = ?")
            params.append(session_id.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        fetch_limit = max(int(limit) + int(offset), 1000) if search.strip() else int(limit)
        fetch_offset = 0 if search.strip() else int(offset)
        sql = f"SELECT * FROM plate_detections {where} ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([fetch_limit, fetch_offset])

        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
        decoded = [self._decode_row(r) for r in rows]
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
            with self._connect() as conn:
                conn.execute("DELETE FROM plate_detections")
                conn.commit()

    def save_snapshot(self, filename: str, raw_bytes: bytes, mime_type: str = "image/jpeg"):
        os.makedirs(config.SNAPSHOTS_DIR, exist_ok=True)
        fpath = os.path.join(config.SNAPSHOTS_DIR, os.path.basename(filename))
        with open(fpath, "wb") as f:
            f.write(self.cipher.encrypt_bytes(raw_bytes))

    def read_snapshot(self, filename: str) -> Optional[Tuple[bytes, str]]:
        safe = os.path.basename(filename)
        fpath = os.path.join(config.SNAPSHOTS_DIR, safe)
        if not os.path.isfile(fpath):
            return None
        with open(fpath, "rb") as f:
            raw = f.read()
        try:
            dec = self.cipher.decrypt_bytes(raw)
        except Exception:
            dec = raw
        mime = "image/png" if ".png" in safe.lower() else "image/jpeg"
        return dec, mime

    def log_audit(self, actor: str, action: str, detail: str = ""):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO audit_logs (timestamp, actor, action, detail) VALUES (?, ?, ?, ?)",
                    (ts, actor, action, detail[:500]),
                )
                conn.commit()

    def get_audit_logs(self, limit: int = 50) -> List[Dict]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]

    def list_watchlist(self) -> List[Dict]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM watchlist ORDER BY id DESC").fetchall()
                return [dict(r) for r in rows]

    def add_watchlist(self, plate_pattern: str, reason: str = "BOLO Alert") -> Dict:
        clean = "".join(c for c in plate_pattern.upper() if c.isalnum())
        if len(clean) < 3:
            raise ValueError("Plate pattern must contain at least 3 alphanumeric characters.")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO watchlist (plate_pattern, reason, created_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(plate_pattern) DO UPDATE SET reason = excluded.reason
                    """,
                    (clean, (reason or "BOLO Alert").strip()[:120], ts),
                )
                row = conn.execute(
                    "SELECT * FROM watchlist WHERE plate_pattern = ?", (clean,)
                ).fetchone()
                conn.commit()
                return dict(row)

    def remove_watchlist(self, item_id: int):
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM watchlist WHERE id = ?", (int(item_id),))
                conn.commit()

    def match_watchlist(self, plate_text: str) -> Optional[str]:
        clean = "".join(c for c in (plate_text or "").upper() if c.isalnum())
        if not clean:
            return None
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT plate_pattern, reason FROM watchlist").fetchall()
        for r in rows:
            pat = r["plate_pattern"]
            if pat == clean or (len(pat) >= 4 and pat in clean):
                return r["reason"]
        return None


def _redact_uri(uri: str) -> str:
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:****@", uri or "")


class PlateDatabase:
    """
    Facade prioritizing MongoDB with AES-256-GCM + HMAC-SHA256 security,
    falling back gracefully to encrypted SQLite if MongoDB is offline.
    """

    def __init__(self, db_path: str = config.DB_PATH, cipher: Optional[CipherManager] = None):
        self.cipher = cipher or CipherManager()
        self.mongo_cfg_path = os.path.join(config.DATA_DIR, "mongo_config.enc")
        self._sqlite = _SQLiteFallbackDatabase(db_path=db_path, cipher=self.cipher)
        self._mongo: Optional[MongoPlateDatabase] = None
        self._mongo_error: Optional[str] = None
        self._uri = ""
        self._db_name = "anpr_guard"
        self._connect_from_config()

    def _load_saved_mongo_config(self) -> Tuple[str, str]:
        env_uri = os.environ.get("ANPR_MONGO_URI", "").strip()
        env_db = os.environ.get("ANPR_MONGO_DB", "anpr_guard").strip() or "anpr_guard"
        if env_uri:
            return env_uri, env_db

        if os.path.exists(self.mongo_cfg_path):
            try:
                with open(self.mongo_cfg_path, "r", encoding="utf-8") as f:
                    dec = self.cipher.decrypt_text(f.read().strip())
                data = json.loads(dec)
                return data.get("uri", "mongodb://127.0.0.1:27017"), data.get("db_name", "anpr_guard")
            except Exception:
                pass
        return "mongodb://127.0.0.1:27017", "anpr_guard"

    def _save_mongo_config(self, uri: str, db_name: str):
        os.makedirs(config.DATA_DIR, exist_ok=True)
        payload = json.dumps({"uri": uri, "db_name": db_name})
        with open(self.mongo_cfg_path, "w", encoding="utf-8") as f:
            f.write(self.cipher.encrypt_text(payload))

    def _connect_from_config(self):
        uri, db_name = self._load_saved_mongo_config()
        self._uri = uri
        self._db_name = db_name
        try:
            self._mongo = MongoPlateDatabase(uri=uri, db_name=db_name, cipher=self.cipher)
            self._mongo_error = None
            logger.info(f"Connected to MongoDB ({_redact_uri(uri)} / db={db_name})")
        except Exception as e:
            self._mongo = None
            self._mongo_error = str(e)
            logger.warning(f"MongoDB unreachable ({e}); using encrypted SQLite fallback.")

    def configure_mongodb(self, uri: str, db_name: str = "anpr_guard") -> Dict:
        uri = (uri or "").strip()
        db_name = (db_name or "anpr_guard").strip()
        if not uri.startswith(("mongodb://", "mongodb+srv://")):
            raise ValueError("MongoDB URI must start with mongodb:// or mongodb+srv://")
        new_mongo = MongoPlateDatabase(uri=uri, db_name=db_name, cipher=self.cipher, timeout_ms=5000)
        if self._mongo is not None:
            self._mongo.close()
        self._mongo = new_mongo
        self._uri = uri
        self._db_name = db_name
        self._mongo_error = None
        self._save_mongo_config(uri, db_name)
        self._mongo.log_audit("operator", "MONGODB_CONNECTED", f"Connected to {_redact_uri(uri)}/{db_name}")
        return self.get_connection_info()

    @property
    def active(self):
        return self._mongo if self._mongo is not None else self._sqlite

    @property
    def is_mongo_active(self) -> bool:
        return self._mongo is not None

    def get_connection_info(self) -> Dict:
        return {
            "backend": "MongoDB" if self._mongo is not None else "SQLite (Fallback)",
            "mongo_connected": self._mongo is not None,
            "mongo_uri_masked": _redact_uri(self._uri),
            "database": self._db_name,
            "error": self._mongo_error,
        }

    # Delegated operations
    def upsert_detection(self, *args, **kwargs):
        return self.active.upsert_detection(*args, **kwargs)

    def verify_integrity(self):
        res = self.active.verify_integrity()
        res.update(self.get_connection_info())
        return res

    def query_detections(self, *args, **kwargs):
        return self.active.query_detections(*args, **kwargs)

    def export_csv(self, *args, **kwargs):
        return self.active.export_csv(*args, **kwargs)

    def clear_all(self):
        return self.active.clear_all()

    def save_snapshot(self, filename: str, raw_bytes: bytes, mime_type: str = "image/jpeg"):
        return self.active.save_snapshot(filename, raw_bytes, mime_type)

    def read_snapshot(self, filename: str):
        return self.active.read_snapshot(filename)

    def log_audit(self, actor: str, action: str, detail: str = ""):
        return self.active.log_audit(actor, action, detail)

    def get_audit_logs(self, limit: int = 50):
        return self.active.get_audit_logs(limit)

    def list_watchlist(self):
        return self.active.list_watchlist()

    def add_watchlist(self, plate_pattern: str, reason: str = "BOLO Alert"):
        return self.active.add_watchlist(plate_pattern, reason)

    def remove_watchlist(self, item_id: int):
        return self.active.remove_watchlist(item_id)

    def match_watchlist(self, plate_text: str):
        return self.active.match_watchlist(plate_text)
