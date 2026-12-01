"""
High-Security Cryptographic & Authentication Module for ANPR Guard:
- AES-256-GCM (AEAD) authenticated encryption for plate data, snapshots, and DB config
- Keyed HMAC-SHA256 tamper-evident hash chain across all database records
- PBKDF2-HMAC-SHA256 (200,000 iterations) operator password hashing + rate limiting
- HMAC-SHA256 signed session tokens
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Dict, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import config


class CipherManager:
    """Manages the 256-bit master key for AES-256-GCM encryption & HMAC signing."""

    def __init__(self, key_path: str = None):
        self.key_path = key_path or os.path.join(config.DATA_DIR, ".anpr_aes256.key")
        self._legacy_key_path = os.path.join(config.DATA_DIR, ".anpr_secret.key")
        os.makedirs(os.path.dirname(self.key_path), exist_ok=True)
        self._master_key = self._load_or_create_master_key()
        self._aesgcm = AESGCM(self._master_key)
        self._legacy_fernet = self._load_legacy_fernet()

    def _load_or_create_master_key(self) -> bytes:
        env_key = os.environ.get("ANPR_DB_KEY", "").strip()
        if env_key:
            return hashlib.sha256(env_key.encode("utf-8")).digest()

        if os.path.exists(self.key_path):
            with open(self.key_path, "rb") as f:
                raw = base64.urlsafe_b64decode(f.read().strip())
                if len(raw) == 32:
                    return raw

        key = AESGCM.generate_key(bit_length=256)
        with open(self.key_path, "wb") as f:
            f.write(base64.urlsafe_b64encode(key))
        self._protect_file(self.key_path)
        return key

    def _load_legacy_fernet(self) -> Optional[Fernet]:
        if os.path.exists(self._legacy_key_path):
            try:
                with open(self._legacy_key_path, "rb") as f:
                    return Fernet(f.read().strip())
            except Exception:
                return None
        return None

    @staticmethod
    def _protect_file(path: str):
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.kernel32.SetFileAttributesW(path, 0x02)
            except Exception:
                pass

    def encrypt_bytes(self, raw: bytes) -> bytes:
        nonce = os.urandom(12)
        ct = self._aesgcm.encrypt(nonce, raw, None)
        return b"V2GCM" + nonce + ct

    def decrypt_bytes(self, token: bytes) -> bytes:
        if token.startswith(b"V2GCM") and len(token) > 17:
            nonce = token[5:17]
            ct = token[17:]
            return self._aesgcm.decrypt(nonce, ct, None)
        if self._legacy_fernet is not None:
            return self._legacy_fernet.decrypt(token)
        raise ValueError("Unable to decrypt payload")

    def encrypt_text(self, plaintext: str) -> str:
        if not plaintext:
            return ""
        enc = self.encrypt_bytes(plaintext.encode("utf-8"))
        return "v2:" + base64.urlsafe_b64encode(enc).decode("ascii")

    def decrypt_text(self, token: str) -> str:
        if not token:
            return ""
        try:
            if token.startswith("v2:"):
                raw = base64.urlsafe_b64decode(token[3:].encode("ascii"))
                return self.decrypt_bytes(raw).decode("utf-8")
            if self._legacy_fernet is not None:
                return self._legacy_fernet.decrypt(token.encode("ascii")).decode("utf-8")
            return "[DECRYPT_ERROR]"
        except (InvalidToken, Exception):
            return "[DECRYPT_ERROR]"

    @property
    def signing_key(self) -> bytes:
        return hashlib.sha256(self._master_key + b":session").digest()

    @property
    def chain_key(self) -> bytes:
        return hashlib.sha256(self._master_key + b":chain").digest()


class AuthManager:
    """Password authentication with PBKDF2-HMAC-SHA256 & signed session cookies."""

    ITERATIONS = 200_000
    TOKEN_TTL_SEC = 86_400  # 24 hours

    def __init__(self, cipher: CipherManager, auth_path: str = None):
        self.cipher = cipher
        self.auth_path = auth_path or os.path.join(config.DATA_DIR, "auth.json")
        self._failures: Dict[str, Tuple[int, float]] = {}
        self._config = self._load()

    def _load(self) -> Dict:
        if os.path.exists(self.auth_path):
            try:
                with open(self.auth_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"enabled": False, "username": "admin", "salt": "", "hash": ""}

    def _save(self):
        os.makedirs(os.path.dirname(self.auth_path), exist_ok=True)
        with open(self.auth_path, "w", encoding="utf-8") as f:
            json.dump(self._config, f, indent=2)

    def is_enabled(self) -> bool:
        env_pw = os.environ.get("ANPR_PASSWORD", "").strip()
        return bool(env_pw) or bool(self._config.get("enabled") and self._config.get("hash"))

    @property
    def username(self) -> str:
        return self._config.get("username", "admin")

    def set_password(self, password: str, username: str = "admin"):
        if len(password) < 4:
            raise ValueError("Password must be at least 4 characters.")
        salt = secrets.token_bytes(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, self.ITERATIONS)
        self._config = {
            "enabled": True,
            "username": (username or "admin").strip(),
            "salt": base64.b64encode(salt).decode("ascii"),
            "hash": base64.b64encode(dk).decode("ascii"),
        }
        self._save()

    def disable_password(self):
        self._config["enabled"] = False
        self._save()

    def check_rate_limit(self, client_ip: str) -> Optional[int]:
        _, locked_until = self._failures.get(client_ip, (0, 0.0))
        now = time.time()
        if locked_until > now:
            return int(locked_until - now) + 1
        return None

    def verify_password(self, password: str, client_ip: str = "local") -> bool:
        if self.check_rate_limit(client_ip) is not None:
            return False

        env_pw = os.environ.get("ANPR_PASSWORD", "").strip()
        ok = False
        if env_pw:
            ok = secrets.compare_digest(password, env_pw)
        elif self._config.get("enabled") and self._config.get("hash"):
            salt = base64.b64decode(self._config["salt"])
            expected = base64.b64decode(self._config["hash"])
            actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, self.ITERATIONS)
            ok = hmac.compare_digest(actual, expected)

        if ok:
            self._failures.pop(client_ip, None)
            return True

        count, _ = self._failures.get(client_ip, (0, 0.0))
        count += 1
        locked_until = time.time() + 30.0 if count >= 5 else 0.0
        self._failures[client_ip] = (count if count < 5 else 0, locked_until)
        return False

    def create_session_token(self, user: str = "admin") -> str:
        exp = int(time.time()) + self.TOKEN_TTL_SEC
        payload = f"{user}|{exp}".encode("utf-8")
        sig = hmac.new(self.cipher.signing_key, payload, hashlib.sha256).hexdigest()
        b64 = base64.urlsafe_b64encode(payload).decode("ascii")
        return f"{b64}.{sig}"

    def verify_session_token(self, token: str) -> bool:
        if not token or "." not in token:
            return False
        try:
            b64, sig = token.split(".", 1)
            payload = base64.urlsafe_b64decode(b64.encode("ascii"))
            expected = hmac.new(self.cipher.signing_key, payload, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return False
            _, exp_str = payload.decode("utf-8").split("|", 1)
            return int(exp_str) > int(time.time())
        except Exception:
            return False


def compute_row_hash(
    prev_hash: str,
    session_id: str,
    detected_at: str,
    camera_id: str,
    track_id: int,
    plate_text: str,
    quality: str,
    confidence: float,
    chain_key: Optional[bytes] = None,
) -> str:
    """Compute keyed HMAC-SHA256 chain hash for tamper detection."""
    msg = (
        f"{prev_hash}|{session_id}|{detected_at}|{camera_id}|"
        f"{track_id}|{plate_text}|{quality}|{confidence:.6f}"
    ).encode("utf-8")
    if chain_key is not None:
        return hmac.new(chain_key, msg, hashlib.sha256).hexdigest()
    return hashlib.sha256(msg).hexdigest()
