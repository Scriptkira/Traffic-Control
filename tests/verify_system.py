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
import numpy as np  # noqa: E402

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
    assert snap_to_plate_grammar("BAZHA3997") == ("BA1HA3997", True)
    assert snap_to_plate_grammar("WA7CHA5183") == ("BA7CHA5183", True)
    assert snap_to_plate_grammar("O32CHA5417") == ("032CHA5417", True)
    assert snap_to_plate_grammar("L032CHA5417") == ("032CHA5417", True)
    assert snap_to_plate_grammar("IBA7CHA5183") == ("BA7CHA5183", True)
    assert snap_to_plate_grammar("WATHA4099") == ("BA1HA4099", True)
    assert snap_to_plate_grammar("VATHA4099") == ("BA1HA4099", True)
    assert snap_to_plate_grammar("8ATHA4099") == ("BA1HA4099", True)
    assert snap_to_plate_grammar("01032CHA5417") == ("032CHA5417", True)
    assert snap_to_plate_grammar("01002JA8480") == ("002JA8480", True)
    assert snap_to_plate_grammar("LLOO2JA8880") == ("002JA8880", True)
    assert snap_to_plate_grammar("LL032CHA5417") == ("032CHA5417", True)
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

    # Strip scoring must strip headers / province-bleed before length truncation
    res_bleed = dummy._score_lines([("01032CHA5417", 0.70)])
    assert res_bleed is not None and res_bleed[0] == "032CHA5417" and res_bleed[2] is True, res_bleed
    res_hdr = dummy._score_lines([("BAGAMATI01002JA8480", 0.70)])
    assert res_hdr is not None and res_hdr[0] == "002JA8480" and res_hdr[2] is True, res_hdr
    res_2line = dummy._score_lines([("BA", 0.75), ("21CHA1710", 0.75)])
    assert res_2line is not None and res_2line[0] == "BA21CHA1710" and res_2line[2] is True, res_2line

    # Prefix/body duplicate collapse vs non-collapse preservation
    for dup_pair, expected in (
        ([("BA1HA", 0.70), ("BA1HA4099", 0.80)], "BA1HA4099"),
        ([("BA7CHA", 0.70), ("BA7CHA5183", 0.80)], "BA7CHA5183"),
        ([("002JA", 0.70), ("002JA8480", 0.80)], "002JA8480"),
        ([("BA", 0.70), ("BA2JA3418", 0.80)], "BA2JA3418"),
        ([("BA", 0.70), ("2BA4099", 0.80)], "BA2BA4099"),
    ):
        res_dup = dummy._score_lines(dup_pair)
        assert res_dup is not None and res_dup[0] == expected and res_dup[2] is True, (dup_pair, res_dup)

    # _read_1line_split mixed-script deva_seen guard: Latin left half must not force Devanagari digits
    split_reader = FastPlateReader.__new__(FastPlateReader)
    split_reader.min_length = 3
    split_reader.max_length = 11
    split_reader.conf_threshold = 0.20
    captured_deva_digits = []

    def _mock_rec_strip(strip, digits_only=False, devanagari_digits=False):
        if digits_only:
            captured_deva_digits.append(devanagari_digits)
            return ("5417", 0.85)
        return ("032CHA", 0.80)

    split_reader._recognize_strip = _mock_rec_strip
    split_strip = np.full((32, 120), 255, dtype=np.uint8)
    split_strip[6:26, 12:40] = 0
    split_strip[6:26, 75:108] = 0
    split_res = split_reader._read_1line_split(split_strip, deva_seen=True)
    assert captured_deva_digits == [False], f"unexpected devanagari_digits flags: {captured_deva_digits}"
    assert split_res is not None and split_res[0] == "032CHA5417" and split_res[2] is True, split_res

    # White-background plate with dark outer border must stay black-on-white
    framed_white = np.full((100, 200), 20, dtype=np.uint8)
    framed_white[18:82, 34:166] = 235
    framed_white[35:65, 60:140:10] = 20
    bow = FastPlateReader._to_black_on_white(framed_white)
    assert float(np.median(bow[25:75, 45:155])) > 180.0, "false polarity inversion on framed white plate"

    # Full, 3-digit half-plate, and consensus upgrade checks
    rec = VehicleRecord(track_id=1)
    assert rec.update_plate("399", 0.45) is True
    assert rec.update_plate("4099", 0.50) is True
    assert rec.update_plate("BA1HA4099", 0.65) is True
    assert rec.best_plate_text == "BA1HA4099"
    assert rec.plate_quality == "full"

    # Consensus must never let many digits-only votes truncate a full plate prefix
    # or let noisy partial votes downgrade an already-confirmed full plate
    rec2 = VehicleRecord(track_id=2)
    for _ in range(8):
        rec2.update_plate("4099", 0.85)
    assert rec2.update_plate("BA1HA4099", 0.55) is True
    assert rec2.best_plate_text == "BA1HA4099"
    assert rec2.update_plate("4099", 0.90) is False
    assert rec2.update_plate("4099", 0.90) is False
    assert rec2.best_plate_text == "BA1HA4099"

    # Dropped-digit partial must not scramble a full plate's characters
    rec3 = VehicleRecord(track_id=3)
    rec3.update_plate("BA7CHA5183", 0.65)
    rec3.update_plate("BA7CHA583", 0.70)
    rec3.update_plate("BA7CHA583", 0.70)
    assert rec3.best_plate_text == "BA7CHA5183"

    # Confidence poisoning: rejected lower-tier high-conf read must not inflate best_confidence
    rec_poison = VehicleRecord(track_id=10)
    assert rec_poison.update_plate("BA1HA4099", 0.55) is True
    assert abs(rec_poison.best_confidence - 0.55) < 1e-6
    assert rec_poison.update_plate("4099", 0.95) is False
    assert rec_poison.best_plate_text == "BA1HA4099"
    assert abs(rec_poison.best_confidence - 0.55) < 1e-6

    # 3-digit "full" vs 4-digit "full": 4-digit read immediately upgrades 3-digit consensus
    rec_3v4 = VehicleRecord(track_id=11)
    assert rec_3v4.update_plate("BA7CHA583", 0.70) is True
    assert rec_3v4.update_plate("BA7CHA583", 0.70) is False
    assert rec_3v4.best_plate_text == "BA7CHA583"
    assert rec_3v4.update_plate("BA7CHA5183", 0.65) is True
    assert rec_3v4.best_plate_text == "BA7CHA5183"

    # History eviction: 35 subsequent digits/partial reads must not evict an earlier "full" read
    rec_evict = VehicleRecord(track_id=12)
    assert rec_evict.update_plate("BA1HA4099", 0.65) is True
    for i in range(35):
        rec_evict.update_plate("4099" if i % 2 == 0 else "HA40", 0.80)
    assert len(rec_evict.plate_history) <= 30
    assert any(r == "BA1HA4099" for r, _, _ in rec_evict.plate_history)
    assert rec_evict.best_plate_text == "BA1HA4099"

    # 0-digit partial confirmation guard: must not confirm on 1 vote even if min_votes == 1
    rec_nodigit = VehicleRecord(track_id=13)
    orig_min_votes = config.PLATE_MIN_VOTES_TO_CONFIRM
    try:
        config.PLATE_MIN_VOTES_TO_CONFIRM = 1
        assert rec_nodigit.update_plate("BA", 0.90) is False
        assert rec_nodigit.logged is False
    finally:
        config.PLATE_MIN_VOTES_TO_CONFIRM = orig_min_votes

    # Pre-log rank downgrade guard: unconfirmed 'digits' must not be overwritten/poisoned by high-conf 'partial'
    rec_prelog = VehicleRecord(track_id=14)
    orig_min_votes = config.PLATE_MIN_VOTES_TO_CONFIRM
    try:
        config.PLATE_MIN_VOTES_TO_CONFIRM = 2
        assert rec_prelog.update_plate("4099", 0.20) is False
        assert rec_prelog.logged is False
        assert rec_prelog.update_plate("BA", 0.95) is False
        assert rec_prelog.logged is False
        assert rec_prelog.best_plate_text == "4099"
        assert abs(rec_prelog.best_confidence - 0.20) < 1e-6
        assert rec_prelog.update_plate("BA1HA4099", 0.65) is True
        assert rec_prelog.logged is True
        assert rec_prelog.best_plate_text == "BA1HA4099"
    finally:
        config.PLATE_MIN_VOTES_TO_CONFIRM = orig_min_votes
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
        for _ in range(200):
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
            html = r.read().decode("utf-8")
            assert 'id="login-form"' in html and 'id="sec-password-form"' in html
            assert 'rel="icon"' in html
            assert 'app.js?v=8' in html
        with _LOCAL_OPENER.open(f"{base}/favicon.ico", timeout=5) as r:
            assert r.status == 200
        with _LOCAL_OPENER.open(f"{base}/static/app.js?v=8", timeout=5) as r:
            assert r.status == 200

        _, ml_st = _http_json(f"{base}/api/ml/status")
        assert ml_st["cpu_cores"] >= 1 and "gpu_available" in ml_st and "ram_percent" in ml_st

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
