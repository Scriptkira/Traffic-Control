"""
ANPR Guard — Live Web & API Server

Serves the browser dashboard, live MJPEG video stream, WebSocket telemetry,
video file upload, RTSP/webcam/file session controls, and SQLite/CSV logs.

Usage:
    python server.py                      # Listen on 0.0.0.0:8000 (LAN + local)
    python server.py --host 127.0.0.1     # Localhost only
    python server.py --port 8080 --open   # Custom port + auto-open browser
"""

import argparse
import asyncio
import base64
import logging
import os
import secrets
import shutil
import socket
import sys
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from core.security import AuthManager
from core.session_manager import SessionManager

WEB_DIR = os.path.join(config.BASE_DIR, "web")
os.makedirs(WEB_DIR, exist_ok=True)
os.makedirs(config.SNAPSHOTS_DIR, exist_ok=True)
os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
os.makedirs(config.UPLOADS_DIR, exist_ok=True)

_manager: Optional[SessionManager] = None
_auth: Optional[AuthManager] = None
_COOKIE_NAME = "anpr_session"


def get_manager() -> SessionManager:
    if _manager is None:
        raise RuntimeError("SessionManager not initialized")
    return _manager


def get_auth() -> AuthManager:
    if _auth is None:
        raise RuntimeError("AuthManager not initialized")
    return _auth


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _manager, _auth
    sys.setswitchinterval(0.001)
    _manager = SessionManager()
    _auth = AuthManager(_manager.db.cipher)
    try:
        yield
    finally:
        if _manager is not None:
            _manager.shutdown()
            _manager = None
        _auth = None


app = FastAPI(
    title="ANPR Guard — Traffic Camera System",
    version="2.0.0",
    lifespan=lifespan,
)


def _is_authenticated_request(cookies: dict, headers) -> bool:
    auth = _auth
    if auth is None or not auth.is_enabled():
        return True
    token = cookies.get(_COOKIE_NAME, "")
    if token and auth.verify_session_token(token):
        return True
    auth_hdr = headers.get("Authorization", "")
    if auth_hdr.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth_hdr[6:]).decode("utf-8")
            _, _, given_pw = decoded.partition(":")
            if auth.verify_password(given_pw, "api-basic"):
                return True
        except Exception:
            pass
    return False


@app.middleware("http")
async def security_auth_middleware(request: Request, call_next):
    path = request.url.path
    if (
        path == "/"
        or path == "/favicon.ico"
        or path.startswith("/static/")
        or path in ("/api/health", "/api/auth/status", "/api/auth/login")
    ):
        resp = await call_next(request)
        if path == "/" or path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return resp

    if _is_authenticated_request(request.cookies, request.headers):
        return await call_next(request)

    return Response(status_code=401, content="Authentication required")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/recordings", StaticFiles(directory=config.RECORDINGS_DIR), name="recordings")


# ── Request Models ──────────────────────────────────────────────────

class StartSessionRequest(BaseModel):
    source_type: str = "file"  # file | webcam | rtsp
    source: str
    camera_id: str = config.CAMERA_ID
    loop: bool = False
    record: bool = False


class RecordToggleRequest(BaseModel):
    enable: Optional[bool] = None


class RuntimeConfigRequest(BaseModel):
    tripwire_y_ratio: Optional[float] = None
    vehicle_conf: Optional[float] = None
    plate_conf: Optional[float] = None
    ocr_conf: Optional[float] = None
    ocr_enabled: Optional[bool] = None
    perf_mode: Optional[str] = None


class LoginRequest(BaseModel):
    password: str


class SecurityConfigRequest(BaseModel):
    enable: bool
    password: str = ""
    username: str = "admin"


class WatchlistRequest(BaseModel):
    plate_pattern: str
    reason: str = "BOLO Alert"


class MongoConfigRequest(BaseModel):
    uri: str
    db_name: str = "anpr_guard"


# ── Pages & Health ──────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h1>ANPR Guard UI missing</h1>", status_code=500)
    return FileResponse(index_path)


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<path d="M16 3L27 7.5V15.5C27 22.3 22.2 27.6 16 29.5C9.8 27.6 5 22.3 5 15.5V7.5L16 3Z" '
    'fill="#1e3a8a" stroke="#93c5fd" stroke-width="1.8"/>'
    '<path d="M11.5 16.5L14.5 19.5L20.8 13" stroke="#e2e8f0" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'
)


@app.get("/favicon.ico")
async def favicon():
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml")


@app.get("/api/health")
async def health():
    mgr = get_manager()
    return {
        "ok": True,
        "model_status": mgr._model_status,
        "status": mgr._status,
    }


@app.get("/api/state")
async def state():
    mgr = get_manager()
    return {
        "state": mgr.get_state(),
        "videos": mgr.list_available_videos(),
        "recordings": mgr.list_recordings(),
    }


# ── Live Video Stream & WebSocket ───────────────────────────────────

@app.get("/api/stream")
async def stream():
    mgr = get_manager()
    return StreamingResponse(
        mgr.iter_mjpeg_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    if not _is_authenticated_request(ws.cookies, ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    mgr = get_manager()
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize=32)
    mgr.subscribe_ws(loop, q)
    try:
        await ws.send_json({"type": "state", "data": mgr.get_state()})
        while True:
            msg = await q.get()
            await ws.send_json(msg)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        mgr.unsubscribe_ws(q)


# ── Session Controls ────────────────────────────────────────────────

@app.post("/api/session/start")
async def start_session(req: StartSessionRequest, request: Request):
    mgr = get_manager()
    try:
        st = await asyncio.to_thread(
            mgr.start_session,
            req.source_type,
            req.source,
            req.camera_id,
            req.loop,
            req.record,
        )
        ip = request.client.host if request.client else "local"
        mgr.db.log_audit(ip, "SESSION_START", f"{req.source_type}: {req.source} ({req.camera_id})")
        return {"ok": True, "state": st}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/session/pause")
async def pause_session():
    return {"ok": True, "state": get_manager().pause_session()}


@app.post("/api/session/resume")
async def resume_session():
    return {"ok": True, "state": get_manager().resume_session()}


@app.post("/api/session/stop")
async def stop_session(request: Request):
    mgr = get_manager()
    st = await asyncio.to_thread(mgr.stop_session)
    ip = request.client.host if request.client else "local"
    mgr.db.log_audit(ip, "SESSION_STOP", f"Stopped session {st.get('session_id', '')}")
    return {"ok": True, "state": st}


@app.post("/api/session/record")
async def toggle_record(req: RecordToggleRequest):
    st = get_manager().toggle_recording(req.enable)
    return {"ok": True, "state": st, "recordings": get_manager().list_recordings()}


@app.post("/api/session/snapshot")
async def take_snapshot():
    fname = get_manager().take_snapshot()
    if not fname:
        raise HTTPException(status_code=400, detail="No active video frame to capture.")
    return {"ok": True, "filename": fname, "url": f"/snapshots/{fname}"}


@app.post("/api/config")
async def update_config(req: RuntimeConfigRequest):
    st = get_manager().update_config(
        tripwire_y_ratio=req.tripwire_y_ratio,
        vehicle_conf=req.vehicle_conf,
        plate_conf=req.plate_conf,
        ocr_conf=req.ocr_conf,
        ocr_enabled=req.ocr_enabled,
        perf_mode=req.perf_mode,
    )
    return {"ok": True, "state": st}


# ── File Upload & Recordings ────────────────────────────────────────

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    safe_name = os.path.basename(file.filename)
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Use .mp4, .avi, .mov, .mkv, or .webm.",
        )
    dest = os.path.join(config.UPLOADS_DIR, safe_name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    mgr = get_manager()
    return {
        "ok": True,
        "filename": safe_name,
        "path": dest,
        "videos": mgr.list_available_videos(),
    }


@app.post("/api/browse-file")
async def browse_local_file():
    """Open a native file picker on the host PC for desktop users."""
    def _pick():
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        path = filedialog.askopenfilename(
            title="Select Traffic Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("All Files", "*.*"),
            ],
        )
        root.destroy()
        return path

    try:
        chosen = await asyncio.to_thread(_pick)
        return {"ok": bool(chosen), "path": chosen or ""}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"File dialog unavailable: {e}")


@app.get("/snapshots/{filename}")
async def get_snapshot(filename: str):
    res = get_manager().read_snapshot_bytes(filename)
    if res is None:
        raise HTTPException(status_code=404, detail="Snapshot not found.")
    raw, mime = res
    return Response(content=raw, media_type=mime)


@app.get("/api/recordings")
async def list_recordings():
    return {"recordings": get_manager().list_recordings()}


# ── Plate Database, Security & CSV Export ───────────────────────────

@app.get("/api/auth/status")
async def auth_status(request: Request):
    auth = get_auth()
    enabled = auth.is_enabled()
    authenticated = _is_authenticated_request(request.cookies, request.headers)
    return {
        "enabled": enabled,
        "authenticated": authenticated,
        "locked": enabled and not authenticated,
        "username": auth.username,
    }


@app.post("/api/auth/login")
async def auth_login(req: LoginRequest, request: Request, response: Response):
    auth = get_auth()
    mgr = get_manager()
    ip = request.client.host if request.client else "local"
    wait_sec = auth.check_rate_limit(ip)
    if wait_sec is not None:
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed attempts. Retry in {wait_sec}s.",
        )
    if not auth.verify_password(req.password, ip):
        mgr.db.log_audit(ip, "LOGIN_FAIL", "Invalid admin password")
        raise HTTPException(status_code=401, detail="Invalid password.")
    token = auth.create_session_token(auth.username)
    response.set_cookie(
        key=_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=auth.TOKEN_TTL_SEC,
    )
    mgr.db.log_audit(ip, "LOGIN_SUCCESS", f"User '{auth.username}' unlocked dashboard")
    return {"ok": True}


@app.post("/api/auth/logout")
async def auth_logout(response: Response):
    response.delete_cookie(_COOKIE_NAME)
    return {"ok": True}


@app.post("/api/security/configure")
async def security_configure(req: SecurityConfigRequest, request: Request, response: Response):
    auth = get_auth()
    mgr = get_manager()
    ip = request.client.host if request.client else "local"
    if req.enable:
        try:
            auth.set_password(req.password, req.username)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        token = auth.create_session_token(auth.username)
        response.set_cookie(
            key=_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=auth.TOKEN_TTL_SEC,
        )
        mgr.db.log_audit(ip, "SECURITY_UPDATE", "Password lock enabled")
    else:
        auth.disable_password()
        response.delete_cookie(_COOKIE_NAME)
        mgr.db.log_audit(ip, "SECURITY_UPDATE", "Password lock disabled")
    return {"ok": True, "enabled": auth.is_enabled()}


@app.get("/api/security/status")
async def security_status():
    mgr = get_manager()
    auth = get_auth()
    integrity = mgr.db.verify_integrity()
    return {
        "auth_enabled": auth.is_enabled(),
        "connection": mgr.db.get_connection_info(),
        "integrity": integrity,
        "audit_logs": mgr.db.get_audit_logs(limit=40),
    }


@app.post("/api/security/mongodb")
async def configure_mongodb(req: MongoConfigRequest):
    mgr = get_manager()
    try:
        info = mgr.db.configure_mongodb(req.uri, req.db_name)
        return {"ok": True, "connection": info}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"MongoDB connection failed: {e}")


@app.get("/api/logs")
async def get_logs(
    search: str = Query("", description="Filter by plate, camera, or source"),
    quality: str = Query("", description="Filter by quality: full | digits | partial"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    rows = get_manager().db.query_detections(
        search=search, quality=quality, limit=limit, offset=offset
    )
    return {"rows": rows}


@app.get("/api/logs/export")
async def export_logs_csv(
    request: Request,
    search: str = Query(""),
    quality: str = Query(""),
):
    mgr = get_manager()
    ip = request.client.host if request.client else "local"
    mgr.db.log_audit(ip, "EXPORT_CSV", f"search='{search}' quality='{quality}'")
    csv_text = mgr.db.export_csv(search=search, quality=quality)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="anpr_plate_logs.csv"'
        },
    )


@app.delete("/api/logs")
async def clear_logs(request: Request):
    mgr = get_manager()
    ip = request.client.host if request.client else "local"
    mgr.db.clear_all()
    mgr.db.log_audit(ip, "CLEAR_LOGS", "Cleared plate detection records")
    return {"ok": True}


@app.get("/api/watchlist")
async def list_watchlist():
    return {"items": get_manager().db.list_watchlist()}


@app.post("/api/watchlist")
async def add_watchlist(req: WatchlistRequest, request: Request):
    mgr = get_manager()
    try:
        item = mgr.db.add_watchlist(req.plate_pattern, req.reason)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ip = request.client.host if request.client else "local"
    mgr.db.log_audit(ip, "WATCHLIST_ADD", f"{item['plate_pattern']} ({item['reason']})")
    return {"ok": True, "item": item}


@app.delete("/api/watchlist/{item_id}")
async def delete_watchlist(item_id: int, request: Request):
    mgr = get_manager()
    mgr.db.remove_watchlist(item_id)
    ip = request.client.host if request.client else "local"
    mgr.db.log_audit(ip, "WATCHLIST_REMOVE", f"Removed watchlist ID {item_id}")
    return {"ok": True}


# ── ML Self-Learning & Hardware Telemetry ───────────────────────────

@app.get("/api/ml/status")
async def ml_status():
    from core.ml_engine import get_ml_status
    return get_ml_status()


@app.post("/api/ml/train")
async def ml_train(
    request: Request,
    finetune_yolo: bool = Query(False, description="Also fine-tune YOLO plate detector if pseudo-labels >= 15"),
):
    from core.ml_engine import train_ml_optimizer
    mgr = get_manager()
    try:
        report = await asyncio.to_thread(train_ml_optimizer, finetune_yolo=finetune_yolo)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    ip = request.client.host if request.client else "local"
    mgr.db.log_audit(
        ip,
        "ML_TRAIN",
        f"samples={report['total_samples']} acc={report['val_accuracy']:.3f} f1={report['val_f1']:.3f}",
    )
    return {"ok": True, "report": report}


# ── CLI Entrypoint ──────────────────────────────────────────────────

def _detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def configure_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s │ %(name)-25s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("easyocr").setLevel(logging.WARNING)


def main():
    parser = argparse.ArgumentParser(description="ANPR Guard Web & Live Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--open", action="store_true", help="Open web UI in default browser")
    parser.add_argument("--password", default="", help="Optional access password for public hosting")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logs")
    args = parser.parse_args()

    if args.password:
        os.environ["ANPR_PASSWORD"] = args.password

    configure_logging(args.verbose)
    logger = logging.getLogger("server")
    lan_ip = _detect_lan_ip()

    logger.info("=" * 60)
    logger.info("  ANPR Guard — Live Web & Network Server")
    logger.info("=" * 60)
    logger.info(f"  Local URL : http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        logger.info(f"  LAN URL   : http://{lan_ip}:{args.port}")
    logger.info("=" * 60)

    if args.open:
        import threading
        import webbrowser

        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info" if args.verbose else "warning",
    )


if __name__ == "__main__":
    main()
