"""
ANPR Guard — Desktop Application Launcher

Starts the local FastAPI/Uvicorn backend in-process and opens the
dashboard inside a native desktop window (via pywebview / Edge WebView2),
falling back to browser app-mode if WebView2 is unavailable.
"""

import argparse
import logging
import multiprocessing as mp
import socket
import sys
import threading
import time
import urllib.request

import uvicorn

from server import app, configure_logging


def _pick_port(preferred: int = 8000) -> int:
    for port in (preferred, 8001, 8080, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 8000


def _wait_for_server(url: str, timeout: float = 30.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with opener.open(f"{url}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main():
    mp.freeze_support()
    parser = argparse.ArgumentParser(description="ANPR Guard Desktop App")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--lan", action="store_true", help="Also allow LAN connections (0.0.0.0)")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    logger = logging.getLogger("desktop_app")

    port = _pick_port(args.port)
    bind_host = "0.0.0.0" if args.lan else "127.0.0.1"
    url = f"http://127.0.0.1:{port}"

    uv_config = uvicorn.Config(
        app,
        host=bind_host,
        port=port,
        log_level="info" if args.verbose else "warning",
    )
    uv_server = uvicorn.Server(uv_config)
    uv_server.install_signal_handlers = lambda: None

    server_thread = threading.Thread(target=uv_server.run, daemon=True)
    server_thread.start()

    if not _wait_for_server(url):
        logger.error("Backend server failed to start in time.")
        sys.exit(1)

    logger.info(f"ANPR Guard Desktop UI ready at {url}")

    try:
        import webview

        window = webview.create_window(
            "ANPR Guard — Traffic & License Plate Recognition",
            url,
            width=1460,
            height=920,
            min_size=(1080, 700),
            background_color="#0a0e17",
        )
        webview.start()
    except Exception as e:
        logger.warning(f"Native desktop window unavailable ({e}); opening browser.")
        import webbrowser

        webbrowser.open(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        uv_server.should_exit = True
        server_thread.join(timeout=6.0)


if __name__ == "__main__":
    main()
