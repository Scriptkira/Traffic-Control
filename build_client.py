"""
Package ANPR Guard as a standalone Windows client folder via PyInstaller.

Usage:
    .venv\\Scripts\\python.exe build_client.py
"""

import os
import shutil
import subprocess
import sys


def _copy_easyocr_models():
    src_dir = os.path.join(os.path.expanduser("~"), ".EasyOCR", "model")
    dst_dir = os.path.join("models", "easyocr")
    if not os.path.isdir(src_dir):
        return False
    os.makedirs(dst_dir, exist_ok=True)
    copied = 0
    for name in os.listdir(src_dir):
        if name.endswith(".pth"):
            src = os.path.join(src_dir, name)
            dst = os.path.join(dst_dir, name)
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
                shutil.copy2(src, dst)
            copied += 1
    return copied > 0


def main():
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("Installing PyInstaller into the active environment...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])

    bundled_easyocr = _copy_easyocr_models()
    if bundled_easyocr:
        print("Bundling cached EasyOCR models for offline client execution.")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--name",
        "ANPR_Guard",
        "--add-data",
        "web;web",
        "--add-data",
        "models;models",
        "--add-data",
        "yolov8n.pt;.",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        "--hidden-import",
        "webview",
        "--hidden-import",
        "psutil",
        "--hidden-import",
        "pymongo",
        "--hidden-import",
        "bson",
        "--hidden-import",
        "dns.resolver",
        "--hidden-import",
        "cryptography",
        "--hidden-import",
        "fastapi",
        "--hidden-import",
        "starlette",
        "--hidden-import",
        "pydantic",
        "--hidden-import",
        "core.database",
        "--hidden-import",
        "core.mongo_db",
        "--hidden-import",
        "core.security",
        "--hidden-import",
        "core.session_manager",
        "--hidden-import",
        "core.pipeline",
        "--hidden-import",
        "core.ocr_process",
        "--hidden-import",
        "core.vehicle_record",
        "--hidden-import",
        "core.ml_engine",
        "--hidden-import",
        "easyocr",
        "--hidden-import",
        "ultralytics",
        "--collect-submodules",
        "pymongo",
        "--collect-submodules",
        "dns",
        "--collect-submodules",
        "cryptography",
        "--collect-submodules",
        "easyocr",
        "--collect-submodules",
        "ultralytics",
        "desktop_app.py",
    ]
    if os.path.exists("Trafficnepalvideodemo_1440p.mp4"):
        cmd.extend(["--add-data", "Trafficnepalvideodemo_1440p.mp4;."])

    try:
        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd)
        print("\nBuild complete! Deliver the 'dist/ANPR_Guard' folder to your client.")
    finally:
        # Remove temporary models/easyocr copy from workspace so git stays clean
        tmp_easyocr = os.path.join("models", "easyocr")
        if bundled_easyocr and os.path.isdir(tmp_easyocr):
            shutil.rmtree(tmp_easyocr, ignore_errors=True)


if __name__ == "__main__":
    main()
