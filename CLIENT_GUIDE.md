# ANPR Guard — Client Delivery & Live Deployment Guide

## 1. Desktop Software Mode (Single PC / Client Workstation)
Double-click **`Start_ANPR_Desktop.bat`** (or run `.venv\Scripts\python.exe desktop_app.py`).
- Opens ANPR Guard in a standalone desktop window.
- Supports **Video Files** (local Browse dialog, workspace dropdown, path, upload, loop toggle), **Webcams**, and **Live CCTV RTSP Streams**.
- Automatically saves confirmed plate logs to SQLite (`data/anpr_logs.db`), plate thumbnails to `data/snapshots/`, and optional annotated recordings to `data/recordings/`.

## 2. Live Web & Network Mode (LAN / Remote / Public URL)
- **LAN / Local Network**: Double-click **`Start_ANPR_WebServer.bat`** (or run `.venv\Scripts\python.exe server.py --host 0.0.0.0 --port 8000 --open`).
  - Local access: `http://127.0.0.1:8000`
  - LAN / Client device access: printed in the console as `http://<YOUR-LAN-IP>:8000`
- **Password Protection** (recommended when exposed publicly):
  ```bash
  python server.py --host 0.0.0.0 --port 8000 --password your_secret_pass
  ```
- **Live Public HTTPS Link (Cloudflare Quick Tunnel)**: Double-click **`Start_ANPR_Public_Tunnel.bat`** (requires `cloudflared`: `winget install --id Cloudflare.cloudflared -e`) to get a shareable `https://*.trycloudflare.com` URL immediately.

## 3. Standalone Windows `.exe` Client Package
Run:
```bash
.venv\Scripts\python.exe build_client.py
```
This builds `dist/ANPR_Guard/ANPR_Guard.exe` with the web UI, YOLO weights, and EasyOCR models bundled for offline client execution. Zip and deliver the `dist/ANPR_Guard` folder to your client.

## 4. High-Security MongoDB Database
- By default, ANPR Guard connects to local MongoDB (`anpr_guard`) using `SCRAM-SHA-256` credentials stored encrypted in `data/mongo_config.enc`.
- Plate texts and image snapshots are encrypted at rest inside MongoDB using **AES-256-GCM (AEAD)** (`data/.anpr_aes256.key`) and linked with a tamper-evident **HMAC-SHA256** hash chain.
- To enforce mandatory authentication on the local MongoDB Windows service (`mongod.cfg`), right-click **`Enable_MongoDB_Auth.bat`** and select **Run as administrator**.
- You can also switch to a remote MongoDB Atlas (`mongodb+srv://...`) URI anytime via the **MongoDB • AES-256** security panel in the UI.

## 5. Live CCTV (RTSP) Notes
- Example RTSP URL: `rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101`
- If a camera temporarily disconnects, ANPR Guard automatically enters `RECONNECTING` mode and resumes as soon as the stream returns.
