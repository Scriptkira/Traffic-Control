(() => {
  const $ = (id) => document.getElementById(id);

  let sourceType = "file";
  let logMode = "live";
  let currentState = null;
  let lastStatus = "idle";
  let ws = null;
  let configDebounce = null;

  // Live mission clock
  setInterval(() => {
    const d = new Date();
    $("clock-badge").textContent = d.toTimeString().slice(0, 8);
  }, 500);

  // Subtle audible alert tone on BOLO Watchlist hit
  function playAlertTone() {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(880, ctx.currentTime);
      osc.frequency.setValueAtTime(1180, ctx.currentTime + 0.12);
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.35);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.36);
    } catch (_) {}
  }

  // ── Tabs ──────────────────────────────────────────────────────────
  $("source-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab");
    if (!btn) return;
    sourceType = btn.dataset.type;
    document.querySelectorAll("#source-tabs .tab").forEach((t) => {
      t.classList.toggle("active", t === btn);
    });
    ["file", "webcam", "rtsp"].forEach((t) => {
      $(`panel-${t}`).classList.toggle("hidden", t !== sourceType);
    });
  });

  $("log-mode-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab");
    if (!btn) return;
    logMode = btn.dataset.mode;
    document.querySelectorAll("#log-mode-tabs .tab").forEach((t) => {
      t.classList.toggle("active", t === btn);
    });
    $("filter-bar").classList.toggle("hidden", logMode === "watchlist");
    $("watchlist-bar").classList.toggle("hidden", logMode !== "watchlist");
    refreshLogs();
  });

  // ── API Helpers ───────────────────────────────────────────────────
  async function api(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        detail = body.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function showError(msg) {
    const el = $("session-error");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  // ── Boot & WebSocket ──────────────────────────────────────────────
  async function checkAuthAndBoot() {
    try {
      const auth = await api("/api/auth/status");
      if (auth.locked) {
        $("login-overlay").classList.remove("hidden");
        return;
      }
      $("login-overlay").classList.add("hidden");
      await fetchInitial();
      connectWebSocket();
      refreshSecurityBadge();
    } catch (err) {
      console.error("Boot error:", err);
    }
  }

  async function refreshSecurityBadge() {
    try {
      const sec = await api("/api/security/status");
      const btn = $("btn-security");
      const backend = sec.connection?.mongo_connected ? "MongoDB" : "SQLite Fallback";
      if (sec.integrity?.verified) {
        btn.textContent = sec.auth_enabled
          ? `${backend} • AES-256 • Locked`
          : `${backend} • AES-256`;
        btn.className = sec.connection?.mongo_connected
          ? "pill pill-ok pill-btn"
          : "pill pill-warn pill-btn";
      } else {
        btn.textContent = "Integrity Alert";
        btn.className = "pill pill-err pill-btn";
      }
    } catch (_) {}
  }

  async function fetchInitial() {
    try {
      const data = await api("/api/state");
      populateVideos(data.videos || []);
      renderRecordings(data.recordings || []);
      applyState(data.state);
    } catch (err) {
      console.error("Initial load error:", err);
    }
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "state") {
          applyState(msg.data);
        } else if (msg.type === "recordings") {
          renderRecordings(msg.data || []);
        } else if (msg.type === "plate") {
          const p = msg.data;
          $("ticker-text").textContent =
            `[${p.quality.toUpperCase()}] ${p.plate_text}  •  ${p.vehicle_class || "VEHICLE"}  •  ` +
            `NODE:${p.camera_id}  •  TRK:${p.track_id}  •  CONF:${Math.round((p.confidence || 0) * 100)}%`;

          if (p.watchlist_hit) {
            $("bolo-text").textContent = `${p.plate_text} (${p.vehicle_class}) @ ${p.camera_id} — ${p.watchlist_reason}`;
            $("bolo-banner").classList.remove("hidden");
            playAlertTone();
          }

          if (currentState) {
            currentState.recent_plates = [
              p,
              ...(currentState.recent_plates || []).filter((x) => x.id !== p.id),
            ].slice(0, 50);
          }
          if (logMode === "live") {
            renderPlateFeed(currentState ? currentState.recent_plates : [p]);
          } else if (logMode === "history") {
            refreshLogs();
          }
        }
      } catch (e) {
        console.error(e);
      }
    };
    ws.onclose = () => setTimeout(connectWebSocket, 1500);
  }

  function populateVideos(videos) {
    const sel = $("file-select");
    const prev = sel.value;
    sel.innerHTML = "";
    if (!videos.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No videos found — upload or browse";
      sel.appendChild(opt);
      return;
    }
    videos.forEach((v) => {
      const opt = document.createElement("option");
      opt.value = v.path;
      opt.textContent = `[${v.group}] ${v.name} (${v.size_mb} MB)`;
      sel.appendChild(opt);
    });
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
      sel.value = prev;
    }
  }

  function renderRecordings(recs) {
    const box = $("recordings-list");
    if (!recs.length) {
      box.innerHTML = '<span class="muted-text">No evidence recordings archived yet.</span>';
      return;
    }
    box.innerHTML = recs
      .map(
        (r) =>
          `<a class="rec-chip" href="${r.url}" download="${escapeHtml(r.name)}">` +
          `<span>${escapeHtml(r.name)}</span><span class="muted-text">${r.size_mb} MB</span></a>`
      )
      .join("");
  }

  // ── State Rendering ───────────────────────────────────────────────
  function applyState(st) {
    if (!st) return;
    const prevStatus = lastStatus;
    lastStatus = st.status;
    currentState = st;

    if (prevStatus !== "idle" && st.status === "idle") {
      api("/api/recordings").then((r) => renderRecordings(r.recordings || [])).catch(() => {});
    }

    const mBadge = $("model-badge");
    if (st.model_status === "ready") {
      mBadge.textContent = "Models Ready";
      mBadge.className = "pill pill-ok";
    } else if (st.model_status === "error") {
      mBadge.textContent = "Model Error";
      mBadge.className = "pill pill-err";
    } else {
      mBadge.textContent = "Models Loading";
      mBadge.className = "pill pill-warn";
    }

    const gBadge = $("gpu-badge");
    gBadge.textContent = st.gpu_available ? `GPU: ${st.gpu_name}` : "CPU Mode";
    gBadge.className = st.gpu_available ? "pill pill-ok" : "pill pill-warn";

    const sBadge = $("status-badge");
    const statusMap = {
      idle: ["Standby", "pill pill-idle"],
      starting: ["Connecting", "pill pill-warn"],
      running: [st.is_live_stream ? "Live Stream" : "Processing", "pill pill-live"],
      paused: ["Paused", "pill pill-warn"],
      reconnecting: ["Reconnecting", "pill pill-warn"],
      error: ["Error", "pill pill-err"],
    };
    const [label, cls] = statusMap[st.status] || ["Standby", "pill pill-idle"];
    sBadge.textContent = label;
    sBadge.className = cls;

    $("live-dot").classList.toggle("active", st.status === "running");
    $("fps-badge").textContent = `${(st.fps || 0).toFixed(1)} FPS`;
    $("res-badge").textContent = st.resolution || "--";

    $("source-label").textContent = st.source_name
      ? `${st.camera_id} • ${st.source_name}`
      : "No active video feed";

    if (st.status === "running" || st.status === "paused") {
      if (st.is_live_stream || !st.total_frames) {
        $("progress-label").textContent = `Frame ${st.frames_processed} • Live`;
        $("progress-bar").style.width = "100%";
      } else {
        const pct = Math.min(100, (st.frames_processed / st.total_frames) * 100);
        $("progress-label").textContent = `${st.frames_processed} / ${st.total_frames} (${pct.toFixed(0)}%)`;
        $("progress-bar").style.width = `${pct.toFixed(1)}%`;
      }
    } else {
      $("progress-label").textContent = "";
      $("progress-bar").style.width = "0%";
    }

    const active = ["running", "paused", "starting", "reconnecting"].includes(st.status);
    $("btn-stop").disabled = !active;
    $("btn-pause").disabled = !["running", "paused"].includes(st.status);
    $("btn-pause").textContent = st.status === "paused" ? "Resume" : "Pause";
    $("btn-snapshot").disabled = !["running", "paused"].includes(st.status);

    const recBtn = $("btn-record-live");
    recBtn.textContent = st.recording_enabled ? "Record: On" : "Record: Off";
    recBtn.className = st.recording_enabled
      ? "btn btn-recording btn-sm"
      : "btn btn-secondary btn-sm";
    $("rec-active-label").textContent =
      st.recording_enabled && st.recording_file ? `Recording: ${st.recording_file}` : "";

    if (st.error_message && st.status === "error") {
      showError(st.error_message);
    }

    const stats = st.stats || {};
    $("kpi-vehicles").textContent = stats.total_vehicles_tracked ?? 0;
    $("kpi-plates").textContent = stats.plates_detected ?? 0;
    $("kpi-full").textContent = stats.plates_full ?? 0;
    $("kpi-active").textContent = stats.active_tracks ?? 0;

    if (st.config) {
      if (document.activeElement !== $("slider-tripwire")) {
        const tv = Math.round((st.config.tripwire_y_ratio ?? 0.75) * 100);
        $("slider-tripwire").value = tv;
        $("val-tripwire").textContent = `${tv}%`;
      }
      if (document.activeElement !== $("slider-vehicle-conf")) {
        const vv = Math.round((st.config.vehicle_conf ?? 0.25) * 100);
        $("slider-vehicle-conf").value = vv;
        $("val-vehicle-conf").textContent = (vv / 100).toFixed(2);
      }
      if (document.activeElement !== $("slider-plate-conf")) {
        const pv = Math.round((st.config.plate_conf ?? 0.30) * 100);
        $("slider-plate-conf").value = pv;
        $("val-plate-conf").textContent = (pv / 100).toFixed(2);
      }
      if (document.activeElement !== $("slider-ocr-conf")) {
        const ov = Math.round((st.config.ocr_conf ?? 0.25) * 100);
        $("slider-ocr-conf").value = ov;
        $("val-ocr-conf").textContent = (ov / 100).toFixed(2);
      }
      $("ocr-toggle").checked = !!st.config.ocr_enabled;
      if ($("perf-mode-select") && document.activeElement !== $("perf-mode-select")) {
        $("perf-mode-select").value = st.config.perf_mode || "auto";
      }
    }

    if (logMode === "live") {
      renderPlateFeed(st.recent_plates || []);
    }
  }

  // ── Intelligence Feed & Watchlist ─────────────────────────────────
  function renderPlateFeed(rows) {
    const feed = $("plate-feed");
    const search = $("log-search").value.trim().toUpperCase();
    const quality = $("log-quality").value;

    const filtered = (rows || []).filter((r) => {
      if (quality && r.quality !== quality) return false;
      if (search) {
        const hay = `${r.plate_text} ${r.camera_id} ${r.source_name} ${r.vehicle_class || ""}`.toUpperCase();
        if (!hay.includes(search)) return false;
      }
      return true;
    });

    if (!filtered.length) {
      feed.innerHTML = '<div class="empty-feed">No matching intercepts recorded yet.</div>';
      return;
    }

    feed.innerHTML = filtered
      .map((r) => {
        const thumb = r.snapshot_file
          ? `<img class="plate-thumb" src="/snapshots/${encodeURIComponent(r.snapshot_file)}" alt="${escapeHtml(r.plate_text)}" data-full="/snapshots/${encodeURIComponent(r.snapshot_file)}" data-caption="${escapeHtml(r.plate_text)} • ${escapeHtml(r.camera_id)} • ${escapeHtml(r.detected_at)}" />`
          : `<div class="plate-thumb-placeholder">NO CROP</div>`;
        const qCls =
          r.quality === "full"
            ? "q-full"
            : r.quality === "digits"
            ? "q-digits"
            : "q-partial";
        const confPct = Math.round((r.confidence || 0) * 100);
        const boloCls = r.watchlist_hit ? "bolo-hit" : "";
        return `
          <div class="plate-item ${boloCls}">
            ${thumb}
            <div class="plate-info">
              <div class="plate-top">
                <span class="plate-number">${escapeHtml(r.plate_text)}</span>
                <span class="q-badge ${qCls}">${escapeHtml(r.quality)}</span>
              </div>
              <div class="plate-meta">
                <span>TRK:${r.track_id} • ${escapeHtml(r.vehicle_class || "Vehicle")} • ${confPct}%</span>
                <span>${escapeHtml(r.detected_at.slice(11))}</span>
              </div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderWatchlist(items) {
    const feed = $("plate-feed");
    if (!items.length) {
      feed.innerHTML = '<div class="empty-feed">Watchlist is empty. Flag a plate above to enable live BOLO alerts.</div>';
      return;
    }
    feed.innerHTML = items
      .map(
        (it) => `
        <div class="plate-item bolo-hit">
          <div class="plate-info">
            <div class="plate-top">
              <span class="plate-number">${escapeHtml(it.plate_pattern)}</span>
              <button type="button" class="btn btn-secondary btn-sm btn-del-bolo" data-id="${it.id}">Remove</button>
            </div>
            <div class="plate-meta">
              <span>${escapeHtml(it.reason)}</span>
              <span>${escapeHtml(it.created_at)}</span>
            </div>
          </div>
        </div>
      `
      )
      .join("");
  }

  async function refreshLogs() {
    if (logMode === "live") {
      renderPlateFeed(currentState ? currentState.recent_plates : []);
      return;
    }
    if (logMode === "watchlist") {
      try {
        const data = await api("/api/watchlist");
        renderWatchlist(data.items || []);
      } catch (e) {
        console.error(e);
      }
      return;
    }
    const search = encodeURIComponent($("log-search").value.trim());
    const quality = encodeURIComponent($("log-quality").value);
    try {
      const data = await api(`/api/logs?search=${search}&quality=${quality}&limit=200`);
      renderPlateFeed(data.rows || []);
    } catch (e) {
      console.error(e);
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ── Actions ───────────────────────────────────────────────────────
  $("bolo-dismiss").addEventListener("click", () => $("bolo-banner").classList.add("hidden"));

  $("btn-add-bolo").addEventListener("click", async () => {
    const plate = $("bolo-plate-input").value.trim();
    const reason = $("bolo-reason-input").value.trim() || "BOLO Alert";
    if (!plate) return;
    try {
      await api("/api/watchlist", {
        method: "POST",
        body: JSON.stringify({ plate_pattern: plate, reason }),
      });
      $("bolo-plate-input").value = "";
      $("bolo-reason-input").value = "";
      refreshLogs();
    } catch (err) {
      showError(err.message);
    }
  });

  $("plate-feed").addEventListener("click", async (e) => {
    const del = e.target.closest(".btn-del-bolo");
    if (del) {
      await api(`/api/watchlist/${del.dataset.id}`, { method: "DELETE" });
      refreshLogs();
      return;
    }
    const img = e.target.closest(".plate-thumb");
    if (img) openLightbox(img.dataset.full, img.dataset.caption);
  });

  $("btn-start").addEventListener("click", async () => {
    showError("");
    let src = "";
    if (sourceType === "file") {
      src = $("file-path").value.trim() || $("file-select").value;
    } else if (sourceType === "webcam") {
      src = $("webcam-index").value.trim() || "0";
    } else {
      src = $("rtsp-url").value.trim();
    }
    if (!src) {
      showError("Select or specify an optical source before engaging.");
      return;
    }
    $("btn-start").disabled = true;
    try {
      const res = await api("/api/session/start", {
        method: "POST",
        body: JSON.stringify({
          source_type: sourceType,
          source: src,
          camera_id: $("camera-id").value.trim() || "CAM-01",
          loop: $("loop-checkbox").checked,
          record: $("record-start-checkbox").checked,
        }),
      });
      applyState(res.state);
    } catch (err) {
      showError(err.message);
    } finally {
      $("btn-start").disabled = false;
    }
  });

  $("btn-pause").addEventListener("click", async () => {
    if (!currentState) return;
    const ep = currentState.status === "paused" ? "/api/session/resume" : "/api/session/pause";
    const res = await api(ep, { method: "POST" });
    applyState(res.state);
  });

  $("btn-stop").addEventListener("click", async () => {
    const res = await api("/api/session/stop", { method: "POST" });
    applyState(res.state);
    const recs = await api("/api/recordings");
    renderRecordings(recs.recordings || []);
  });

  $("btn-record-live").addEventListener("click", async () => {
    const res = await api("/api/session/record", {
      method: "POST",
      body: JSON.stringify({ enable: null }),
    });
    applyState(res.state);
    renderRecordings(res.recordings || []);
  });

  $("btn-snapshot").addEventListener("click", async () => {
    try {
      const res = await api("/api/session/snapshot", { method: "POST" });
      openLightbox(res.url, `EVIDENCE STILL: ${res.filename}`);
    } catch (err) {
      showError(err.message);
    }
  });

  $("btn-fullscreen").addEventListener("click", () => {
    const vp = $("video-viewport");
    if (!document.fullscreenElement) vp.requestFullscreen?.();
    else document.exitFullscreen?.();
  });

  $("btn-browse-file").addEventListener("click", async () => {
    try {
      const res = await api("/api/browse-file", { method: "POST" });
      if (res.ok && res.path) $("file-path").value = res.path;
    } catch (_) {
      showError("Local browse unavailable over remote link — use Upload Evidence instead.");
    }
  });

  $("video-upload").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    $("upload-status").textContent = "Uploading...";
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      populateVideos(data.videos || []);
      $("file-select").value = data.path;
      $("file-path").value = "";
      $("upload-status").textContent = `Uploaded ${data.filename}`;
    } catch (err) {
      $("upload-status").textContent = err.message;
    }
  });

  function pushRuntimeConfig() {
    clearTimeout(configDebounce);
    configDebounce = setTimeout(async () => {
      try {
        await api("/api/config", {
          method: "POST",
          body: JSON.stringify({
            tripwire_y_ratio: Number($("slider-tripwire").value) / 100,
            vehicle_conf: Number($("slider-vehicle-conf").value) / 100,
            plate_conf: Number($("slider-plate-conf").value) / 100,
            ocr_conf: Number($("slider-ocr-conf").value) / 100,
            ocr_enabled: $("ocr-toggle").checked,
            perf_mode: $("perf-mode-select") ? $("perf-mode-select").value : "auto",
          }),
        });
      } catch (e) {
        console.error(e);
      }
    }, 120);
  }

  $("slider-tripwire").addEventListener("input", (e) => {
    $("val-tripwire").textContent = `${e.target.value}%`;
    pushRuntimeConfig();
  });
  $("slider-vehicle-conf").addEventListener("input", (e) => {
    $("val-vehicle-conf").textContent = (Number(e.target.value) / 100).toFixed(2);
    pushRuntimeConfig();
  });
  $("slider-plate-conf").addEventListener("input", (e) => {
    $("val-plate-conf").textContent = (Number(e.target.value) / 100).toFixed(2);
    pushRuntimeConfig();
  });
  $("slider-ocr-conf").addEventListener("input", (e) => {
    $("val-ocr-conf").textContent = (Number(e.target.value) / 100).toFixed(2);
    pushRuntimeConfig();
  });
  $("ocr-toggle").addEventListener("change", pushRuntimeConfig);
  if ($("perf-mode-select")) {
    $("perf-mode-select").addEventListener("change", pushRuntimeConfig);
  }

  $("log-search").addEventListener("input", () => {
    updateExportHref();
    refreshLogs();
  });
  $("log-quality").addEventListener("change", () => {
    updateExportHref();
    refreshLogs();
  });

  function updateExportHref() {
    const search = encodeURIComponent($("log-search").value.trim());
    const quality = encodeURIComponent($("log-quality").value);
    $("btn-export-csv").href = `/api/logs/export?search=${search}&quality=${quality}`;
  }

  $("btn-clear-logs").addEventListener("click", async () => {
    if (!confirm("Purge all encrypted plate intelligence records?")) return;
    await api("/api/logs", { method: "DELETE" });
    if (currentState) currentState.recent_plates = [];
    refreshLogs();
    refreshSecurityBadge();
  });

  // Security Modal & Login
  async function loadSecurityModal() {
    const sec = await api("/api/security/status");
    const ig = sec.integrity || {};
    const conn = sec.connection || {};
    $("sec-integrity-box").innerHTML = `
      <div><strong>Active Database:</strong> ${escapeHtml(conn.backend || ig.backend)} (${escapeHtml(conn.database || ig.database)})</div>
      <div><strong>Endpoint:</strong> <span class="mono">${escapeHtml(conn.mongo_uri_masked || "")}</span></div>
      <div><strong>Encryption Cipher:</strong> ${escapeHtml(ig.encryption)}</div>
      <div><strong>Integrity Chain:</strong> ${escapeHtml(ig.hash_chain)} —
        <span style="color:${ig.verified ? '#22c55e' : '#ef4444'};font-weight:700;">
          ${ig.verified ? 'VERIFIED' : 'TAMPERED'}
        </span> (${ig.total_records || 0} records)
      </div>
      <div><strong>Operator Lock:</strong> ${sec.auth_enabled ? 'Enabled' : 'Disabled'}</div>
    `;
    if (conn.database) $("mongo-db-input").value = conn.database;
    const list = $("audit-list");
    list.innerHTML =
      (sec.audit_logs || [])
        .map(
          (a) =>
            `<div class="audit-row"><span class="mono">${escapeHtml(a.timestamp)}</span> ` +
            `<strong>${escapeHtml(a.action)}</strong> (${escapeHtml(a.actor)}): ${escapeHtml(a.detail)}</div>`
        )
        .join("") || '<div class="muted-text">No security audit events recorded yet.</div>';
    refreshSecurityBadge();
  }

  $("btn-security").addEventListener("click", async () => {
    $("sec-msg").textContent = "";
    $("mongo-msg").textContent = "";
    $("security-modal").classList.remove("hidden");
    await loadSecurityModal();
  });
  $("security-close").addEventListener("click", () => $("security-modal").classList.add("hidden"));
  $("btn-sec-verify").addEventListener("click", loadSecurityModal);

  $("btn-mongo-connect").addEventListener("click", async () => {
    $("mongo-msg").textContent = "Testing encrypted MongoDB connection...";
    try {
      const res = await api("/api/security/mongodb", {
        method: "POST",
        body: JSON.stringify({
          uri: $("mongo-uri-input").value.trim(),
          db_name: $("mongo-db-input").value.trim() || "anpr_guard",
        }),
      });
      $("mongo-uri-input").value = "";
      $("mongo-msg").textContent = `Connected to MongoDB (${res.connection.database}). URI encrypted on disk.`;
      await loadSecurityModal();
    } catch (err) {
      $("mongo-msg").textContent = err.message;
    }
  });

  async function handleSecEnable() {
    const pw = $("sec-password").value;
    try {
      await api("/api/security/configure", {
        method: "POST",
        body: JSON.stringify({ enable: true, password: pw }),
      });
      $("sec-password").value = "";
      $("sec-msg").textContent = "Clearance password lock enabled.";
      await loadSecurityModal();
    } catch (err) {
      $("sec-msg").textContent = err.message;
    }
  }
  if ($("sec-password-form")) {
    $("sec-password-form").addEventListener("submit", (e) => {
      e.preventDefault();
      handleSecEnable();
    });
  } else {
    $("btn-sec-enable").addEventListener("click", handleSecEnable);
  }

  $("btn-sec-disable").addEventListener("click", async () => {
    await api("/api/security/configure", {
      method: "POST",
      body: JSON.stringify({ enable: false, password: "" }),
    });
    $("sec-msg").textContent = "Clearance password lock disabled.";
    await loadSecurityModal();
  });

  async function handleLogin() {
    $("login-error").classList.add("hidden");
    try {
      await api("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ password: $("login-password").value }),
      });
      $("login-password").value = "";
      await checkAuthAndBoot();
    } catch (err) {
      $("login-error").textContent = err.message;
      $("login-error").classList.remove("hidden");
    }
  }
  if ($("login-form")) {
    $("login-form").addEventListener("submit", (e) => {
      e.preventDefault();
      handleLogin();
    });
  } else {
    $("btn-login").addEventListener("click", handleLogin);
    $("login-password").addEventListener("keydown", (e) => {
      if (e.key === "Enter") $("btn-login").click();
    });
  }

  function openLightbox(src, caption) {
    $("lightbox-img").src = src;
    $("lightbox-caption").textContent = caption || "";
    $("lightbox").classList.remove("hidden");
  }
  $("lightbox-close").addEventListener("click", () => $("lightbox").classList.add("hidden"));
  $("lightbox").addEventListener("click", (e) => {
    if (e.target === $("lightbox")) $("lightbox").classList.add("hidden");
  });

  async function refreshMLStatus() {
    try {
      const m = await api("/api/ml/status");
      const badge = $("ml-badge");
      const txt = $("ml-stats-text");
      if (!badge || !txt) return;
      const metrics = m.metrics || {};
      if (m.model_ready && metrics.val_f1 !== undefined) {
        badge.textContent = `F1 ${(metrics.val_f1 * 100).toFixed(1)}%`;
        badge.style.color = "#22c55e";
      } else {
        badge.textContent = m.model_ready ? "Trained" : "Untrained";
      }
      txt.textContent =
        `CPU: ${m.cpu_cores}T (${m.cpu_percent}%) • RAM: ${m.ram_percent}% • GPU: ${m.gpu_vram_mb}/${m.gpu_vram_total_mb}MB • ` +
        `Samples: ${m.live_samples} • YOLO Crops: ${m.yolo_pseudo_labels}`;
    } catch (_) {}
  }

  if ($("btn-ml-train")) {
    $("btn-ml-train").addEventListener("click", async () => {
      const btn = $("btn-ml-train");
      btn.disabled = true;
      btn.textContent = "Training on GPU/CPU...";
      try {
        const res = await api("/api/ml/train?finetune_yolo=false", { method: "POST" });
        const r = res.report || {};
        $("ml-badge").textContent = `F1 ${((r.val_f1 || 0) * 100).toFixed(1)}%`;
        $("ml-badge").style.color = "#22c55e";
        await refreshMLStatus();
      } catch (err) {
        showError(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Train ML Optimizer (CPU+GPU)";
      }
    });
  }

  refreshMLStatus();
  setInterval(refreshMLStatus, 5000);
  checkAuthAndBoot();
})();
