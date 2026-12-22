/* AHP Live Studio — Vanilla ES6 Frontend (100% offline, Web Audio + Canvas FFT) */

(() => {
  "use strict";

  const SAMPLE_RATE_DEFAULT = 16000;
  const FFT_SIZE = 512;
  const FFT_HOP = 128;
  const MAX_SPECTRO_HZ = 4000;

  const PROBE_FREQS = [1875, 2625];
  const ACK_FREQS = [2125, 2875];
  const GUARD_FREQS = [1625, 2000, 2250, 2375, 2500, 2750, 3000];

  // Application state
  const state = {
    config: null,
    ws: null,
    running: false,
    speed: "realtime",
    peerIsHuman: false,
    audioEnabled: true,
    audioCtx: null,
    nextPlayTime: 0,
    currentState: "IDLE_VOICE",
    visitedStates: new Set(["IDLE_VOICE"]),
    turnCount: 0,
    wireBytesTotal: 0,
    framesTotal: 0,
    framesMap: new Map(),
    sampleRate: SAMPLE_RATE_DEFAULT,
    waveformTail: new Float32Array(2048),
    spectroColumnBuf: null,
    activeSources: new Set(),
    benchmarksLoaded: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  // Precomputed Hann window and Inferno-like colormap LUT (256 x 4 RGBA)
  const hannWindow = new Float32Array(FFT_SIZE);
  for (let i = 0; i < FFT_SIZE; i++) {
    hannWindow[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (FFT_SIZE - 1)));
  }

  const COLOR_STOPS = [
    [0.0, 7, 13, 24],
    [0.2, 27, 22, 66],
    [0.42, 92, 32, 114],
    [0.64, 180, 58, 84],
    [0.84, 238, 134, 34],
    [1.0, 246, 232, 110],
  ];
  const colorLUT = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = COLOR_STOPS[0];
    let s1 = COLOR_STOPS[COLOR_STOPS.length - 1];
    for (let k = 0; k < COLOR_STOPS.length - 1; k++) {
      if (t >= COLOR_STOPS[k][0] && t <= COLOR_STOPS[k + 1][0]) {
        s0 = COLOR_STOPS[k];
        s1 = COLOR_STOPS[k + 1];
        break;
      }
    }
    const f = s1[0] === s0[0] ? 0 : (t - s0[0]) / (s1[0] - s0[0]);
    colorLUT[i * 4] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    colorLUT[i * 4 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    colorLUT[i * 4 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    colorLUT[i * 4 + 3] = 255;
  }

  // Iterative in-place Radix-2 Cooley-Tukey FFT
  const fftRe = new Float32Array(FFT_SIZE);
  const fftIm = new Float32Array(FFT_SIZE);
  const fftBitRev = new Uint16Array(FFT_SIZE);
  const fftLogN = Math.round(Math.log2(FFT_SIZE));
  for (let i = 0; i < FFT_SIZE; i++) {
    let x = i;
    let y = 0;
    for (let b = 0; b < fftLogN; b++) {
      y = (y << 1) | (x & 1);
      x >>= 1;
    }
    fftBitRev[i] = y;
  }

  function computeMagnitudeDb(samples, offset, outDb, maxBin) {
    for (let i = 0; i < FFT_SIZE; i++) {
      const idx = fftBitRev[i];
      const s = offset + i < samples.length ? samples[offset + i] : 0;
      fftRe[idx] = s * hannWindow[i];
      fftIm[idx] = 0;
    }
    for (let size = 2; size <= FFT_SIZE; size <<= 1) {
      const half = size >> 1;
      const angle = (-2 * Math.PI) / size;
      const wMulRe = Math.cos(angle);
      const wMulIm = Math.sin(angle);
      for (let start = 0; start < FFT_SIZE; start += size) {
        let wRe = 1;
        let wIm = 0;
        for (let k = 0; k < half; k++) {
          const i1 = start + k;
          const i2 = i1 + half;
          const tRe = wRe * fftRe[i2] - wIm * fftIm[i2];
          const tIm = wRe * fftIm[i2] + wIm * fftRe[i2];
          fftRe[i2] = fftRe[i1] - tRe;
          fftIm[i2] = fftIm[i1] - tIm;
          fftRe[i1] += tRe;
          fftIm[i1] += tIm;
          const nextWRe = wRe * wMulRe - wIm * wMulIm;
          wIm = wRe * wMulIm + wIm * wMulRe;
          wRe = nextWRe;
        }
      }
    }
    const norm = 2 / FFT_SIZE;
    for (let b = 0; b <= maxBin; b++) {
      const mag = Math.hypot(fftRe[b], fftIm[b]) * norm;
      outDb[b] = 20 * Math.log10(Math.max(mag, 1e-5));
    }
  }

  // Decode base64 little-endian PCM16 into Float32Array [-1, 1]
  function decodePcm16B64(b64) {
    if (!b64) return new Float32Array(0);
    const bin = atob(b64);
    const nBytes = bin.length;
    const nSamples = nBytes >> 1;
    const out = new Float32Array(nSamples);
    for (let i = 0; i < nSamples; i++) {
      const lo = bin.charCodeAt(i * 2);
      const hi = bin.charCodeAt(i * 2 + 1);
      let v = (hi << 8) | lo;
      if (v >= 0x8000) v -= 0x10000;
      out[i] = v / 32768;
    }
    return out;
  }

  // Web Audio API playback scheduler
  function ensureAudioCtx() {
    if (!state.audioCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        state.audioCtx = new AudioCtx();
      }
    }
    if (state.audioCtx && state.audioCtx.state === "suspended") {
      state.audioCtx.resume().catch(() => {});
    }
    return state.audioCtx;
  }

  function stopAudioPlayback() {
    for (const src of state.activeSources) {
      try {
        src.stop();
      } catch (_) {}
    }
    state.activeSources.clear();
    if (state.audioCtx) {
      state.nextPlayTime = state.audioCtx.currentTime;
    }
  }

  function scheduleAudio(samples, sampleRate) {
    if (!state.audioEnabled || !samples.length || state.speed === "fast") return;
    const ctx = ensureAudioCtx();
    if (!ctx) return;
    const buffer = ctx.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples, 0);
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    const now = ctx.currentTime;
    const startAt = Math.max(now + 0.02, state.nextPlayTime);
    src.start(startAt);
    state.nextPlayTime = startAt + buffer.duration;
    state.activeSources.add(src);
    src.onended = () => state.activeSources.delete(src);
  }

  // Canvas initialization & drawing
  function drawSpectrogramGuides(ctx, w, h) {
    const hzToY = (hz) => h - (hz / MAX_SPECTRO_HZ) * h;
    ctx.save();
    // Telephony passband dashed lines (300 Hz & 3400 Hz)
    ctx.strokeStyle = "rgba(240, 228, 66, 0.72)";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 4]);
    [300, 3400].forEach((hz) => {
      const y = Math.round(hzToY(hz)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Frequency scale labels on left edge
    ctx.font = '10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "rgba(230, 237, 247, 0.78)";
    [500, 1000, 2000, 3000, 3400].forEach((hz) => {
      const y = hzToY(hz);
      ctx.fillText(`${hz}`, 4, Math.max(10, Math.min(h - 3, y - 2)));
    });

    // Right-edge ticks for Probe & ACK tones
    PROBE_FREQS.forEach((hz) => {
      const y = hzToY(hz);
      ctx.fillStyle = "#56B4E9";
      ctx.fillRect(w - 10, y - 1.5, 10, 3);
    });
    ACK_FREQS.forEach((hz) => {
      const y = hzToY(hz);
      ctx.fillStyle = "#009E73";
      ctx.fillRect(w - 10, y - 1.5, 10, 3);
    });
    ctx.restore();
  }

  function clearCanvases() {
    const wCanvas = $("waveformCanvas");
    const wCtx = wCanvas.getContext("2d");
    wCtx.fillStyle = "#070d16";
    wCtx.fillRect(0, 0, wCanvas.width, wCanvas.height);
    wCtx.strokeStyle = "rgba(86, 180, 233, 0.25)";
    wCtx.beginPath();
    wCtx.moveTo(0, wCanvas.height / 2);
    wCtx.lineTo(wCanvas.width, wCanvas.height / 2);
    wCtx.stroke();

    const sCanvas = $("spectrogramCanvas");
    const sCtx = sCanvas.getContext("2d");
    sCtx.fillStyle = "#070d16";
    sCtx.fillRect(0, 0, sCanvas.width, sCanvas.height);
    drawSpectrogramGuides(sCtx, sCanvas.width, sCanvas.height);
    state.waveformTail.fill(0);
  }

  function renderWaveform(samples) {
    const canvas = $("waveformCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const mid = h / 2;

    // Keep latest samples window for smooth trace
    const view = state.waveformTail;
    if (samples.length >= view.length) {
      view.set(samples.subarray(samples.length - view.length));
    } else {
      view.copyWithin(0, samples.length);
      view.set(samples, view.length - samples.length);
    }

    ctx.fillStyle = "#070d16";
    ctx.fillRect(0, 0, w, h);

    // Center axis
    ctx.strokeStyle = "rgba(108, 127, 153, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    // Waveform envelope
    const step = view.length / w;
    ctx.strokeStyle = "#56B4E9";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let x = 0; x < w; x++) {
      const start = Math.floor(x * step);
      const end = Math.min(view.length, Math.max(start + 1, Math.floor((x + 1) * step)));
      let peak = 0;
      for (let i = start; i < end; i++) {
        if (Math.abs(view[i]) > Math.abs(peak)) peak = view[i];
      }
      const y = mid - peak * (mid - 6);
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  function pushSpectrogramSamples(samples, sampleRate) {
    if (!samples.length) return;
    const canvas = $("spectrogramCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const maxBin = Math.min(FFT_SIZE >> 1, Math.ceil((MAX_SPECTRO_HZ * FFT_SIZE) / sampleRate));
    const dbBuf = new Float32Array(maxBin + 1);

    // Limit columns added per chunk so massive voice bursts stay fast and visible
    const totalFrames = Math.max(1, Math.floor((samples.length - FFT_SIZE) / FFT_HOP) + 1);
    const maxCols = 90;
    const stride = Math.max(1, Math.ceil(totalFrames / maxCols));
    const nCols = Math.max(1, Math.ceil(totalFrames / stride));
    const colW = nCols > 40 ? 2 : 3;
    const shiftPx = Math.min(w - 16, nCols * colW);

    // Shift existing spectrogram left
    if (shiftPx > 0) {
      ctx.drawImage(canvas, shiftPx, 0, w - shiftPx, h, 0, 0, w - shiftPx, h);
    }

    const colImg = ctx.createImageData(shiftPx, h);
    const data = colImg.data;
    const minDb = -74;
    const maxDb = -10;
    const invRange = 1 / (maxDb - minDb);

    let pxX = 0;
    for (let f = 0; f < totalFrames && pxX < shiftPx; f += stride) {
      const sampleOffset = f * FFT_HOP;
      computeMagnitudeDb(samples, sampleOffset, dbBuf, maxBin);
      const drawW = Math.min(colW, shiftPx - pxX);
      for (let y = 0; y < h; y++) {
        const hz = ((h - 1 - y) / h) * MAX_SPECTRO_HZ;
        const binF = (hz * FFT_SIZE) / sampleRate;
        const b0 = Math.floor(binF);
        const b1 = Math.min(maxBin, b0 + 1);
        const frac = binF - b0;
        const db = dbBuf[b0] * (1 - frac) + dbBuf[b1] * frac;
        const norm = Math.max(0, Math.min(1, (db - minDb) * invRange));
        const lutIdx = Math.round(norm * 255) * 4;
        const r = colorLUT[lutIdx];
        const g = colorLUT[lutIdx + 1];
        const b = colorLUT[lutIdx + 2];
        for (let dx = 0; dx < drawW; dx++) {
          const p = (y * shiftPx + pxX + dx) * 4;
          data[p] = r;
          data[p + 1] = g;
          data[p + 2] = b;
          data[p + 3] = 255;
        }
      }
      pxX += drawW;
    }

    ctx.putImageData(colImg, w - shiftPx, 0);
    drawSpectrogramGuides(ctx, w, h);
  }

  function processAudioEvent(event) {
    if (!event.audio_pcm16_b64) return;
    const samples = decodePcm16B64(event.audio_pcm16_b64);
    if (!samples.length) return;
    renderWaveform(samples);
    pushSpectrogramSamples(samples, state.sampleRate);
    scheduleAudio(samples, state.sampleRate);
  }

  // UI helpers
  function setWsStatus(text, kind) {
    $("wsStatus").textContent = text;
    const dot = $("wsDot");
    dot.className = "ws-dot" + (kind ? " " + kind : "");
  }

  function updateLinkPill() {
    if (!state.config) return;
    const codecObj = state.config.codecs.find((c) => c.id === $("codecSelect").value);
    const phyObj = state.config.phy_modes.find((p) => p.id === $("phySelect").value);
    const snrText = $("snrCleanCheck").checked ? "Clean" : `${$("snrRange").value} dB`;
    const cLabel = codecObj ? codecObj.id.toUpperCase() : $("codecSelect").value;
    const pLabel = phyObj ? phyObj.label : $("phySelect").value;
    $("linkLabel").textContent = `${cLabel} • ${pLabel} • ${snrText}`;
  }

  function updateAgentHeader() {
    const isHuman = state.peerIsHuman;
    $("agentBName").textContent = isHuman ? "Human" : "Agent B";
    $("agentBRole").textContent = isHuman ? "Clinic Receptionist" : "Clinic Booking AI";
    $("agentBAvatar").textContent = isHuman ? "H" : "B";
    $("agentBAvatar").classList.toggle("human", isHuman);
  }

  function setPipelineMode(isModem) {
    const badgeA = $("pipelineBadgeA");
    const badgeB = $("pipelineBadgeB");
    const cardA = $("agentACard");
    const cardB = $("agentBCard");
    if (isModem && !state.peerIsHuman) {
      badgeA.textContent = "ASR·TTS MUTED — MODEM";
      badgeB.textContent = "ASR·TTS MUTED — MODEM";
      badgeA.className = "pipeline-badge muted";
      badgeB.className = "pipeline-badge muted";
      cardA.classList.add("modem-mode");
      cardB.classList.add("modem-mode");
      $("linkPulse").className = "link-pulse modem";
      document.querySelector(".link-track").className = "link-track modem";
    } else {
      badgeA.textContent = "VOICE ACTIVE";
      badgeB.textContent = "VOICE ACTIVE";
      badgeA.className = "pipeline-badge voice";
      badgeB.className = "pipeline-badge voice";
      cardA.classList.remove("modem-mode");
      cardB.classList.remove("modem-mode");
      $("linkPulse").className = state.running ? "link-pulse active" : "link-pulse";
      document.querySelector(".link-track").className = state.running ? "link-track active" : "link-track";
    }
  }

  function setFsmState(newState, reason, tMs) {
    if (!newState) return;
    const prev = state.currentState;
    state.currentState = newState;
    state.visitedStates.add(newState);
    $("currentStateChip").textContent = newState;

    document.querySelectorAll(".fsm-node").forEach((node) => {
      const s = node.getAttribute("data-state");
      node.classList.toggle("active", s === newState);
      node.classList.toggle("visited", state.visitedStates.has(s));
    });

    // Enable "Drop Next Frame" prominently during DATA_TRANSFER (or KEY_EXCHANGE right before)
    const canDrop = state.running && !state.peerIsHuman && (newState === "DATA_TRANSFER" || newState === "RESUME_REQUEST");
    $("dropNextBtn").disabled = !canDrop;

    // Highlight modem vs voice pipeline
    const isModem = ["KEY_EXCHANGE", "DATA_TRANSFER", "RESUME_REQUEST"].includes(newState);
    setPipelineMode(isModem);

    if (prev !== newState && reason !== undefined) {
      const log = $("transitionLog");
      if (log.querySelector(".muted-sm")) log.innerHTML = "";
      const row = document.createElement("div");
      row.className = "tr-item";
      const tSec = ((tMs || 0) / 1000).toFixed(2);
      row.innerHTML = `[${tSec}s] ${prev} → <strong>${newState}</strong>${reason ? " — " + escapeHtml(reason) : ""}`;
      log.appendChild(row);
      log.scrollTop = log.scrollHeight;
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function appendTranscript(kind, label, text, tMs) {
    const feed = $("transcriptFeed");
    if (feed.querySelector(".empty-state")) feed.innerHTML = "";
    const div = document.createElement("div");
    div.className = `bubble ${kind}`;
    const ts = `${((tMs || 0) / 1000).toFixed(2)} s`;
    div.innerHTML = `<div class="bubble-head"><span>${escapeHtml(label)}</span><span class="mono">${ts}</span></div><div>${escapeHtml(text)}</div>`;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
    if (kind === "agent_a" || kind === "agent_b" || kind === "human") {
      state.turnCount += 1;
      $("turnCount").textContent = `${state.turnCount} turn${state.turnCount === 1 ? "" : "s"}`;
    }
  }

  function appendWireLog(text, cls) {
    const log = $("wireLog");
    if (log.querySelector(".muted-sm")) log.innerHTML = "";
    const div = document.createElement("div");
    div.className = `wire-line ${cls || ""}`;
    div.textContent = text;
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }

  // Normalize Goertzel bins across possible backend shapes into [{freq, db, group}]
  function normalizeGoertzelBins(bins) {
    if (!bins) return [];
    const items = [];
    if (Array.isArray(bins)) {
      bins.forEach((b) => {
        const freq = Number(b.freq_hz ?? b.freq ?? 0);
        const db = Number(b.db ?? b.magnitude_db ?? b.power_db ?? -60);
        const group = b.group || (PROBE_FREQS.includes(freq) ? "probe" : ACK_FREQS.includes(freq) ? "ack" : "guard");
        if (freq > 0) items.push({ freq, db, group });
      });
    } else if (typeof bins === "object") {
      const hasGroups = bins.probe || bins.ack || bins.guard;
      if (hasGroups) {
        ["probe", "ack", "guard"].forEach((grp) => {
          const sub = bins[grp];
          if (!sub || typeof sub !== "object") return;
          Object.entries(sub).forEach(([k, v]) => {
            const freq = Number(String(k).replace(/[^\d.]/g, ""));
            const db = Number(v);
            if (!Number.isNaN(freq) && !Number.isNaN(db)) {
              items.push({ freq, db, group: grp });
            }
          });
        });
      } else {
        Object.entries(bins).forEach(([k, v]) => {
          const freq = Number(String(k).replace(/[^\d.]/g, ""));
          const db = Number(v);
          if (!Number.isNaN(freq) && !Number.isNaN(db)) {
            const group = PROBE_FREQS.includes(freq) ? "probe" : ACK_FREQS.includes(freq) ? "ack" : "guard";
            items.push({ freq, db, group });
          }
        });
      }
    }
    items.sort((a, b) => a.freq - b.freq);
    return items;
  }

  function renderGoertzelBins(bins) {
    const chart = $("goertzelChart");
    const items = normalizeGoertzelBins(bins);
    if (!items.length) return;
    // Detect whether values are normalized in [-60, 0] dB or linear [0, 1]
    const allPos = items.every((it) => it.db >= 0 && it.db <= 1.01);
    chart.innerHTML = "";
    items.forEach((it) => {
      const pct = allPos
        ? Math.max(4, Math.min(100, it.db * 100))
        : Math.max(4, Math.min(100, ((it.db + 60) / 60) * 100));
      const col = document.createElement("div");
      col.className = "gbar-col";
      col.title = `${it.freq} Hz (${it.group.toUpperCase()}): ${it.db.toFixed(1)}${allPos ? "" : " dB"}`;
      col.innerHTML = `
        <div class="gbar-track">
          <div class="gbar-fill ${it.group}" style="height:${pct.toFixed(1)}%"></div>
        </div>
        <span class="gbar-lbl">${(it.freq / 1000).toFixed(2)}</span>
      `;
      chart.appendChild(col);
    });
  }

  function renderFrameGrid() {
    const grid = $("frameGrid");
    if (state.framesTotal === 0 && state.framesMap.size === 0) {
      grid.innerHTML = '<div class="muted-sm">No DATA frames transmitted yet.</div>';
      $("frameStatsLabel").textContent = "0 / 0";
      return;
    }
    const total = Math.max(state.framesTotal, state.framesMap.size);
    grid.innerHTML = "";
    let okCount = 0;
    for (let i = 0; i < total; i++) {
      const info = state.framesMap.get(i);
      const pill = document.createElement("div");
      let cls = "frame-pill";
      if (info) {
        if (info.status === "ok") {
          cls += " ok";
          okCount += 1;
        } else if (info.status === "retransmitted") {
          cls += " resumed";
          okCount += 1;
        } else if (info.status === "dropped" || info.status === "crc_fail") {
          cls += " dropped";
        }
        if (info.fec_corrected > 0) cls += " fec";
        pill.title = `Frame #${i}: ${info.status}${info.crc32_hex ? " | CRC " + info.crc32_hex : ""}${info.fec_corrected ? " | FEC repaired " + info.fec_corrected + "B" : ""}`;
      } else {
        pill.title = `Frame #${i}: pending`;
      }
      pill.className = cls;
      pill.textContent = String(i);
      grid.appendChild(pill);
    }
    $("frameStatsLabel").textContent = `${okCount} / ${total}`;
  }

  function resetTelemetry() {
    state.currentState = "IDLE_VOICE";
    state.visitedStates = new Set(["IDLE_VOICE"]);
    state.turnCount = 0;
    state.wireBytesTotal = 0;
    state.framesTotal = 0;
    state.framesMap.clear();
    $("sessionClock").textContent = "t = 0.00 s";
    $("turnCount").textContent = "0 turns";
    $("transcriptFeed").innerHTML = '<div class="empty-state">Connecting live session…</div>';
    $("transitionLog").innerHTML = '<div class="muted-sm">State transitions will appear here in real time.</div>';
    $("wireLog").innerHTML = '<div class="muted-sm">Packet CRC-32 and FEC events stream here.</div>';
    $("wireBytesTotal").textContent = "0 B";
    $("memoryJson").textContent = '{\n  "status": "awaiting encrypted AHP transfer..."\n}';
    $("memAeadBadge").className = "mini-badge";
    $("memAeadBadge").textContent = "AEAD —";
    $("memMatchBadge").className = "mini-badge";
    $("memMatchBadge").textContent = "MATCH —";
    $("detectLatencyVal").textContent = "— ms";
    $("goertzelProm").textContent = "— dB";
    $("goertzelRatio").textContent = "—";
    $("contextSwitchVal").textContent = "— ms";
    $("initPubVal").textContent = "—";
    $("respPubVal").textContent = "—";
    $("fingerprintVal").textContent = "—";
    $("compressionVal").textContent = "—";
    $("disconnectVal").textContent = "— ms";
    $("speedupVal").textContent = "—×";
    $("goertzelChart").innerHTML = '<div class="muted-sm empty-bars">Awaiting Probe / ACK window…</div>';
    $("dropArmedHint").hidden = true;
    ["badgeDetect", "badgeSwitch", "badgeDisconnect", "badgeAead"].forEach((id) => {
      $(id).className = "spec-badge";
    });
    renderFrameGrid();
    clearCanvases();
    setFsmState("IDLE_VOICE");
  }

  function handleServerEvent(evt) {
    if (typeof evt.t_ms === "number") {
      $("sessionClock").textContent = `t = ${(evt.t_ms / 1000).toFixed(2)} s`;
    }
    if (evt.state && evt.type !== "state_change") {
      setFsmState(evt.state, undefined, evt.t_ms);
    }

    switch (evt.type) {
      case "control_ack":
        if (evt.action === "inject_drop") {
          $("dropArmedHint").hidden = false;
          appendWireLog("⚡ Manual drop armed for next DATA frame.", "dropped");
        }
        break;

      case "error":
        setWsStatus(evt.message || "Session error", "error");
        appendWireLog(`ERROR: ${evt.message}`, "dropped");
        endCallUI();
        break;

      case "call_start":
        state.sampleRate = evt.sample_rate || SAMPLE_RATE_DEFAULT;
        $("cipherBadge").textContent = evt.cipher === "aesgcm" ? "AES-256-GCM" : "ChaCha20-Poly1305";
        $("linkSub").textContent = `Live: ${evt.codec} / ${evt.phy_mode}`;
        appendWireLog(`CALL START: ${evt.codec} • ${evt.phy_mode} • ${evt.cipher} • SNR=${evt.snr_db === null ? "Clean" : evt.snr_db + " dB"}`, "info");
        break;

      case "voice_turn": {
        const speakerLabel =
          evt.speaker === "agent_a"
            ? "Agent A (Voice AI)"
            : evt.speaker === "human"
              ? "Human Receptionist"
              : "Agent B (Voice AI)";
        appendTranscript(evt.speaker, speakerLabel, evt.text, evt.t_ms);
        $("agentACard").classList.toggle("speaking", evt.speaker === "agent_a");
        $("agentBCard").classList.toggle("speaking", evt.speaker !== "agent_a");
        $("linkSub").textContent = `Voice turn (${(evt.duration_ms || 0).toFixed(0)} ms)`;
        processAudioEvent(evt);
        break;
      }

      case "state_change":
        setFsmState(evt.to_state, evt.reason, evt.t_ms);
        break;

      case "handshake_probe":
        renderGoertzelBins(evt.bins);
        if (evt.detected && typeof evt.latency_ms === "number") {
          $("detectLatencyVal").textContent = `${evt.latency_ms.toFixed(1)} ms`;
          $("badgeDetect").classList.add(evt.latency_ms < 50 ? "pass" : "fail");
        }
        if (typeof evt.prominence_db === "number") $("goertzelProm").textContent = `${evt.prominence_db.toFixed(1)} dB`;
        if (typeof evt.energy_ratio === "number") $("goertzelRatio").textContent = evt.energy_ratio.toFixed(2);
        $("linkSub").textContent = `PROBE sent (1875/2625 Hz)`;
        appendTranscript("system", "IN-BAND PROBE", `Dual-tone 1875/2625 Hz • detected=${evt.detected} • latency=${(evt.latency_ms || 0).toFixed(1)} ms`, evt.t_ms);
        processAudioEvent(evt);
        break;

      case "handshake_ack":
        renderGoertzelBins(evt.bins);
        if (evt.detected && typeof evt.latency_ms === "number") {
          $("detectLatencyVal").textContent = `${evt.latency_ms.toFixed(1)} ms`;
          $("badgeDetect").classList.add(evt.latency_ms < 50 ? "pass" : "fail");
        }
        if (typeof evt.prominence_db === "number") $("goertzelProm").textContent = `${evt.prominence_db.toFixed(1)} dB`;
        if (typeof evt.energy_ratio === "number") $("goertzelRatio").textContent = evt.energy_ratio.toFixed(2);
        if (evt.detected && typeof evt.context_switch_ms === "number") {
          $("contextSwitchVal").textContent = `${evt.context_switch_ms.toFixed(3)} ms`;
          $("badgeSwitch").classList.add(evt.context_switch_ms < 100 ? "pass" : "fail");
        }
        $("linkSub").textContent = evt.detected ? "Tone reply detected • negotiating" : "No tone reply detected";
        appendTranscript("system", "IN-BAND ACK", `Dual-tone 2125/2875 Hz • switch=${(evt.context_switch_ms || 0).toFixed(3)} ms`, evt.t_ms);
        processAudioEvent(evt);
        break;

      case "fallback_event":
        renderGoertzelBins(evt.bins);
        $("linkSub").textContent = `No ACK — Fallback to Voice`;
        appendTranscript("system", "HUMAN FALLBACK", `${evt.reason} (timeout ${evt.ack_timeout_ms} ms, cooldown ${evt.cooldown_s} s)`, evt.t_ms);
        appendWireLog(`FALLBACK: ${evt.reason}`, "resumed");
        processAudioEvent(evt);
        break;

      case "key_exchange":
        $("initPubVal").textContent = (evt.initiator_pub_hex || "—").slice(0, 14) + "…";
        $("respPubVal").textContent = (evt.responder_pub_hex || "—").slice(0, 14) + "…";
        $("fingerprintVal").textContent = evt.session_fingerprint || "—";
        state.wireBytesTotal += Number(evt.wire_bytes || 0);
        $("wireBytesTotal").textContent = `${state.wireBytesTotal} B`;
        $("linkSub").textContent = `X25519 Key Exchange (${evt.wire_bytes} B)`;
        appendWireLog(`KEY_EXCHANGE: X25519 ${evt.success ? "OK" : "FAIL"} • fp=${evt.session_fingerprint || "—"} • ${evt.wire_bytes} B`, "info");
        processAudioEvent(evt);
        break;

      case "frame_tx": {
        state.framesTotal = Math.max(state.framesTotal, Number(evt.total_seqs || 0));
        state.wireBytesTotal += Number(evt.wire_bytes || 0);
        $("wireBytesTotal").textContent = `${state.wireBytesTotal} B`;
        if (evt.status === "dropped") {
          $("dropArmedHint").hidden = true;
          $("linkPulse").className = "link-pulse drop";
        }
        state.framesMap.set(evt.seq_num, {
          status: evt.status,
          crc32_hex: evt.crc32_hex,
          fec_corrected: evt.fec_corrected || 0,
        });
        renderFrameGrid();
        $("linkSub").textContent = `DATA #${evt.seq_num}/${evt.total_seqs - 1} (${evt.status})`;
        const fecTxt = evt.fec_corrected > 0 ? ` | FEC=${evt.fec_corrected}B` : "";
        appendWireLog(`FRAME #${evt.seq_num} [${evt.status.toUpperCase()}] ${evt.wire_bytes}B CRC=${evt.crc32_hex || "—"}${fecTxt}`, evt.status);
        processAudioEvent(evt);
        break;
      }

      case "pause":
        processAudioEvent(evt);
        break;
      case "control":
        state.wireBytesTotal += Number(evt.wire_bytes || 0);
        $("wireBytesTotal").textContent = `${state.wireBytesTotal} B`;
        appendWireLog(`${evt.kind} • ${evt.received ? "received" : "missing"}`, "info");
        processAudioEvent(evt);
        break;
      case "resume_request":
        state.wireBytesTotal += Number(evt.wire_bytes || 0);
        $("wireBytesTotal").textContent = `${state.wireBytesTotal} B`;
        $("linkSub").textContent = `RESUME_REQUEST seq=${evt.missing_seq}`;
        appendWireLog(`RESUME_REQUEST #${evt.resume_count} -> missing seq #${evt.missing_seq}`, "resumed");
        processAudioEvent(evt);
        break;

      case "payload_decrypted": {
        const raw = Number(evt.payload_raw_bytes || 0);
        const comp = Number(evt.payload_compressed_bytes || 0);
        if (raw > 0) {
          $("compressionVal").textContent = `${comp}/${raw} B (${Math.round((comp / raw) * 100)}%)`;
        }
        const aeadBadge = $("memAeadBadge");
        aeadBadge.textContent = evt.aead_verified ? "AEAD VERIFIED" : "AEAD FAIL";
        aeadBadge.className = "mini-badge " + (evt.aead_verified ? "ok" : "bad");
        $("badgeAead").classList.add(evt.aead_verified ? "pass" : "fail");

        const matchBadge = $("memMatchBadge");
        matchBadge.textContent = evt.exact_match ? "EXACT MATCH" : "MISMATCH";
        matchBadge.className = "mini-badge " + (evt.exact_match ? "ok" : "bad");

        try {
          $("memoryJson").textContent = JSON.stringify(evt.recovered_payload, null, 2);
        } catch (_) {
          $("memoryJson").textContent = String(evt.recovered_payload);
        }
        appendWireLog(`AEAD DECRYPT: verified=${evt.aead_verified} exact_match=${evt.exact_match}`, evt.exact_match ? "ok" : "dropped");
        break;
      }

      case "teardown":
        if (typeof evt.disconnect_ms === "number") {
          $("disconnectVal").textContent = `${evt.disconnect_ms.toFixed(3)} ms`;
          $("badgeDisconnect").classList.add(evt.disconnect_ms < 50 ? "pass" : "fail");
        }
        $("linkSub").textContent = `Local teardown (${(evt.disconnect_ms || 0).toFixed(3)} ms)`;
        appendWireLog(`TEARDOWN: disconnect=${(evt.disconnect_ms || 0).toFixed(3)} ms`, "info");
        processAudioEvent(evt);
        break;

      case "session_complete": {
        const m = evt.metrics || {};
        appendWireLog(`Receipt: ${m.outcome} • ${m.ack_frames} ACK • ${m.timeout_retries} timeouts`, "info");
        if (typeof evt.speedup_x === "number" && evt.speedup_x > 0) {
          $("speedupVal").textContent = `${evt.speedup_x.toFixed(2)}×`;
          $("speedupVal").title = `Modeled speech time ${(evt.voice_baseline_s || 0).toFixed(1)} s vs AHP: ${((m.total_audio_ms || 0) / 1000).toFixed(2)} s`;
        }
        if (m.fallback_to_voice) {
          $("linkSub").textContent = "Fallback complete — Voice call continued";
          setWsStatus("Fallback to Voice complete", "online");
        } else if (m.success) {
          $("linkSub").textContent = `Verified • ${((m.total_audio_ms || 0) / 1000).toFixed(2)} s audio • ${m.frames_retransmitted || 0} retx`;
          setWsStatus("Delivery confirmed", "online");
        } else {
          $("linkSub").textContent = "Session ended without confirmation";
          setWsStatus("Session incomplete", "error");
        }
        endCallUI();
        break;
      }
    }
  }

  function endCallUI() {
    state.running = false;
    $("startBtn").disabled = false;
    $("stopBtn").disabled = true;
    $("dropNextBtn").disabled = true;
    $("dropArmedHint").hidden = true;
    $("agentACard").classList.remove("speaking");
    $("agentBCard").classList.remove("speaking");
    setPipelineMode(false);
  }

  function startCall() {
    if (state.running) return;
    let payloadObj = null;
    try {
      payloadObj = JSON.parse($("payloadEditor").value);
      $("jsonError").hidden = true;
    } catch (err) {
      $("jsonError").textContent = "Invalid JSON: " + err.message;
      $("jsonError").hidden = false;
      $("payloadDetails").open = true;
      return;
    }

    if (state.audioEnabled && state.speed === "realtime") {
      ensureAudioCtx();
      if (state.audioCtx) state.nextPlayTime = state.audioCtx.currentTime;
    }

    resetTelemetry();
    state.running = true;
    $("startBtn").disabled = true;
    $("stopBtn").disabled = false;
    $("dropNextBtn").disabled = true;
    setWsStatus("Streaming live AHP session…", "busy");

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${location.host}/ws/call`;

    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      sendStartCommand(payloadObj);
      return;
    }

    const ws = new WebSocket(wsUrl);
    state.ws = ws;
    ws.onopen = () => sendStartCommand(payloadObj);
    ws.onmessage = (e) => {
      try {
        handleServerEvent(JSON.parse(e.data));
      } catch (err) {
        appendWireLog("Malformed event: " + err.message, "dropped");
      }
    };
    ws.onerror = () => {
      setWsStatus("WebSocket error", "error");
      endCallUI();
    };
    ws.onclose = () => {
      if (state.running) {
        setWsStatus("Disconnected", "error");
        endCallUI();
      }
      state.ws = null;
    };
  }

  function sendStartCommand(payloadObj) {
    const dropVal = $("dropIdxSelect").value;
    const msg = {
      action: "start",
      codec: $("codecSelect").value,
      phy_mode: $("phySelect").value,
      cipher: $("cipherSelect").value,
      snr_db: $("snrCleanCheck").checked ? null : Number($("snrRange").value),
      peer_is_human: state.peerIsHuman,
      scenario_id: $("presetSelect").value,
      payload: payloadObj,
      drop_frame_idx: dropVal === "none" ? null : Number(dropVal),
      speed: state.speed,
    };
    state.ws.send(JSON.stringify(msg));
  }

  function stopCall() {
    stopAudioPlayback();
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ action: "stop" }));
    }
    setWsStatus("Stopped", "");
    $("linkSub").textContent = "Call stopped by user";
    endCallUI();
  }

  function injectDrop() {
    if (!state.running || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    state.ws.send(JSON.stringify({ action: "inject_drop" }));
    $("dropArmedHint").hidden = false;
  }

  // Benchmarks Tab loader
  async function loadBenchmarks() {
    try {
      const resp = await fetch("/api/benchmarks");
      const data = await resp.json();
      state.benchmarksLoaded = true;
      renderBenchmarks(data);
    } catch (err) {
      $("benchGeneratedAt").textContent = "Failed to load /api/benchmarks: " + err.message;
    }
  }

  function formatBytes(n) {
    if (!n) return "";
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(2) + " MB";
    return Math.round(n / 1024) + " KB";
  }

  function renderBenchmarks(data) {
    const s = data.summary;
    const kpiGrid = $("kpiGrid");
    kpiGrid.innerHTML = "";

    if (s) {
      $("benchGeneratedAt").textContent = `Generated UTC: ${s.generated_at_utc || "—"} • Runtime: ${s.total_runtime_s ?? "—"} s`;
      const cards = [];

      const exp1 = s.exp1_handshake || {};
      const codecs = exp1.codecs || {};
      const amr12 = codecs["amrwb_12.65k"] || codecs["opus_24k"] || {};
      cards.push({
        label: "AMR-WB 12.65 detection",
        val: amr12.latency_ms_at_20db != null ? `${amr12.latency_ms_at_20db.toFixed(1)} ms` : "—",
        note: `Mean at 20 dB • TPR at 10 dB ${((amr12.tpr_at_10db ?? 1) * 100).toFixed(0)}%`,
        good: true,
      });

      const sc = s.spec_compliance || {};
      cards.push({
        label: "Context Switch",
        val: sc.max_context_switch_ms != null ? `${sc.max_context_switch_ms.toFixed(3)} ms` : "—",
        note: "Local CPU time • target < 100 ms",
        good: !!sc.context_switch_lt_100ms,
      });
      cards.push({
        label: "Teardown / Disconnect",
        val: sc.max_disconnect_ms != null ? `${sc.max_disconnect_ms.toFixed(3)} ms` : "—",
        note: "Local CPU time • target < 50 ms",
        good: !!sc.disconnect_lt_50ms,
      });

      const fpr = (exp1.fpr || {}).speech_60s || {};
      const dtmf = (exp1.fpr || {}).dtmf_matrix || {};
      cards.push({
        label: "Synthetic speech triggers",
        val: fpr.fpr != null ? `${(fpr.fpr * 100).toFixed(1)}%` : "—",
        note: `Speech ${fpr.false_positives ?? "—"}/${fpr.trials ?? "—"} • DTMF ${dtmf.false_positives ?? "—"}/${dtmf.trials ?? "—"}`,
        good: (fpr.false_positives || 0) === 0,
      });

      const arq10 = (s.exp3_arq || {}).savings_at_10pct_loss || {};
      if (arq10.byte_savings_pct != null) {
        cards.push({
          label: "Modeled retry savings",
          val: `−${arq10.byte_savings_pct.toFixed(1)}%`,
          note: `Ideal feedback at 10% loss • −${(arq10.retransmit_savings_pct || 0).toFixed(1)}% retx`,
          good: true,
        });
      }

      const lg = ((s.exp4_e2e || {}).speedups || {}).large_flight || {};
      if (lg.speedup_x != null) {
        cards.push({
          label: "Peak ratio vs modeled speech",
          val: `${lg.speedup_x.toFixed(2)}×`,
          note: `Large flight: ${lg.fastest_ahp_s} s vs ${lg.voice_baseline_s} s`,
          good: true,
        });
      }

      cards.forEach((c) => {
        const el = document.createElement("div");
        el.className = "kpi-card";
        el.innerHTML = `<div class="kpi-label">${escapeHtml(c.label)}</div><div class="kpi-value ${c.good ? "good" : ""}">${escapeHtml(c.val)}</div><div class="kpi-note">${escapeHtml(c.note)}</div>`;
        kpiGrid.appendChild(el);
      });
    } else {
      $("benchGeneratedAt").textContent = "results/summary.json not found yet — showing available figures.";
    }

    const figGrid = $("figuresGrid");
    figGrid.innerHTML = "";
    const figs = data.figures || [];
    if (!figs.length) {
      figGrid.innerHTML = '<div class="empty-state">No figures found in results/figures/.</div>';
      return;
    }

    figs.forEach((f) => {
      const card = document.createElement("article");
      card.className = "fig-card";
      const pdfBtn = f.pdf_url
        ? `<a class="btn btn-secondary btn-sm" href="${escapeHtml(f.pdf_url)}" download>PDF${f.pdf_bytes ? " (" + formatBytes(f.pdf_bytes) + ")" : ""}</a>`
        : "";
      const imgHtml = f.png_url
        ? `<button type="button" class="fig-img-btn" data-png="${escapeHtml(f.png_url)}" data-pdf="${escapeHtml(f.pdf_url || "")}" data-title="${escapeHtml(f.title)}"><img src="${escapeHtml(f.png_url)}" alt="${escapeHtml(f.title)}" loading="lazy"></button>`
        : "";
      card.innerHTML = `
        ${imgHtml}
        <div class="fig-body">
          <div class="fig-top">
            <h3 class="fig-title">${escapeHtml(f.title)}</h3>
            <div class="fig-links">${pdfBtn}</div>
          </div>
          <p class="fig-caption">${escapeHtml(f.caption || "")}</p>
        </div>
      `;
      figGrid.appendChild(card);
    });

    figGrid.querySelectorAll(".fig-img-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("lightboxImg").src = btn.dataset.png;
        $("lightboxTitle").textContent = btn.dataset.title;
        const pdfLink = $("lightboxPdfLink");
        if (btn.dataset.pdf) {
          pdfLink.href = btn.dataset.pdf;
          pdfLink.hidden = false;
        } else {
          pdfLink.hidden = true;
        }
        $("lightbox").hidden = false;
      });
    });
  }

  // Bootstrap config & wire UI events
  async function init() {
    clearCanvases();

    // Populate Planned Drop Frame selector (None, 0..15)
    const dropSel = $("dropIdxSelect");
    for (let i = 0; i <= 15; i++) {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `Frame #${i}`;
      dropSel.appendChild(opt);
    }

    // Fetch backend config
    try {
      const resp = await fetch("/api/config");
      const cfg = await resp.json();
      state.config = cfg;
      state.sampleRate = cfg.sample_rate || SAMPLE_RATE_DEFAULT;

      const codecSel = $("codecSelect");
      cfg.codecs.forEach((c) => {
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = c.label;
        codecSel.appendChild(opt);
      });
      codecSel.value = cfg.defaults.codec;

      const phySel = $("phySelect");
      cfg.phy_modes.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.label;
        phySel.appendChild(opt);
      });
      phySel.value = cfg.defaults.phy_mode;

      const cipherSel = $("cipherSelect");
      cfg.ciphers.forEach((c) => {
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = c.label;
        cipherSel.appendChild(opt);
      });
      cipherSel.value = cfg.defaults.cipher;

      const presetSel = $("presetSelect");
      const presetLabels = {
        small_kyc: "Small — KYC Identity Check",
        medium_medical: "Medium — Medical Appointment",
        large_flight: "Large — Flight Rebooking",
      };
      Object.keys(cfg.presets.payloads).forEach((key) => {
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = presetLabels[key] || key;
        presetSel.appendChild(opt);
      });
      presetSel.value = cfg.defaults.scenario_id;
      $("payloadEditor").value = JSON.stringify(cfg.presets.payloads[presetSel.value], null, 2);
      dropSel.value = String(cfg.defaults.drop_frame_idx ?? "none");

      const updateCodecNote = () => {
        const c = cfg.codecs.find((x) => x.id === codecSel.value);
        if (c) {
          const recPhy = cfg.phy_modes.find((p) => p.id === c.recommended_phy);
          $("codecNote").textContent = `${c.note} Recommended: ${recPhy ? recPhy.label : c.recommended_phy}.`;
        }
        updateLinkPill();
      };
      updateCodecNote();
      codecSel.addEventListener("change", updateCodecNote);
      phySel.addEventListener("change", updateLinkPill);
      $("applyRecPhyBtn").addEventListener("click", () => {
        const c = cfg.codecs.find((x) => x.id === codecSel.value);
        if (c) {
          phySel.value = c.recommended_phy;
          updateLinkPill();
        }
      });
      presetSel.addEventListener("change", () => {
        $("payloadEditor").value = JSON.stringify(cfg.presets.payloads[presetSel.value], null, 2);
        $("jsonError").hidden = true;
      });
    } catch (err) {
      setWsStatus("Failed to load config", "error");
    }

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${target}`);
        });
        if (target === "benchmarks" && !state.benchmarksLoaded) {
          loadBenchmarks();
        }
      });
    });

    // Scenario toggle
    document.querySelectorAll("[data-scenario-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.peerIsHuman = btn.dataset.scenarioMode === "human";
        document.querySelectorAll("[data-scenario-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        updateAgentHeader();
      });
    });

    // Speed toggle
    document.querySelectorAll("[data-speed]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.speed = btn.dataset.speed;
        document.querySelectorAll("[data-speed]").forEach((b) => b.classList.toggle("active", b === btn));
        $("speedBadge").textContent = state.speed === "fast" ? "Fast" : "1× Audio";
      });
    });

    // SNR controls
    const updateSnr = () => {
      const clean = $("snrCleanCheck").checked;
      $("snrRange").disabled = clean;
      $("snrValue").textContent = clean ? "Clean" : `${$("snrRange").value} dB`;
      updateLinkPill();
    };
    $("snrCleanCheck").addEventListener("change", updateSnr);
    $("snrRange").addEventListener("input", updateSnr);

    // Audio toggle
    $("audioToggleBtn").addEventListener("click", () => {
      state.audioEnabled = !state.audioEnabled;
      const btn = $("audioToggleBtn");
      btn.classList.toggle("active", state.audioEnabled);
      btn.setAttribute("aria-pressed", String(state.audioEnabled));
      $("audioLabel").textContent = state.audioEnabled ? "Audio On" : "Audio Off";
      if (!state.audioEnabled) stopAudioPlayback();
    });

    // Action buttons
    $("startBtn").addEventListener("click", startCall);
    $("stopBtn").addEventListener("click", stopCall);
    $("dropNextBtn").addEventListener("click", injectDrop);
    $("refreshBenchBtn").addEventListener("click", loadBenchmarks);

    // Lightbox close
    const closeLb = () => ($("lightbox").hidden = true);
    $("lightboxCloseBtn").addEventListener("click", closeLb);
    $("lightboxBackdrop").addEventListener("click", closeLb);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("lightbox").hidden) closeLb();
    });

    updateAgentHeader();
    updateSnr();
    setWsStatus("Ready", "online");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
