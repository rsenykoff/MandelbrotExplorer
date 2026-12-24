#!/usr/bin/env python3
"""Interactive Mandelbrot Set Explorer (NumPy + built-in HTTP server).

Requires only NumPy and Python's standard library (no Matplotlib/Tkinter/Pillow).
Run:
    pip install numpy
    python3 mandelbrot_app.py

LICENSE: MIT https://mit-license.org/
"""

import math
import socket
import struct
import threading
import time
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

INITIAL_BOUNDS = (-2.2, 0.8, -1.2, 1.2)
INITIAL_WIDTH = INITIAL_BOUNDS[1] - INITIAL_BOUNDS[0]

PALETTE_STOPS = {
    "magma": [
        (0.00, (0, 0, 4)),
        (0.20, (44, 17, 95)),
        (0.40, (114, 31, 129)),
        (0.60, (183, 55, 121)),
        (0.80, (241, 96, 93)),
        (0.92, (254, 176, 120)),
        (1.00, (252, 253, 191)),
    ],
    "inferno": [
        (0.00, (0, 0, 4)),
        (0.20, (51, 13, 95)),
        (0.40, (120, 28, 109)),
        (0.60, (187, 55, 84)),
        (0.80, (237, 105, 37)),
        (0.92, (252, 180, 25)),
        (1.00, (252, 255, 164)),
    ],
    "viridis": [
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ],
    "ocean": [
        (0.00, (4, 10, 32)),
        (0.25, (10, 46, 107)),
        (0.50, (18, 118, 176)),
        (0.75, (72, 202, 228)),
        (0.92, (190, 240, 255)),
        (1.00, (255, 255, 255)),
    ],
    "fire": [
        (0.00, (8, 4, 8)),
        (0.25, (90, 8, 12)),
        (0.50, (185, 36, 10)),
        (0.75, (245, 125, 15)),
        (0.92, (255, 215, 70)),
        (1.00, (255, 255, 230)),
    ],
    "grayscale": [
        (0.00, (12, 12, 16)),
        (1.00, (250, 250, 255)),
    ],
}


def _build_lut(stops, size=256):
    positions = np.array([s[0] for s in stops], dtype=np.float64)
    colors = np.array([s[1] for s in stops], dtype=np.float64)
    x = np.linspace(0.0, 1.0, size)
    lut = np.stack([np.interp(x, positions, colors[:, c]) for c in range(3)], axis=-1)
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


PALETTE_LUTS = {name: _build_lut(stops) for name, stops in PALETTE_STOPS.items()}


def fit_bounds_to_aspect(x_min, x_max, y_min, y_max, width, height):
    """Expand the narrower axis so the image matches width/height without distortion."""
    target_aspect = width / max(1, height)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    span_x = max(x_max - x_min, 1e-16)
    span_y = max(y_max - y_min, 1e-16)
    if span_x / span_y > target_aspect:
        span_y = span_x / target_aspect
    else:
        span_x = span_y * target_aspect
    return (
        cx - 0.5 * span_x,
        cx + 0.5 * span_x,
        cy - 0.5 * span_y,
        cy + 0.5 * span_y,
    )


def compute_mandelbrot(
    width,
    height,
    x_min,
    x_max,
    y_min,
    y_max,
    max_iter,
    escape_radius=256.0,
):
    """Compute smoothly colored escape iterations for the Mandelbrot set."""
    x = np.linspace(x_min, x_max, width, dtype=np.float64)
    y = np.linspace(y_max, y_min, height, dtype=np.float64)  # top row = y_max
    X, Y = np.meshgrid(x, y)
    cr = X.ravel()
    ci = Y.ravel()

    # Analytically skip points inside the main cardioid and period-2 bulb
    xs = cr - 0.25
    q = xs * xs + ci * ci
    active = ~((q * (q + xs) <= 0.25 * ci * ci) | ((cr + 1.0) ** 2 + ci * ci <= 0.0625))

    idx = np.flatnonzero(active)
    zr = np.zeros(idx.size, dtype=np.float64)
    zi = np.zeros(idx.size, dtype=np.float64)
    zr2 = np.zeros(idx.size, dtype=np.float64)
    zi2 = np.zeros(idx.size, dtype=np.float64)
    cr = cr[idx]
    ci = ci[idx]

    smooth = np.full(width * height, np.nan, dtype=np.float64)
    escape_r2 = escape_radius * escape_radius

    for i in range(max_iter):
        if idx.size == 0:
            break
        zi = 2.0 * zr * zi + ci
        zr = zr2 - zi2 + cr
        zr2 = zr * zr
        zi2 = zi * zi
        mag2 = zr2 + zi2
        escaped = mag2 > escape_r2

        if np.any(escaped):
            # log(|z|) = 0.5 * log(|z|^2), avoiding sqrt on active pixels
            smooth[idx[escaped]] = np.maximum(
                0.0, i + 1 - np.log2(0.5 * np.log(mag2[escaped]))
            )
            keep = ~escaped
            idx = idx[keep]
            zr = zr[keep]
            zi = zi[keep]
            zr2 = zr2[keep]
            zi2 = zi2[keep]
            cr = cr[keep]
            ci = ci[keep]

    return smooth.reshape(height, width)


def colorize(data, palette="magma", gamma=0.42):
    """Map smooth iteration counts to RGB uint8; interior NaNs stay black."""
    lut = PALETTE_LUTS.get(palette, PALETTE_LUTS["magma"])
    rgb = np.zeros((*data.shape, 3), dtype=np.uint8)
    finite = np.isfinite(data)
    if np.any(finite):
        vals = data[finite]
        vmin = float(vals.min())
        vmax = float(vals.max())
        if vmax > vmin:
            norm = np.clip((vals - vmin) / (vmax - vmin), 0.0, 1.0) ** gamma
        else:
            norm = np.zeros_like(vals)
        indices = np.clip((norm * (len(lut) - 1)).astype(np.int32), 0, len(lut) - 1)
        rgb[finite] = lut[indices]
    return rgb


def encode_png(rgb):
    """Encode an (H, W, 3) uint8 RGB array to PNG bytes using only stdlib zlib/struct."""
    h, w, _ = rgb.shape
    raw = np.concatenate(
        [np.zeros((h, 1), dtype=np.uint8), np.ascontiguousarray(rgb).reshape(h, w * 3)],
        axis=1,
    ).tobytes()

    def chunk(tag, payload):
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=1)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Mandelbrot Explorer</title>
<style>
  :root {
    --bg: #0c0e13;
    --panel: #161922;
    --border: #2a2f3d;
    --text: #e8ebf4;
    --muted: #98a0b5;
    --accent: #f17c57;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    overflow: hidden;
  }
  body { display: flex; flex-direction: column; }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    z-index: 10;
  }
  .brand {
    font-weight: 700;
    font-size: 14px;
    letter-spacing: 0.02em;
    margin-right: 6px;
    color: var(--accent);
    white-space: nowrap;
  }
  .group {
    display: flex;
    align-items: center;
    gap: 4px;
    padding-right: 8px;
    border-right: 1px solid var(--border);
  }
  .group:last-child {
    border-right: none;
    padding-right: 0;
    margin-left: auto;
  }
  button, select {
    background: #1f2432;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover, select:hover { background: #282f42; border-color: #3f4760; }
  button.active {
    background: var(--accent);
    color: #101218;
    border-color: var(--accent);
    font-weight: 600;
  }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  label.ctrl {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: var(--muted);
  }
  #viewport {
    position: relative;
    flex: 1;
    min-height: 0;
    overflow: hidden;
    background: #000;
    touch-action: none;
    user-select: none;
    cursor: grab;
  }
  #viewport.panning { cursor: grabbing; }
  #viewport.box-mode { cursor: crosshair; }
  #fractal {
    position: absolute;
    left: 0;
    top: 0;
    width: 100%;
    height: 100%;
    display: block;
    transform-origin: 0 0;
    will-change: transform;
    pointer-events: none;
  }
  #sel-box {
    position: absolute;
    display: none;
    border: 1.5px dashed var(--accent);
    background: rgba(241, 124, 87, 0.16);
    pointer-events: none;
    z-index: 5;
  }
  #spinner {
    position: absolute;
    top: 12px;
    right: 12px;
    padding: 5px 10px;
    border-radius: 999px;
    background: rgba(22, 25, 34, 0.85);
    border: 1px solid var(--border);
    font-size: 12px;
    color: var(--text);
    display: none;
    align-items: center;
    gap: 6px;
    backdrop-filter: blur(6px);
    z-index: 6;
  }
  #spinner.visible { display: flex; }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    animation: pulse 0.9s infinite ease-in-out;
  }
  @keyframes pulse {
    0%, 100% { opacity: 0.35; transform: scale(0.85); }
    50% { opacity: 1; transform: scale(1.1); }
  }
  #error-banner {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: #5b1d24;
    border: 1px solid #c94a5a;
    color: #ffe8eb;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12px;
    display: none;
    z-index: 8;
  }
  footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 6px 12px;
    background: var(--panel);
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .status-items { display: flex; flex-wrap: wrap; gap: 14px; }
  .warn { color: #ffb85c; font-weight: 600; }
  .hint { color: #7c8499; font-size: 11px; }
</style>
</head>
<body>
  <header>
    <span class="brand">Mandelbrot Explorer</span>
    <div class="group">
      <button id="mode-pan" class="active" title="Drag to pan (Shift+drag still box-zooms)">Pan</button>
      <button id="mode-box" title="Drag a rectangle to zoom in">Box Zoom</button>
    </div>
    <div class="group">
      <button id="btn-in" title="Zoom in (+)">+</button>
      <button id="btn-out" title="Zoom out (-)">-</button>
      <button id="btn-back" title="Previous view (B / Backspace)" disabled>Back</button>
      <button id="btn-reset" title="Reset view (R)">Reset</button>
    </div>
    <div class="group">
      <label class="ctrl">Preset
        <select id="preset">
          <option value="full">Full Set</option>
          <option value="seahorse">Seahorse Valley</option>
          <option value="elephant">Elephant Valley</option>
          <option value="minibrot">Mini Mandelbrot</option>
          <option value="seahorse_spiral">Seahorse Spiral</option>
          <option value="double_spiral">Double Spiral</option>
        </select>
      </label>
      <label class="ctrl">Palette
        <select id="palette">
          <option value="magma">Magma</option>
          <option value="inferno">Inferno</option>
          <option value="viridis">Viridis</option>
          <option value="ocean">Ocean</option>
          <option value="fire">Fire</option>
          <option value="grayscale">Grayscale</option>
        </select>
      </label>
      <label class="ctrl">Quality
        <select id="quality">
          <option value="640">Fast (640px)</option>
          <option value="1000" selected>Balanced (1000px)</option>
          <option value="1400">High (1400px)</option>
          <option value="2000">Ultra (2000px)</option>
        </select>
      </label>
      <label class="ctrl">Extra Iters
        <select id="iter-boost">
          <option value="0" selected>Auto</option>
          <option value="200">+200</option>
          <option value="500">+500</option>
          <option value="1000">+1000</option>
          <option value="2000">+2000</option>
        </select>
      </label>
    </div>
    <div class="group">
      <button id="btn-save" title="Download current PNG (S)">Save PNG</button>
    </div>
  </header>

  <main id="viewport">
    <img id="fractal" alt="Mandelbrot Set" draggable="false" />
    <div id="sel-box"></div>
    <div id="spinner"><span class="dot"></span>Calculating...</div>
    <div id="error-banner"></div>
  </main>

  <footer>
    <div class="status-items">
      <span id="stat-cursor">c = -</span>
      <span id="stat-zoom">zoom: 1x</span>
      <span id="stat-iter">iters: -</span>
      <span id="stat-res">-</span>
      <span id="stat-time">-</span>
      <span id="stat-warn" class="warn" style="display:none">float64 precision limit</span>
    </div>
    <div class="hint">Scroll: zoom &nbsp;|&nbsp; Drag: pan &nbsp;|&nbsp; Shift+drag: box zoom &nbsp;|&nbsp; Double-click: zoom 2.5x</div>
  </footer>

<script>
(() => {
  const PRESETS = {
    full: [-2.2, 0.8, -1.2, 1.2],
    seahorse: [-0.765, -0.735, 0.088, 0.112],
    elephant: [0.25, 0.35, -0.04, 0.04],
    minibrot: [-1.80, -1.72, -0.032, 0.032],
    seahorse_spiral: [-0.7451, -0.7421, 0.1306, 0.1330],
    double_spiral: [-0.088, -0.085, 0.654, 0.6564],
  };

  const vp = document.getElementById("viewport");
  const img = document.getElementById("fractal");
  const selBox = document.getElementById("sel-box");
  const spinner = document.getElementById("spinner");
  const errBanner = document.getElementById("error-banner");

  const btnPan = document.getElementById("mode-pan");
  const btnBox = document.getElementById("mode-box");
  const btnIn = document.getElementById("btn-in");
  const btnOut = document.getElementById("btn-out");
  const btnBack = document.getElementById("btn-back");
  const btnReset = document.getElementById("btn-reset");
  const btnSave = document.getElementById("btn-save");
  const presetSel = document.getElementById("preset");
  const paletteSel = document.getElementById("palette");
  const qualitySel = document.getElementById("quality");
  const iterBoostSel = document.getElementById("iter-boost");

  const statCursor = document.getElementById("stat-cursor");
  const statZoom = document.getElementById("stat-zoom");
  const statIter = document.getElementById("stat-iter");
  const statRes = document.getElementById("stat-res");
  const statTime = document.getElementById("stat-time");
  const statWarn = document.getElementById("stat-warn");

  let bounds = [...PRESETS.full];
  let previewBounds = [...bounds];
  let history = [];
  let mode = "pan";
  let currentBlobUrl = null;
  let currentZoom = 1;
  let activeController = null;
  let reqSeq = 0;
  let wheelTimer = null;
  let resizeTimer = null;

  let previewScale = 1;
  let previewTx = 0;
  let previewTy = 0;
  let drag = null;

  function showError(msg) {
    if (!msg) {
      errBanner.style.display = "none";
      return;
    }
    errBanner.textContent = msg;
    errBanner.style.display = "block";
  }

  function applyTransform() {
    img.style.transform = `translate(${previewTx}px, ${previewTy}px) scale(${previewScale})`;
  }

  function resetTransform() {
    previewScale = 1;
    previewTx = 0;
    previewTy = 0;
    applyTransform();
  }

  function pushHistory() {
    history.push([...bounds]);
    if (history.length > 50) history.shift();
    btnBack.disabled = history.length === 0;
  }

  function targetSize() {
    const rect = vp.getBoundingClientRect();
    let w = Math.max(200, Math.round(rect.width));
    let h = Math.max(200, Math.round(rect.height));
    const maxPx = parseInt(qualitySel.value, 10) || 1000;
    const longest = Math.max(w, h);
    if (longest > maxPx) {
      const s = maxPx / longest;
      w = Math.max(100, Math.round(w * s));
      h = Math.max(100, Math.round(h * s));
    }
    return { w, h };
  }

  function pixelToComplex(px, py, b = bounds) {
    const rect = vp.getBoundingClientRect();
    const re = b[0] + (px / Math.max(1, rect.width)) * (b[1] - b[0]);
    const im = b[3] - (py / Math.max(1, rect.height)) * (b[3] - b[2]);
    return [re, im];
  }

  function formatCoord(v, span) {
    const decimals = Math.min(16, Math.max(4, Math.ceil(-Math.log10(Math.max(span, 1e-16) / 1000)) + 1));
    return v.toFixed(decimals);
  }

  function formatZoom(z) {
    if (z >= 1e6) return `${z.toExponential(2)}x`;
    if (z >= 1000) return `${Math.round(z).toLocaleString()}x`;
    if (z >= 10) return `${z.toFixed(1)}x`;
    return `${z.toFixed(2)}x`;
  }

  async function renderView(nextBounds, { recordHistory = false } = {}) {
    if (wheelTimer) {
      clearTimeout(wheelTimer);
      wheelTimer = null;
    }
    if (recordHistory) pushHistory();
    const mySeq = ++reqSeq;
    if (activeController) activeController.abort();
    activeController = new AbortController();

    const { w, h } = targetSize();
    const params = new URLSearchParams({
      x_min: String(nextBounds[0]),
      x_max: String(nextBounds[1]),
      y_min: String(nextBounds[2]),
      y_max: String(nextBounds[3]),
      width: String(w),
      height: String(h),
      palette: paletteSel.value,
      iter_boost: iterBoostSel.value,
    });

    spinner.classList.add("visible");
    showError("");

    try {
      const resp = await fetch(`/render?${params.toString()}`, {
        signal: activeController.signal,
        cache: "no-store",
      });
      if (!resp.ok) {
        const text = await resp.text();
        throw new Error(text || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      if (mySeq !== reqSeq) return;

      const xMin = parseFloat(resp.headers.get("X-Xmin"));
      const xMax = parseFloat(resp.headers.get("X-Xmax"));
      const yMin = parseFloat(resp.headers.get("X-Ymin"));
      const yMax = parseFloat(resp.headers.get("X-Ymax"));
      const maxIter = resp.headers.get("X-Max-Iter");
      const zoom = parseFloat(resp.headers.get("X-Zoom")) || 1;
      const ms = resp.headers.get("X-Render-Ms");

      const nextUrl = URL.createObjectURL(blob);
      const loader = new Image();
      loader.onload = () => {
        if (mySeq !== reqSeq) {
          URL.revokeObjectURL(nextUrl);
          return;
        }
        const oldUrl = currentBlobUrl;
        currentBlobUrl = nextUrl;
        img.src = nextUrl;
        if (oldUrl) URL.revokeObjectURL(oldUrl);

        bounds = [xMin, xMax, yMin, yMax];
        previewBounds = [...bounds];
        currentZoom = zoom;
        resetTransform();

        statZoom.textContent = `zoom: ${formatZoom(zoom)}`;
        statIter.textContent = `iters: ${maxIter}`;
        statRes.textContent = `${w}x${h}`;
        statTime.textContent = `${ms} ms`;
        statWarn.style.display = zoom > 1e12 ? "inline" : "none";
        spinner.classList.remove("visible");
      };
      loader.onerror = () => {
        URL.revokeObjectURL(nextUrl);
        if (mySeq === reqSeq) {
          spinner.classList.remove("visible");
          showError("Failed to decode rendered image.");
        }
      };
      loader.src = nextUrl;
    } catch (err) {
      if (err.name === "AbortError") return;
      if (mySeq === reqSeq) {
        spinner.classList.remove("visible");
        showError(`Render error: ${err.message}`);
      }
    }
  }

  function zoomAround(cx, cy, factor, { recordHistory = true } = {}) {
    const [x0, x1, y0, y1] = previewBounds;
    const next = [
      cx - (cx - x0) * factor,
      cx + (x1 - cx) * factor,
      cy - (cy - y0) * factor,
      cy + (y1 - cy) * factor,
    ];
    renderView(next, { recordHistory });
  }

  function setMode(next) {
    mode = next;
    btnPan.classList.toggle("active", mode === "pan");
    btnBox.classList.toggle("active", mode === "box");
    vp.classList.toggle("box-mode", mode === "box");
  }

  btnPan.addEventListener("click", () => setMode("pan"));
  btnBox.addEventListener("click", () => setMode("box"));

  btnIn.addEventListener("click", () => {
    const cx = 0.5 * (bounds[0] + bounds[1]);
    const cy = 0.5 * (bounds[2] + bounds[3]);
    zoomAround(cx, cy, 0.5);
  });

  btnOut.addEventListener("click", () => {
    const cx = 0.5 * (bounds[0] + bounds[1]);
    const cy = 0.5 * (bounds[2] + bounds[3]);
    zoomAround(cx, cy, 2.0);
  });

  btnBack.addEventListener("click", () => {
    if (history.length === 0) return;
    const prev = history.pop();
    btnBack.disabled = history.length === 0;
    renderView(prev, { recordHistory: false });
  });

  btnReset.addEventListener("click", () => {
    presetSel.value = "full";
    renderView([...PRESETS.full], { recordHistory: true });
  });

  presetSel.addEventListener("change", () => {
    const p = PRESETS[presetSel.value];
    if (p) renderView([...p], { recordHistory: true });
  });

  paletteSel.addEventListener("change", () => renderView(bounds));
  qualitySel.addEventListener("change", () => renderView(bounds));
  iterBoostSel.addEventListener("change", () => renderView(bounds));

  btnSave.addEventListener("click", () => {
    if (!currentBlobUrl) return;
    const a = document.createElement("a");
    const safeZoom = currentZoom >= 1e6 ? currentZoom.toExponential(1) : Math.round(currentZoom);
    a.href = currentBlobUrl;
    a.download = `mandelbrot_${safeZoom}x_${paletteSel.value}.png`;
    a.click();
  });

  vp.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = vp.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 0.72 : 1 / 0.72;

    if (!wheelTimer) {
      previewBounds = [...bounds];
      previewScale = 1;
      previewTx = 0;
      previewTy = 0;
    }

    const [cx, cy] = pixelToComplex(px, py, previewBounds);
    previewBounds = [
      cx - (cx - previewBounds[0]) * factor,
      cx + (previewBounds[1] - cx) * factor,
      cy - (cy - previewBounds[2]) * factor,
      cy + (previewBounds[3] - cy) * factor,
    ];

    const invFactor = 1 / factor;
    previewTx = px - (px - previewTx) * invFactor;
    previewTy = py - (py - previewTy) * invFactor;
    previewScale *= invFactor;
    applyTransform();

    clearTimeout(wheelTimer);
    wheelTimer = setTimeout(() => {
      wheelTimer = null;
      renderView([...previewBounds], { recordHistory: true });
    }, 120);
  }, { passive: false });

  vp.addEventListener("dblclick", (e) => {
    const rect = vp.getBoundingClientRect();
    const [cx, cy] = pixelToComplex(e.clientX - rect.left, e.clientY - rect.top, previewBounds);
    zoomAround(cx, cy, 0.4);
  });

  vp.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const canceledWheel = wheelTimer !== null;
    if (wheelTimer) {
      clearTimeout(wheelTimer);
      wheelTimer = null;
    }
    const rect = vp.getBoundingClientRect();
    const startX = e.clientX - rect.left;
    const startY = e.clientY - rect.top;
    const useBox = mode === "box" || e.shiftKey;
    drag = {
      id: e.pointerId,
      startX,
      startY,
      curX: startX,
      curY: startY,
      startTx: previewTx,
      startTy: previewTy,
      startScale: previewScale,
      startBounds: [...previewBounds],
      useBox,
      canceledWheel,
    };
    vp.setPointerCapture(e.pointerId);
    if (useBox) {
      selBox.style.left = `${startX}px`;
      selBox.style.top = `${startY}px`;
      selBox.style.width = "0px";
      selBox.style.height = "0px";
      selBox.style.display = "block";
    } else {
      vp.classList.add("panning");
    }
  });

  vp.addEventListener("pointermove", (e) => {
    const rect = vp.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const [re, im] = pixelToComplex(px, py, previewBounds);
    const spanX = previewBounds[1] - previewBounds[0];
    const spanY = previewBounds[3] - previewBounds[2];
    const sign = im >= 0 ? "+" : "-";
    statCursor.textContent = `c = ${formatCoord(re, spanX)} ${sign} ${formatCoord(Math.abs(im), spanY)}i`;

    if (!drag || e.pointerId !== drag.id) return;
    drag.curX = px;
    drag.curY = py;
    if (drag.useBox) {
      const left = Math.min(drag.startX, px);
      const top = Math.min(drag.startY, py);
      selBox.style.left = `${left}px`;
      selBox.style.top = `${top}px`;
      selBox.style.width = `${Math.abs(px - drag.startX)}px`;
      selBox.style.height = `${Math.abs(py - drag.startY)}px`;
    } else {
      previewTx = drag.startTx + (px - drag.startX);
      previewTy = drag.startTy + (py - drag.startY);
      previewScale = drag.startScale;
      applyTransform();
    }
  });

  function finishDrag(e) {
    if (!drag || e.pointerId !== drag.id) return;
    const d = drag;
    drag = null;
    vp.classList.remove("panning");
    selBox.style.display = "none";

    const dx = d.curX - d.startX;
    const dy = d.curY - d.startY;
    if (Math.hypot(dx, dy) < 6) {
      if (d.canceledWheel) {
        renderView([...d.startBounds], { recordHistory: true });
      }
      return;
    }

    const rect = vp.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    if (d.useBox) {
      const [x0, yTop] = pixelToComplex(Math.min(d.startX, d.curX), Math.min(d.startY, d.curY), d.startBounds);
      const [x1, yBot] = pixelToComplex(Math.max(d.startX, d.curX), Math.max(d.startY, d.curY), d.startBounds);
      renderView([x0, x1, yBot, yTop], { recordHistory: true });
    } else {
      const shiftRe = -(dx / w) * (d.startBounds[1] - d.startBounds[0]);
      const shiftIm = (dy / h) * (d.startBounds[3] - d.startBounds[2]);
      renderView(
        [
          d.startBounds[0] + shiftRe,
          d.startBounds[1] + shiftRe,
          d.startBounds[2] + shiftIm,
          d.startBounds[3] + shiftIm,
        ],
        { recordHistory: true }
      );
    }
  }

  vp.addEventListener("pointerup", finishDrag);
  vp.addEventListener("pointercancel", finishDrag);
  vp.addEventListener("pointerleave", () => {
    if (!drag) statCursor.textContent = "c = -";
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    const cx = 0.5 * (bounds[0] + bounds[1]);
    const cy = 0.5 * (bounds[2] + bounds[3]);
    const dx = 0.18 * (bounds[1] - bounds[0]);
    const dy = 0.18 * (bounds[3] - bounds[2]);

    if (e.key === "+" || e.key === "=") { zoomAround(cx, cy, 0.5); }
    else if (e.key === "-") { zoomAround(cx, cy, 2.0); }
    else if (e.key === "ArrowLeft") { renderView([bounds[0] - dx, bounds[1] - dx, bounds[2], bounds[3]], { recordHistory: true }); }
    else if (e.key === "ArrowRight") { renderView([bounds[0] + dx, bounds[1] + dx, bounds[2], bounds[3]], { recordHistory: true }); }
    else if (e.key === "ArrowUp") { renderView([bounds[0], bounds[1], bounds[2] + dy, bounds[3] + dy], { recordHistory: true }); }
    else if (e.key === "ArrowDown") { renderView([bounds[0], bounds[1], bounds[2] - dy, bounds[3] - dy], { recordHistory: true }); }
    else if (e.key === "r" || e.key === "R") { btnReset.click(); }
    else if (e.key === "b" || e.key === "B" || e.key === "Backspace") { e.preventDefault(); btnBack.click(); }
    else if (e.key === "s" || e.key === "S") { btnSave.click(); }
  });

  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => renderView(bounds), 180);
  });

  renderView(bounds);
})();
</script>
</body>
</html>
"""


def _clamp_int(raw, default, lo, hi):
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, val))


def _parse_float(raw, name):
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid float for {name}")
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value for {name}")
    return val


def _get_lan_ip():
    """Return this machine's primary LAN IPv4 address, or None if unavailable."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except (OSError, ValueError, IndexError):
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return None


class MandelbrotHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _safe_write(self, status, content_type, body, extra_headers=None):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._safe_write(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
            return

        if parsed.path == "/render":
            qs = parse_qs(parsed.query)
            try:
                x_min = _parse_float(qs.get("x_min", [INITIAL_BOUNDS[0]])[0], "x_min")
                x_max = _parse_float(qs.get("x_max", [INITIAL_BOUNDS[1]])[0], "x_max")
                y_min = _parse_float(qs.get("y_min", [INITIAL_BOUNDS[2]])[0], "y_min")
                y_max = _parse_float(qs.get("y_max", [INITIAL_BOUNDS[3]])[0], "y_max")
                if x_max <= x_min or y_max <= y_min:
                    raise ValueError("Bounds must satisfy x_max > x_min and y_max > y_min.")
            except ValueError as exc:
                self._safe_write(400, "text/plain; charset=utf-8", str(exc).encode("utf-8"))
                return

            width = _clamp_int(qs.get("width", [900])[0], 900, 100, 2400)
            height = _clamp_int(qs.get("height", [720])[0], 720, 100, 2400)
            iter_boost = _clamp_int(qs.get("iter_boost", [0])[0], 0, 0, 5000)
            palette = qs.get("palette", ["magma"])[0]
            if palette not in PALETTE_LUTS:
                palette = "magma"

            x_min, x_max, y_min, y_max = fit_bounds_to_aspect(
                x_min, x_max, y_min, y_max, width, height
            )
            zoom = max(1.0, INITIAL_WIDTH / max(x_max - x_min, 1e-16))
            max_iter = min(6000, int(200 + 150 * math.log10(zoom)) + iter_boost)

            t0 = time.perf_counter()
            data = compute_mandelbrot(width, height, x_min, x_max, y_min, y_max, max_iter)
            rgb = colorize(data, palette=palette)
            png_bytes = encode_png(rgb)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            headers = {
                "X-Xmin": repr(x_min),
                "X-Xmax": repr(x_max),
                "X-Ymin": repr(y_min),
                "X-Ymax": repr(y_max),
                "X-Max-Iter": str(max_iter),
                "X-Zoom": f"{zoom:.6g}",
                "X-Render-Ms": f"{elapsed_ms:.0f}",
            }
            self._safe_write(200, "image/png", png_bytes, headers)
            return

        self._safe_write(404, "text/plain; charset=utf-8", b"Not found")


def _open_browser_safely(url):
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main():
    host = "0.0.0.0"  # Bind all interfaces so other devices on the network can connect
    try:
        server = ThreadingHTTPServer((host, 8765), MandelbrotHandler)
    except OSError:
        server = ThreadingHTTPServer((host, 0), MandelbrotHandler)
    server.daemon_threads = True

    port = server.server_address[1]
    local_url = f"http://127.0.0.1:{port}"
    print(f"Mandelbrot Explorer running locally at: {local_url}", flush=True)
    lan_ip = _get_lan_ip()
    if lan_ip:
        print(f"On your local network, open:            http://{lan_ip}:{port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    timer = threading.Timer(0.4, _open_browser_safely, args=(local_url,))
    timer.daemon = True
    timer.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        timer.cancel()
        server.server_close()


if __name__ == "__main__":
    main()
