# Mandelbrot Explorer
<img width="1559" height="903" alt="image" src="https://github.com/user-attachments/assets/add4c36f-6f36-4f8e-a390-4cf7acf45115" />
<img width="2556" height="1263" alt="image" src="https://github.com/user-attachments/assets/d75039bd-8a90-4f0f-8068-21f4817f14c6" />


An interactive, browser-based Mandelbrot set explorer powered by Python, NumPy, and a built-in HTTP server. Zooming, panning, or resizing the window automatically recalculates the visible region of the complex plane at full resolution with adaptive iteration depth.

It uses **only NumPy and the Python standard library**—no Matplotlib, Pillow, Tkinter, or front-end build tools required.

## Features

- **Zero-dependency web UI** served straight from a single Python script (`mandelbrot_app.py`)
- **Smooth live navigation** with instant pan/zoom CSS previews followed by sharp server-side recalculation
- **Vectorized NumPy engine** with analytical cardioid/period-2 bulb skipping and active-pixel masking
- **Smooth continuous coloring** with 6 built-in palettes and per-frame dynamic contrast normalization
- **Pure-Python PNG encoder** using `zlib` and `struct`
- **Built-in presets**, navigation history (up to 50 views), extra-iteration controls, live cursor coordinates, and one-click PNG download
- **LAN-ready** (`0.0.0.0:8765` by default, with automatic fallback to a free port if `8765` is busy)

## Requirements

- Python 3
- [NumPy](https://numpy.org/)

## Quick Start

1. Clone the repository and enter the directory:

   ```bash
   git clone https://github.com/rsenykoff/MandelbrotExplorer
   cd MandelbrotExplorer
   ```

2. Install NumPy:

   ```bash
   pip install numpy
   ```

   *(On Debian/Ubuntu/Pop!_OS systems with externally managed Python environments, use a virtual environment or `pip install --user numpy` / `sudo apt install python3-numpy`.)*

3. Run the app:

   ```bash
   python3 mandelbrot_app.py
   ```

4. Your browser should open automatically to `http://127.0.0.1:8765`. The terminal also prints a LAN URL (`http://<your-ip>:8765`) when a local network address is detected. Press `Ctrl+C` in the terminal to stop the server.

## How to Use

### Mouse & Pointer Controls

| Action | Behavior |
| --- | --- |
| **Scroll wheel** | Zoom in/out centered on the cursor (shows an instant preview, then recalculates after 120 ms) |
| **Drag** *(Pan mode)* | Pan the fractal smoothly; recalculates on release |
| **Drag** *(Box Zoom mode)* or **`Shift` + Drag** | Draw a dashed rectangle and zoom directly into that region |
| **Double-click** | Zoom in 2.5× centered on the cursor |
| **Hover** | Inspect the exact complex coordinate `c = a ± bi` in the status bar |
| **Resize window** | Automatically recalculates to match the new viewport dimensions/aspect ratio |

### Keyboard Shortcuts

Shortcuts are active whenever a dropdown menu isn't focused:

| Key | Action |
| --- | --- |
| `+` or `=` | Zoom in 2× at the center |
| `-` | Zoom out 2× at the center |
| Arrow keys | Pan 18% of the current viewport span |
| `B` or `Backspace` | Return to the previous view in history |
| `R` | Reset to the full Mandelbrot set |
| `S` | Download the current view as a PNG file |

### Toolbar Controls

- **Pan / Box Zoom**: Switch default left-drag behavior (`Shift` + drag always triggers Box Zoom).
- **`+` / `-` / Back / Reset**: Step zoom, move back through the last 50 views, or return to the default view (`Re ∈ [-2.2, 0.8]`, `Im ∈ [-1.2, 1.2]`).
- **Preset**: Jump straight to notable regions:
  - *Full Set* — `[-2.2, 0.8] × [-1.2, 1.2]`
  - *Seahorse Valley* — `[-0.765, -0.735] × [0.088, 0.112]`
  - *Elephant Valley* — `[0.25, 0.35] × [-0.04, 0.04]`
  - *Mini Mandelbrot* — `[-1.80, -1.72] × [-0.032, 0.032]`
  - *Seahorse Spiral* — `[-0.7451, -0.7421] × [0.1306, 0.1330]`
  - *Double Spiral* — `[-0.088, -0.085] × [0.654, 0.6564]`
- **Palette**: Choose between `Magma`, `Inferno`, `Viridis`, `Ocean`, `Fire`, and `Grayscale`.
- **Quality**: Caps the longest rendered edge at `640px`, `1000px` (default), `1400px`, or `2000px` to balance responsiveness and sharpness.
- **Extra Iters**: Adds `+200`, `+500`, `+1000`, or `+2000` iterations on top of the automatic zoom-scaled iteration limit (useful near dense boundaries).
- **Save PNG**: Saves the currently displayed PNG as `mandelbrot_<zoom>x_<palette>.png`.

### Status Bar

Displays the cursor's complex value (`c`), current zoom factor, iteration cap (`iters`), rendered pixel dimensions (`W×H`), and backend render time in milliseconds. Once zoom exceeds `1e12×`, it also displays a **`float64 precision limit`** warning.

## Accessing from Another Device on Your LAN

The server binds to `0.0.0.0` so other devices on the same Wi-Fi/LAN can open the URL printed on startup (`http://<laptop-ip>:8765`).

If your Linux firewall (`ufw`) is enabled on Ubuntu/Pop!_OS, allow port `8765/tcp`—ideally restricted to your local subnet (replace `192.168.1.0/24` with yours from `ip -brief address`):

```bash
sudo ufw status verbose
sudo ufw allow from 192.168.1.0/24 to any port 8765 proto tcp
```

To remove the rule later, inspect `sudo ufw status numbered` and run `sudo ufw delete <number>`.

> **Security note:** Python's built-in `http.server` has no HTTPS or authentication, and every `/render` request runs CPU-intensive NumPy math. Keep it on a trusted LAN or behind a private VPN (such as Tailscale or WireGuard) rather than forwarding port `8765` directly to the public internet.

## How It Works

### 1. Mandelbrot Computation & Optimizations

For each complex point $c = x + iy$ on a grid matching the viewport aspect ratio, the script iterates:

$$z_{n+1} = z_n^2 + c, \quad z_0 = 0$$

and marks a point as escaped once $\vert{}z\vert{}^2 > R^2$ with escape radius $R = 256$. To keep recalculations fast in pure NumPy:

- **Analytical interior culling:** Points inside the main cardioid, where $q(q + (x - 0.25)) \le 0.25y^2$ with $q = (x - 0.25)^2 + y^2$, and the period-2 bulb, where $(x + 1)^2 + y^2 \le 0.0625$, are known to belong to the set and are skipped immediately.
- **Active-pixel masking:** On each iteration, only unescaped pixels stay in the working arrays (`zr`, `zi`, `zr2`, `zi2`, `cr`, `ci`), avoiding wasted computation on settled regions and preventing overflow.
- **Squared-magnitude escape check:** Storing `zr2 = zr * zr` and `zi2 = zi * zi` avoids computing square roots and reuses those squares for the next real-part update.

### 2. Smooth Coloring & Contrast Scaling

Instead of integer escape counts (which create visible contour bands), escaped points store a continuous normalized iteration value:

$$\nu = \max\!\left(0,\; i + 1 - \log_2\!\left(0.5 \cdot \ln \vert{}z\vert{}^2\right)\right)$$

Points that never escape remain `NaN` and render as pure black. Escaped values are min-max normalized per frame, gamma-adjusted ($\gamma = 0.42$) so delicate filaments remain visible, and mapped onto a 256-entry RGB lookup table linearly interpolated from `PALETTE_STOPS`.

### 3. Adaptive Resolution & Iteration Depth

- **Aspect-ratio fitting (`fit_bounds_to_aspect`):** Expands the narrower complex-plane axis to match the requested `width / height` ratio so box zooms and window resizes never distort the fractal.
- **Iteration scaling:** Scales automatically with zoom depth:

  ```text
  max_iter = min(6000, int(200 + 150 * log10(zoom)) + iter_boost)
  ```

### 4. Zero-Dependency PNG Encoding

`encode_png()` turns the `(H, W, 3)` `uint8` NumPy RGB array into a valid PNG byte stream by prepending filter byte `0` to each scanline, compressing with `zlib.compress(..., level=1)` for low latency, and assembling `IHDR`, `IDAT`, and `IEND` chunks with CRC-32 checksums via `struct`.

### 5. HTTP Server & Frontend Sync

A `ThreadingHTTPServer` serves two endpoints:

- `GET /` (or `/index.html`): Delivers the embedded HTML/CSS/JavaScript app (`HTML_PAGE`).
- `GET /render`: Computes and returns an `image/png` frame (`Cache-Control: no-store`).

| Query Param | Description | Default / Limits |
| --- | --- | --- |
| `x_min`, `x_max`, `y_min`, `y_max` | Finite complex-plane bounds (`x_max > x_min`, `y_max > y_min`) | `[-2.2, 0.8, -1.2, 1.2]` (`400` on invalid bounds) |
| `width`, `height` | Requested image dimensions in pixels | Defaults `900` × `720`, clamped to `100`–`2400` |
| `palette` | Color palette key (`magma`, `inferno`, `viridis`, `ocean`, `fire`, `grayscale`) | Falls back to `magma` |
| `iter_boost` | Additional iterations added to the automatic depth | Default `0`, clamped to `0`–`5000` |

Each `/render` response includes headers describing the aspect-fitted bounds and render metadata: `X-Xmin`, `X-Xmax`, `X-Ymin`, `X-Ymax`, `X-Max-Iter`, `X-Zoom`, and `X-Render-Ms`.

On the client side, an `AbortController` and monotonic request sequence ID cancel and ignore superseded requests during rapid scrolling or dragging, and previously displayed `ObjectURL` blobs are revoked as soon as the new frame finishes loading.

## Limitations & Customization

- **Precision ceiling:** Calculations use IEEE 754 `float64`, so blocky precision artifacts begin appearing around `1e12×`–`1e13×` zoom (flagged in the status bar). Going deeper would require arbitrary-precision arithmetic (e.g., `mpmath`) or perturbation-theory rendering.
- **Easy tweaks in `mandelbrot_app.py`:**
  - Add favorite coordinates to `PRESETS` inside `HTML_PAGE`.
  - Add or edit color gradients in `PALETTE_STOPS` (and matching `<option>` entries in the `#palette` `<select>`).
  - Adjust brightness/contrast by changing the default `gamma=0.42` in `colorize()`.
  - Raise or lower the `6000` iteration cap in `MandelbrotHandler.do_GET()` depending on your CPU speed.

## License

This is licensed under [MIT](https://mit-license.org/) and free for all to use and distribute.
