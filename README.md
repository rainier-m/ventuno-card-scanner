# Ventuno Q Card Scanner

Local, open-source multi-TCG card scanner and responsive web portal built for the **Arduino Ventuno Q** (Ubuntu ARM64) and an attached **Logitech 1080p Pro Stream (C922 / C922x)** USB webcam.

- **Phase 1 (Implemented):** Local Hybrid OCR + visual tie-breaking scanner with a desktop & mobile web portal over Wi-Fi, supporting **Magic: The Gathering** and **Cyberpunk TCG** (with **Sorcery: Contested Realm** ready to plug in), local MTG calibration & benchmarking, and exports to **Archidekt CSV**, **Generic CSV**, **JSON**, and **Obsidian Markdown**.
- **Phase 2 (Planned — `hardware/`):** Parametric 3D-printed single-card feeding mechanism + printable STLs mounted under the Logitech C922x's 1/4"-20 tripod thread, wired to the Ventuno Q's STM32H5 MCU via the `FeederController` interface.

---

## Features

- **Hybrid OCR + Lazy Visual Tie-Breaker:** OpenCV 63×88 mm card contour detection & 4-point perspective deskew (630×880 px, auto-handles 180° upside-down cards) → RapidOCR (ONNX Runtime) → SQLite FTS5 + RapidFuzz matching → lazy Wi-Fi thumbnail cache (`dHash` / `pHash` / HSV color histogram) to disambiguate identical-art or pre-2015 reprints offline after first sight.
- **Pluggable Multi-TCG Catalogs:**
  - **Magic: The Gathering (`mtg`):** Keyless Scryfall `default_cards` bulk JSON sync.
  - **Cyberpunk TCG (`cyberpunk`):** Ships with a bundled *Welcome to Night City* seed catalog (`data/seeds/cyberpunk_wnc_seed.json`), CSV/JSON upload in the portal, AND optional free **PokéWallet API** sync (`https://api.pokewallet.io/cpk`).
  - **Sorcery: Contested Realm (`sorcery`):** Registered adapter for `https://api.sorcerytcg.com/api/cards`.
- **Confidence Gating & Review Queue:** Low-confidence, blurry, or ambiguous scans never silently corrupt your collection—they route to the web Review Queue with their crop, raw OCR text, and Top-5 one-tap candidates.
- **Logitech C922x V4L2 Manual Controls:** Live sliders in `/calibrate` to disable autofocus/auto-exposure and lock crisp close-up focus, saved to `config/camera_profile.json`.
- **Responsive Desktop & Mobile Portal:** Live MJPEG preview with green/amber card overlay, WebSocket scan feed, audible chime, thumb-friendly mobile controls, and one-click collection exports.

---

## Quick Start on Arduino Ventuno Q (Ubuntu ARM64)

```bash
git clone https://github.com/rainier-m/ventuno-card-scanner.git
cd ventuno-card-scanner
chmod +x scripts/setup_ventuno_q.sh
./scripts/setup_ventuno_q.sh
source .venv/bin/activate
```

### 1. (Optional) Configure Free PokéWallet API Key for Cyberpunk TCG
1. Sign up free (no credit card required) at https://pokewallet.io/dashboard.
2. Generate an API key (`pk_live_...`) — free tier includes 100 req/hr and 1,000 req/day across all sets, cards, images, and daily TCGPlayer/Cardmarket prices.
3. Paste it into `.env`:
   ```env
   POKEWALLET_API_KEY=pk_live_your_key_here
   ```
*(Without an API key, `card-scanner sync --game cyberpunk` automatically loads the bundled local *Welcome to Night City* seed catalog, and you can upload any CSV/JSON card list in the web portal.)*

### 2. Sync Card Catalogs Locally
```bash
# Download Scryfall MTG paper catalog (~100k printings, no API key needed)
card-scanner sync --game mtg

# Load Cyberpunk TCG (PokéWallet API if key set, otherwise bundled WNC seed)
card-scanner sync --game cyberpunk

# Optional: Sorcery: Contested Realm
card-scanner sync --game sorcery
```

### 3. Launch the Local Web Portal
```bash
card-scanner serve --host 0.0.0.0 --port 8000
```
- **On the Ventuno Q:** Open `http://localhost:8000`
- **On your mobile phone (same Wi-Fi):** Open `http://<ventuno-ip>:8000` (find IP with `hostname -I`).

### 4. Access Privately Over Tailscale HTTPS (Recommended for Mobile)
Publish the web portal privately to your tailnet with real Let's Encrypt HTTPS (`https://ventuno-scanner.<your-tailnet>.ts.net`, automatic `wss://` WebSockets, unbuffered MJPEG streaming, and **Funnel OFF**):

```bash
chmod +x scripts/setup_tailscale.sh
./scripts/setup_tailscale.sh
```

What this configures:
```text
phone / browser (on tailnet) ──HTTPS :443──► tailscale serve (Funnel OFF) ──► card-scanner 127.0.0.1:8000
```
- Make sure **MagicDNS** and **HTTPS Certificates** are enabled in your Tailscale Admin Console (`DNS` tab), and optionally **Disable key expiry** on the `ventuno-scanner` machine.
- To restrict the web app strictly to **Tailscale + localhost** (no open LAN port), launch with:
  ```bash
  card-scanner serve --tailscale-only --port 8000
  ```
- The live Tailscale HTTPS URL also appears inside the portal under **Calibrate & Setup → Tailscale Remote Access**.
- To run automatically on Ventuno Q boot, install the systemd unit:
  ```bash
  sudo cp scripts/ventuno-scanner.service /etc/systemd/system/
  sudo systemctl enable --now ventuno-scanner.service
  ```

---

## First-Run Calibration on 10 Magic Cards

1. Mount your **Logitech 1080p Pro Stream (C922x)** facing straight down over a **dark, matte surface** (black playmat or matte cardstock) about **18–25 cm** above the card bed so a 63×88 mm card fills roughly half the frame height.
2. Open the **Calibrate & Setup** tab in the web portal and enable **ROI Overlay** on the Scan tab (or check live sharpness/glare pills).
3. In **Logitech Webcam Controls (V4L2)**:
   - Set `focus_auto` = `0`, then adjust `focus_absolute` until text and bottom-left collector numbers are razor sharp (watch the Sharpness pill peak).
   - Set `exposure_auto` = `1` (Manual), then lower `exposure_absolute` until `Glare` stays below ~5%.
   - Click **Save Profile** so these settings load automatically every time you start the scanner.
4. Place **5–20 real Magic cards** one at a time under the camera (mix modern frames, older borders, dark cards, and a foil), enter each card's expected Name / Set / Collector #, and click **Capture Sample**.
5. Click **Run Benchmark** (or run `card-scanner benchmark --game mtg`) to inspect per-card OCR accuracy, latency, and any misreads before scanning full boxes.

---

## Running Tests & Local Dev on Windows (No Webcam Required)

```powershell
uv sync --extra dev
uv run pytest -v

# Run the portal locally using a folder of card photos instead of a live webcam:
uv run card-scanner serve --replay-dir path/to/card_photos --port 8000
```

## License

MIT
