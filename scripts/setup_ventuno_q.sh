#!/usr/bin/env bash
# First-time setup script for Arduino Ventuno Q (Ubuntu ARM64)
set -euo pipefail

echo "=== Installing Ubuntu system dependencies for OpenCV & Logitech V4L2 ==="
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip v4l-utils libgl1 libglib2.0-0

echo "=== Creating Python virtual environment ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example (add POKEWALLET_API_KEY if using Cyberpunk API sync)."
fi

echo "=== Connected V4L2 video devices ==="
v4l2-ctl --list-devices || true

echo ""
echo "Setup complete! Next steps:"
echo "  1. source .venv/bin/activate"
echo "  2. card-scanner sync --game mtg"
echo "  3. card-scanner sync --game cyberpunk"
echo "  4. ./scripts/setup_tailscale.sh   # optional: private Tailscale HTTPS"
echo "  5. card-scanner serve --tailscale-only --port 8000   # or --host 0.0.0.0"
echo ""
echo "To auto-start on boot for user '$USER' in '$PWD':"
echo "  sed -e \"s|User=arduino|User=$USER|g\" -e \"s|/home/arduino/ventuno-card-scanner|$PWD|g\" scripts/ventuno-scanner.service | sudo tee /etc/systemd/system/ventuno-scanner.service >/dev/null"
echo "  sudo systemctl daemon-reload && sudo systemctl enable --now ventuno-scanner.service"
