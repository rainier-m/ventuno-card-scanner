#!/usr/bin/env bash
# Expose the Arduino Ventuno Q Card Scanner Web Portal privately over Tailscale HTTPS.
# - Tailnet-only (Tailscale Funnel stays OFF — never publicly exposed)
# - Real Let's Encrypt HTTPS on port 443 -> http://127.0.0.1:8000 (supports wss:// WebSockets + MJPEG)
set -euo pipefail

TS_HOSTNAME="${TS_HOSTNAME:-ventuno-scanner}"
SCANNER_PORT="${SCANNER_PORT:-8000}"

if ! command -v tailscale >/dev/null 2>&1; then
  echo "=== Installing Tailscale on Ubuntu ARM64 ==="
  curl -fsSL https://tailscale.com/install.sh | sh
fi

echo "=== Enabling and starting tailscaled ==="
sudo systemctl enable --now tailscaled

echo "=== Connecting Ventuno Q to your Tailnet as '${TS_HOSTNAME}' ==="
echo "(If prompted, open the login link on your phone/PC to approve this device.)"
sudo tailscale up --hostname="${TS_HOSTNAME}"

echo "=== Publishing http://127.0.0.1:${SCANNER_PORT} privately over Tailscale HTTPS (Funnel OFF) ==="
# Ensure Funnel is explicitly disabled and publish tailnet-only HTTPS serve
sudo tailscale funnel reset >/dev/null 2>&1 || true
sudo tailscale serve --bg "http://127.0.0.1:${SCANNER_PORT}"

echo ""
echo "=== Current Tailscale Serve status ==="
tailscale serve status || true

DNS_NAME="$(tailscale status --json | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("Self") or {}).get("DNSName","").rstrip("."))' 2>/dev/null || true)"
echo ""
if [ -n "${DNS_NAME}" ]; then
  echo "Tailscale HTTPS Portal URL: https://${DNS_NAME}"
else
  echo "Tailscale Serve configured. Check your exact HTTPS URL with: tailscale serve status"
fi
echo ""
echo "Checklist in Tailscale Admin Console (https://login.tailscale.com/admin):"
echo "  1. DNS -> MagicDNS = ON and HTTPS Certificates = ON (required for port 443 TLS)."
echo "  2. Machines -> '${TS_HOSTNAME}' -> Disable key expiry (recommended for an always-on appliance)."
echo ""
echo "Tip: To make the portal reachable ONLY via Tailscale (and localhost), run:"
echo "  card-scanner serve --tailscale-only --port ${SCANNER_PORT}"
