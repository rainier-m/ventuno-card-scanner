#!/usr/bin/env bash
# Compile and upload the Ventuno Q onboard LED Matrix & RGB status sketch
# to the STM32H5F5 microcontroller on your Arduino VENTUNO Q.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKETCH_DIR="$(cd "${SCRIPT_DIR}/../firmware/ventuno_led_status" && pwd)"

if ! command -v arduino-cli >/dev/null 2>&1; then
  echo "arduino-cli was not found on PATH."
  echo "Alternative: Open ${SKETCH_DIR}/ventuno_led_status.ino inside Arduino App Lab and click Upload."
  exit 1
fi

echo "=== Detecting Arduino VENTUNO Q board FQBN ==="
FQBN="${VENTUNO_FQBN:-}"
if [ -z "${FQBN}" ]; then
  FQBN="$(arduino-cli board listall 2>/dev/null | awk '/ventuno/ {print $NF; exit}')"
fi
if [ -z "${FQBN}" ]; then
  FQBN="arduino:zephyr:ventuno_q"
fi
echo "Using FQBN: ${FQBN}"

echo "=== Compiling ${SKETCH_DIR} ==="
arduino-cli compile --fqbn "${FQBN}" "${SKETCH_DIR}"

echo "=== Uploading to Ventuno Q STM32 MCU ==="
arduino-cli upload --fqbn "${FQBN}" "${SKETCH_DIR}"

echo "=== Verifying arduino-router service & socket group access ==="
if getent group arduino-router >/dev/null 2>&1; then
  if ! id -nG "${USER}" | tr ' ' '\n' | grep -qx "arduino-router"; then
    echo "Adding ${USER} to 'arduino-router' group for /var/run/arduino-router.sock access..."
    sudo usermod -aG arduino-router "${USER}"
  fi
fi
if systemctl is-active --quiet arduino-router 2>/dev/null; then
  echo "arduino-router is active and running."
else
  echo "Note: Ensure arduino-router is running (sudo systemctl enable --now arduino-router)."
fi

echo "Done! Test the LEDs from Calibrate & Setup -> Ventuno Q LED Panel in the web portal."
