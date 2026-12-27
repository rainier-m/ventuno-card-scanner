# Phase 2 Hardware — 3D-Printed Single-Card Feeder & STM32H5 Controller

This directory is reserved for **Phase 2** deliverables once Phase 1 webcam scanning is calibrated on real Magic: The Gathering and Cyberpunk TCG cards:

- `feeder-cad/` — Parametric 3D CAD source files and printable `.stl` meshes (`hopper.stl`, `roller_chassis.stl`, `separation_gate.stl`, `scan_stage.stl`, `camera_mast.stl` featuring a 1/4"-20 UNC mount for the Logitech 1080p Pro Stream C922x, and `exit_tray.stl`).
- `firmware/` — Arduino Ventuno Q **STM32H5F5** (Zephyr RTOS / Arduino Core) sketch driving the feeder actuator + `VL6180X` Qwiic Time-of-Flight card-arrival sensor (strictly 3.3 V logic with isolated external actuator power), integrated via the Phase 1 `FeederController` protocol (`src/card_scanner/triggers/base.py`).
