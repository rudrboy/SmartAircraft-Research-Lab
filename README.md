# Smart Aircraft — Aerospace Simulation & Engineering Lab

A Python/Ursina aircraft simulation and engineering experimentation project. This repository contains the combined Stage 7 + 8 milestone: an engineering-estimate panel and a repeatable flight-data recorder, integrated into the existing simulator.

## Current capabilities

- Streamed 3D terrain, selectable locations, local terrain import and smart-city generation.
- Multiple aircraft classes, keyboard and ESP32 tilt-controller input.
- Weather, Search & Rescue, aircraft condition/damage, runway landing and repair.
- Optional encounter gameplay with deliberately fictional, non-real-world arcade mechanics.
- **Stage 7 — Engineering analysis:** ISA troposphere density estimate, dynamic pressure, angle-of-attack estimate, lift/drag coefficients, lift/drag/thrust estimates, lift-to-weight ratio and aircraft condition context.
- **Stage 8 — Experiment telemetry:** 10 Hz sampling, bounded in-memory buffer, CSV export, repeatable time-series records.

## Important model limitations

The Stage 7 aerodynamic quantities are generic engineering estimates, not validated aircraft performance data. The existing real-time flight integrator has not been replaced by a certified six-degree-of-freedom aerodynamic model. Generic mass, wing area and aerodynamic coefficients are inferred from model scale unless optional per-aircraft values are supplied in the aircraft performance dictionary (`mass_kg`, `wing_area_m2`, `cd0`, `induced_drag_k`, `cl_alpha_per_deg`, `cl_max`, `max_thrust_n`). Calibrate these against trustworthy reference data before using results for research claims. This software is an educational simulation, not a flight-training or safety-critical tool.

## Requirements

- Python 3.10+
- Ursina
- NumPy (recommended)
- Pillow
- Rasterio (optional, for GeoTIFF terrain import)

Install the core packages:

```powershell
py -m pip install -r requirements.txt
```

Optional GeoTIFF support:

```powershell
py -m pip install rasterio
```

## Run

From the repository root:

```powershell
py src/smart_aircraft.py
```

## Stage 9 — Waypoint autonomous navigation

Stage 9 adds a terrain-aware waypoint route follower on top of the existing game autopilot.

| Key | Action |
|---|---|
| `I` | Generate and activate a four-leg survey circuit |
| `O` | Append a terrain-clear waypoint ahead |
| `P` | Pause/resume the existing autopilot |

The route follower steers toward each waypoint, advances when within its arrival radius, and requests a terrain-clear altitude. The existing forward terrain/obstacle sampling remains active. The feature supports fixed-wing aircraft and helicopters; balloons are excluded.

This is a simulation navigation feature, not a real-world flight controller. The route planner uses a simple bounded circuit and local terrain samples; it does not perform global path optimisation, certified obstacle clearance, weather-aware route planning, or autonomous runway landing. Test with conservative speeds and inspect the route in the simulator.

## Engineering Lab controls

| Key | Action |
|---|---|
| `F7` | Show/hide engineering analysis panel |
| `F8` | Start/stop experiment recording |
| `F10` | Export recorded samples to CSV |

CSV files are written to `Documents/SmartAircraft_Experiments/`. The recorder samples at approximately 10 Hz and retains at most 18,000 samples (about 30 minutes) to bound memory use. Start a new recording to clear the previous in-memory run.

The panel explicitly labels aerodynamic values as generic estimates. Use the CSV columns and `model_quality` field when processing results.

## ESP32 controller

The existing simulator includes a Wi-Fi/WebSocket ESP32 input path. This milestone does not replace the physical controller or its firmware. Start the ESP32 controller as in your existing working setup, then launch the simulator. The simulator falls back to keyboard input if the ESP32 link is unavailable. Do not commit Wi-Fi credentials or personal network details to a public repository.

## Repository layout

```text
SmartAircraft-Research-Lab/
├── src/
│   └── smart_aircraft.py
├── docs/
│   ├── engineering-model.md
│   └── telemetry-data-dictionary.md
├── tests/
│   └── test_engineering_model.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Development and validation

- Syntax check: `py -m py_compile src/smart_aircraft.py`
- Unit tests: `py -m unittest discover -s tests -v`
- Full 3D runtime tests require a Windows machine with project dependencies and graphics drivers installed.

## Suggested next research step

Add measured/reference parameters for each aircraft and compare predicted lift, drag and stall trends against a documented source or controlled experiment. Record the source, units, assumptions and uncertainty for every calibrated parameter.
