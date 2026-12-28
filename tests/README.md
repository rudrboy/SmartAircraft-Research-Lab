# Test strategy

The full Ursina application requires a graphics-capable desktop environment. Keep pure calculations separately testable where possible.

Before a release:

1. Run `py -m py_compile src/smart_aircraft.py`.
2. Run isolated engineering-model tests with `py -m unittest discover -s tests -v`.
3. Launch the simulator on Windows and verify terrain loading, aircraft selection, ESP32 input, F7 panel, F8 recording, F10 CSV export, and existing modes.
4. Open the exported CSV and verify timestamps, units, plausible ranges, and no personal network credentials.
5. Record the Python version, OS, hardware, test conditions and known limitations.

Do not interpret passing syntax/unit tests as proof that the full 3D runtime or ESP32 hardware link works.
