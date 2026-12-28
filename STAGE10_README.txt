SMART AIRCRAFT — STAGE 10 IMPLEMENTATION

FILES
- SmartAircraft_Stage10.py: integrated game source based on the supplied Stage 9 source.
- flight_dynamics.py: separate educational aerodynamic and rotational dynamics module.
- test_flight_dynamics.py: automated unit tests for the new module.

INSTALL
1. Back up your current Smart Aircraft project folder or create a Git branch.
2. Copy SmartAircraft_Stage10.py into the project folder.
3. Rename it to your current main game's Python filename (or run it directly).
4. Put flight_dynamics.py in the SAME folder as the main game script.
5. Keep your existing assets, cache, JSON files and dashboard files in place.
6. Run the game using the same Python environment and dependencies as before.

CONTROLS
- F11 toggles CLASSIC / ADVANCED flight model.
- F7 opens the Engineering Lab.
- F8 starts/stops telemetry recording.
- F10 exports the recorded CSV.

VALIDATION RUN HERE
- Python compilation: passed for SmartAircraft_Stage10.py and flight_dynamics.py.
- Unit tests: 8 passed.
- The Ursina game itself was not launched in this environment, so visual/gameplay integration still needs to be tested on the machine with the project's installed assets and dependencies.

ENGINEERING SCOPE / LIMITATIONS
This is an educational, estimated model. It uses the existing game's heading/pitch/bank coordinates, aerodynamic lift/drag estimates, wind-relative airspeed, bounded stall approximation, angular-rate response, and fixed physics substeps. It is not a validated full rigid-body 6-DOF solver: it does not yet solve a full body-axis velocity vector, quaternion attitude, coupled inertia tensor equations, detailed sideslip derivatives, compressibility, propulsion thermodynamics, or measured aircraft-specific aerodynamic data. The inertia values are currently estimated/configuration placeholders and are not yet used in a complete Euler rigid-body moment solution. Helicopter and balloon paths remain on their existing specialised models.

CLASSIC remains the default to protect existing gameplay. Switch to ADVANCED with F11 after loading a fixed-wing aircraft. If the advanced mode behaves poorly for a particular aircraft, switch back with F11.