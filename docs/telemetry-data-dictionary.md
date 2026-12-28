# Stage 8 — Telemetry data dictionary

The recorder samples the active simulator state at approximately 10 Hz. A recording is held in memory and exported as CSV using the F10 action. The buffer is capped at 18,000 samples.

## Main fields

| Field | Meaning | Unit / note |
|---|---|---|
| time_s | Elapsed recording time | seconds |
| speed | Aircraft speed | simulator speed unit; check source conversion |
| altitude | Aircraft altitude | metres in the simulator world |
| heading | Heading | degrees |
| pitch | Pitch attitude | degrees |
| bank | Bank attitude | degrees |
| vertical_speed | Vertical speed | simulator-derived rate |
| throttle | Throttle command | normalized or percent as emitted |
| g_load | Estimated load factor | g |
| density | Estimated air density | kg/m³ |
| dynamic_pressure | Estimated dynamic pressure | Pa |
| aoa_deg | Estimated angle of attack | degrees |
| cl | Estimated lift coefficient | dimensionless |
| cd | Estimated drag coefficient | dimensionless |
| lift_n | Estimated lift | newtons |
| drag_n | Estimated drag | newtons |
| thrust_n | Estimated thrust | newtons |
| lift_to_weight | Estimated lift divided by weight | dimensionless |
| engine_health | Engine condition | percent |
| model_quality | Indicates whether estimates use generic or configured parameters | categorical |

Actual CSV column names and availability are determined by the source implementation. Treat missing optional fields as unavailable rather than zero.

## Interpretation

Values marked as estimates are not sensor measurements. Before using data in a report, preserve the source CSV, document the aircraft parameter set, identify the run conditions, and state the model limitations. Do not present generic estimates as validated aircraft performance.
