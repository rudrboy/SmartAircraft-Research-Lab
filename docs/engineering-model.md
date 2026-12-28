# Stage 7 — Engineering model notes

## Purpose

The Stage 7 estimator exposes interpretable aerodynamic quantities alongside the existing game flight model. It is intended for teaching, experimentation and model calibration.

## Equations

Dynamic pressure:

`q = 0.5 * rho * V^2`

Lift estimate:

`L = q * S * CL`

Drag estimate:

`D = q * S * CD`

Parabolic drag polar:

`CD = CD0 + k * CL^2`

Lift coefficient estimate:

`CL = clamp(CL0 + a * alpha, -0.65, CLmax)`

Weight:

`W = m * g`

Lift-to-weight ratio:

`L/W`

Air density uses a standard-atmosphere troposphere approximation with a temperature floor at the tropopause. The current AoA estimate is pitch minus the estimated flight-path angle derived from vertical speed and airspeed.

## Assumptions and limitations

- Generic mass, reference area and aerodynamic coefficients are inferred from aircraft model scale unless overridden in the aircraft performance dictionary.
- The model does not yet represent compressibility, Reynolds-number effects, ground effect, propeller maps, detailed control-surface deflection, full stall hysteresis or a complete six-degree-of-freedom rigid-body state.
- Lift/drag/thrust are telemetry estimates and do not currently drive the existing flight integrator.
- Helicopter and balloon outputs share some common telemetry fields; the simple fixed-wing aerodynamic estimates should not be interpreted as validated rotorcraft/balloon models.
- The project is not certified for real aircraft design, flight training or operational use.

## Calibration path

For each aircraft, add documented values for mass, wing area, zero-lift drag coefficient, induced drag factor, lift-curve slope, maximum lift coefficient and maximum thrust. Record source and uncertainty. Compare trends against published educational/reference data and controlled simulator experiments before making accuracy claims.
