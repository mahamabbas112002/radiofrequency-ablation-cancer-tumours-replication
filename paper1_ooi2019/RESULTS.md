# Ooi et al. (2019), 2D verification case: attempt with a Python solver

This is not a COMSOL result, not a full replication, and does not cover the 3D liver cases.

| Measure | This model (finer grid) | Paper | Difference |
|---|---|---|---|
| Max temperature at 5 mm (C) | 99.0 | 97.38 | +2% |
| Max temperature at 10 mm (C) | 85.1 | 77.07 | +10% |
| Max temperature at 15 mm (C) | 68.4 | 59.25 | +15% |
| Max temperature at 20 mm (C) | 56.4 | 46.00 | +23% |
| Coagulation diameter (cm) | 4.46 | 3.64 | +22% |
| Number of pulses | 22 | 25 | -12% |
| First roll-off (s) | 16 | 42 | -62% |
| Starting impedance (ohm) | 52 | 85.7 | -40% |

Grid check: 5,266 and 10,122 cells give temperatures within 0.6 C and diameters 4.33 and 4.46 cm.

Assumed: tissue radius 6 cm, cooling coefficient 5646 W/m2K, constant thermal conductivity, water density
1000 kg/m3, distances measured from the probe axis. The 720 s duration matches the paper's Fig. 3.

Likely reason for the gaps (not confirmed): the lower starting impedance means more power at 85 V.
No values were adjusted to force a match.

Run: `python rfa2d.py 1.4` then `python figures.py`.
