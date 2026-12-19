# Rebuilding three liver-ablation papers: a physics model and two neural networks

Three small reproduction studies from the same research group's work on radiofrequency ablation (RFA) of liver tumours. RFA destroys a tumour by heating it with a needle-shaped probe; computer models help plan where to put the probe, but they are slow. The three papers attack that from two sides: a detailed physics model, and neural networks that give the answer in a fraction of the time:

1. **Ooi et al. (2019)**, *Computers in Biology and Medicine* 106, 12-23: a detailed physics model, and how much the artificial boundary of the model changes the predicted burn.
2. **Bhutta, Liao and Ooi (2024)**, IEEE IECBES, 255-260: a Fourier neural operator that predicts the temperature movie in seconds instead of minutes.
3. **Fezovich, Liao and Ooi (2026)**, IEEE ISBI: a 3D time-aware neural operator that jumps straight to any chosen time in one step.

None of the studies reproduces its paper exactly. All are honest partial reproductions: what worked, what did not, and what I had to assume are written down below. The full write-ups are in [`docs/`](docs).

## Tools used

| Purpose | Tool |
|---|---|
| Finite element modelling | COMSOL Multiphysics 6.4 (AC/DC and Heat Transfer modules), driven by Java scripts in batch mode |
| Full 12-minute simulation | A finite-volume solver written in Python (NumPy, SciPy sparse solvers) |
| Neural networks | PyTorch (CPU only), Fourier neural operators written from scratch |
| 3D data for paper 3 | A finite-difference solver written in Python (NumPy, SciPy) |
| Plots | Matplotlib, scikit-image (3D temperature shells) |
| Machine | Windows laptop, Intel i7, 16 GB RAM, no GPU |

---

## Paper 1: Ooi et al. (2019), the boundary-condition study

### The idea
Electric current warms the tissue, heat spreads and blood carries some away, and at about 100 C the water boils, the tissue dries out and the resistance jumps. The generator then cuts power for 20 s and restarts, with a lower voltage if the last burst was short. The paper asks how much the model's artificial outer boundary changes the result.

### What I did
1. Collected every value from the paper's tables and text.
2. Built the paper's 2D verification case (an ex vivo tissue ball, cooled 18G probe, 85 V start, 12 minutes) in COMSOL.
3. Added the pulsing rule with COMSOL's Events interface. With boiling included, the solver slowed down and failed at about 15 s after an hour of computing.
4. Wrote a Python solver for the same equations, treating boiling as stored latent heat. It finishes the full 12 minutes in under an hour.
5. Checked two mesh sizes (5,266 and 10,122 cells); results moved by under 0.6 C.

### Results

![Impedance over 12 minutes](images/p1_impedance_verification.png)

Each spike is a boiling-triggered shut-off. The paper shows 25 pulses; the model here gives 22.

![Temperature and damage](images/p1_temperature_and_damage.png)

| Measure | This work | Paper | Difference |
|---|---|---|---|
| Max temperature at 5 mm (C) | 99.0 | 97.38 | +2% |
| Max temperature at 10 mm (C) | 85.1 | 77.07 | +10% |
| Max temperature at 15 mm (C) | 68.4 | 59.25 | +15% |
| Max temperature at 20 mm (C) | 56.4 | 46.00 | +23% |
| Damage diameter (cm) | 4.46 | 3.64 | +22% |
| Pulses in 12 min | 22 | 25 | -12% |
| First roll-off (s) | 16 | 42 | -62% |
| Starting impedance (ohm) | 52 | 85.7 | -40% |

The likely reason (not confirmed): the model starts at a lower impedance, so the same 85 V delivers more power. A hand estimate of the probe resistance also lands near 50-60 ohm. Nothing was tuned to force a match.

### Model C: a tumour far from the liver edge

Model C in the paper keeps the tumour well inside the liver, so the cut-off domain is a 4.5 cm sphere and no patient CT data is needed. I solved an approximate 2D axisymmetric version for the paper's four boundary cases (tumour treated as an equal-volume spheroid, 11 mm probe centred on it, 70 V start).

| Case | Boundary | Damage volume here (cm3) | Paper (cm3) | Difference | Pulses | First roll-off (s) |
|---|---|---|---|---|---|---|
| 1 | Ground, 37 C | 10.31 | 33.56 | -69% | 19 | 9 |
| 2 | Ground, insulated | 10.31 | 33.23 | -69% | 19 | 9 |
| 3 | Robin, 37 C | 10.32 | 34.28 | -70% | 18 | 12 |
| 4 | Robin, insulated | 10.32 | 34.29 | -70% | 18 | 12 |

The damage volume here is about a third of the paper's, and the first roll-off comes much earlier (9 s and 12 s against about 40 s and 105 s). Two features of the paper's story do appear: Robin conditions give a longer first heating period than grounded ones, and the thermal condition barely matters when the tumour is far from the boundary. One suspect is the probe length, which I assumed to be 11 mm because the paper's Model C value was not in the text I used (see the sensitivity check below).

Sensitivity check with a 21 mm active probe (the paper's Model B length):

| Case | Damage volume (cm3) | Paper (cm3) | First roll-off (s) | Pulses |
|---|---|---|---|---|
| 1 | 22.69 | 33.56 | 19 | 19 |
| 3 | 22.65 | 34.28 | 27 | 18 |

A longer probe moves the result in the right direction: the damage volume more than doubles (10.3 to 22.7 cm3) and the first roll-off comes later (9 s to 19 s for ground, 12 s to 27 s for Robin). It is still about a third below the paper's volume and well short of its 40 s and 105 s roll-off times, so probe length explains part of the gap, not all of it. The tumour shape, the exact probe position and the starting voltage are other unstated details that could matter; none was tuned.

![Model C impedance](images/p1_modelC_impedance.png)

![Model C damage](images/p1_modelC_damage.png)

### Assumptions I had to make
Tissue radius 6 cm, probe cooling coefficient 5646 W/m2K (the paper's value for its liver models), constant thermal conductivity, 720 s duration (matches the paper's Fig. 3).

### COMSOL files
- [`paper1_ooi2019/comsol/RFA_2D_simplified_25V_with_3D_plots.mph`](paper1_ooi2019/comsol/RFA_2D_simplified_25V_with_3D_plots.mph): a solved simplified model (constant 25 V, no pulsing, no boiling effects). Open Results and click "3D temperature (revolved)".
- [`paper1_ooi2019/RfaVerify.java`](paper1_ooi2019/RfaVerify.java): the script that builds it. [`ooi2019_parameters.txt`](paper1_ooi2019/ooi2019_parameters.txt) lists the parameters for COMSOL.

### Not done
The paper's 3D patient livers (Models A and B) need CT scans from the public 3D-IRCADb database.

---

## Paper 2: Bhutta et al. (2024), the neural-operator surrogate

### The idea
A finite element simulation of a short procedure can take 15 minutes. A Fourier neural operator (FNO) learns one 5-second step: it takes the temperature map plus maps of tissue properties and returns the next temperature map. Fed its own output 120 times, it produces the 10-minute movie.

### What I did
1. Wrote a 2D finite-difference simulator (electric potential and bioheat equations, 101 x 101 grid, 0-600 s every 5 s) to create training data, since the paper's data are not available.
2. Made 8 training simulations (conductivity, thermal conductivity and blood flow varied one at a time) and 2 unseen test cases.
3. Built and trained the FNO (64 channels, recursive training over 100 steps, Adam).
4. Looked at the pictures, found the failure, fixed it, repeated for the two-region tumour case.
5. Built a 2D COMSOL model as an independent check.

### Three failures and a fix
A model that predicts the average temperature everywhere already scores a 3-6 C error, because most of the liver stays near 37 C. A small error is not enough; you have to look at the picture.

| Version | What changed | Test error (C), sigma 0.4 / 0.7 | What I saw |
|---|---|---|---|
| 1 | Paper's setup (learning rate 2e-5), then 1e-3 | 3.59 / 6.25 and 3.57 / 6.46 | Flat field, no hot spot |
| 2 | Predict the temperature change | 3.66 / 6.15 | Still flat: nothing told the network where the needle was |
| 3 | Add x, y and a needle mask as inputs | 0.54 / 0.96 | A proper hot spot at the needle |
| 4 | Two regions with a tumour | 0.80 / 1.46 | Works; the tumour outline shows in the error |

![Version 1](images/p2_v1_flat_prediction.png)

![Version 3: one region](images/p2_v3_one_region.png)

![Version 4: tumour](images/p2_v4_two_region_tumour.png)

The faint half-circle in the middle column of the last figure is the edge of the tumour region, picked up by the network on its own. The errors are largest at the needle and along the tumour edge.

![Error over time, one region](images/p2_v3_error_over_time.png)

![Error over time, two regions](images/p2_v4_error_over_time.png)

### Differences from the paper
The paper gives a learning rate of 2e-5 for 200 epochs; I used 1e-3 for 10 epochs because the smaller value did not learn in my setup. I also added the needle inputs and the temperature-change output. The domain (6 x 6 cm), needle (1 cm, 22 V), parameter values and tumour conductivity (0.4 inside, 0.3 outside) are my assumptions. The errors above are measured against my own simulations, so they cannot be compared directly with the paper's numbers (1.60, 11.81 and 7.35 C).

Prediction takes about 9 s (one region) to 18 s (two regions) on a laptop CPU. My own solver takes 1.2 s per simulation, so the paper's large speed-up does not show up against my simple reference.

### COMSOL file
[`paper2_bhutta2024/comsol/Bhutta2024_2D_COMSOL.mph`](paper2_bhutta2024/comsol/Bhutta2024_2D_COMSOL.mph): 2D model of the one-region setup. Near the needle tip after 600 s it gives 58.0 C, against 55.8 C from the Python reference. Open Results > "Temperature at 600 s".

### Not done
The resolution comparison (32, 64, 86, 101), the full two-region parameter sweeps, and any 3D version (the paper itself is 2D).

---

## Paper 3: Fezovich, Liao and Ooi (2026), the time-aware 3D neural operator

### The idea
The 2024 network takes one 5-second step at a time and chains the steps, so errors pile up. This paper tells the network which time you want and asks for the answer in one pass, in 3D. A Fourier-encoded time input rescales the network's features, a "factorised spatial modulator" gives each tissue property (electrical conductivity, thermal conductivity, blood flow) its own scale-and-shift maps, and three Fourier layers predict the temperature change.

### What I did
1. Wrote a 3D finite-difference solver (electric potential, Joule heating, bioheat with blood cooling, conductivity that depends on temperature, boiling as stored latent heat) on a 41 x 41 x 41 grid, since the paper's finite-element data are not available.
2. Chose 50 tissue-property sets with a Sobol sequence and simulated each for 600 s (121 volumes each, 6,050 in total): a 0.12 m liver block, 3 cm tumour, cooled probe.
3. Built the network from the paper's description, at about a twentieth of its size so it trains on a laptop CPU (16 channels and 8 Fourier modes instead of 32 and 16).
4. Trained on 30 cases, validated on 10 and tested on 10, then trained an identical copy without the modulator to repeat the paper's ablation.

### Results at 600 s, 10 held-out cases

| Measure | With modulator | Without | Paper (with / without) |
|---|---|---|---|
| RMSE (C) | 0.223 +/- 0.230 | 0.245 +/- 0.231 | 0.220 +/- 0.040 / 0.854 +/- 0.038 |
| MSE (C^2) | 0.103 +/- 0.209 | 0.113 +/- 0.239 | 0.074 +/- 0.033 / 0.884 +/- 0.098 |
| Dice at 50 C | 0.939 +/- 0.076 | 0.936 +/- 0.072 | 0.968 +/- 0.004 / 0.819 +/- 0.017 |

The spread here is across 10 cases, the paper's across 5 folds, so the two are not the same kind of number. Prediction takes 113 ms (81 ms without the modulator) on a laptop CPU with a small network; that should not be compared with the paper's 9.2 ms.

![3D temperature at 150, 300 and 600 s](images/p3_3d_prediction_vs_truth.png)

![Error over time](images/p3_error_over_time.png)

![Slice through the probe](images/p3_slice_through_probe.png)

The average error matches the paper, but one test case drives the spread: its tissue reaches 103 C, passes through boiling, and has an error of 0.85 C (Dice 0.76). Every other case is below 0.34 C. The per-case table is in [`paper3_fezovich2026/per_case_600s.txt`](paper3_fezovich2026/per_case_600s.txt).

### Does the modulator matter?
In the paper, removing it makes the error about four times larger. Here the modulator helps on 8 of 10 cases and lowers the average slightly (0.223 against 0.245 C), most clearly at earlier times (squared error 0.016 against 0.025 at 150 s). The effect is small and well inside the case-to-case spread, so the paper's main ablation result is **not reproduced**. Likely reasons, untested: my property ranges are narrower and smoother, and my network is much smaller.

![With and without the modulator](images/p3_modulator_comparison.png)

### Assumptions I had to make
Applied voltage 30 V (the paper does not state it; at 20 V the heated zone was too small), the property ranges, tumour and probe tip centred in the block, conductivity and thermal-conductivity temperature laws, a 3 mm solver grid, the number of Fourier time features and size of the time network, and the meaning of one "epoch" (100 random batches here).

### Not done
Five-fold cross-validation, the full-size network and 50 long epochs (days on this laptop), the PhysRFANet baseline, and the vessel extension.

### Files
No COMSOL file for this paper: the data come from [`data3d.py`](paper3_fezovich2026/data3d.py), my own solver, and the network is in [`tafno.py`](paper3_fezovich2026/tafno.py).

---

## Repository layout
```
docs/                    full write-ups (PDF)
images/                  all figures used above
paper1_ooi2019/          rfa2d.py (verification case), rfa2d_modelC.py, figures.py, COMSOL file and script
paper2_bhutta2024/       data.py, data2.py, fno_v*.py, COMSOL file and script
paper3_fezovich2026/     data3d.py (3D simulator), tafno.py (network), figure scripts, results
```

## Running it
```
pip install numpy scipy matplotlib torch
cd paper1_ooi2019
python rfa2d.py 1.4              # about 1 hour
python rfa2d_modelC.py 1 600     # cases 1 to 4
cd ../paper2_bhutta2024
python data.py && python fno_v3_needle_input.py train && python fno_v3_needle_input.py eval
python data2.py && python fno_v4_two_region.py train && python fno_v4_two_region.py eval
```
Paper 3:
```
cd ../paper3_fezovich2026
V_APP=30 python data3d.py gen 0 50                       # 50 simulations, about 2 minutes each (4 in parallel is fine)
WIDTH=16 MODES=8 BATCH=8 BPE=100 python tafno.py train 35
WIDTH=16 MODES=8 BATCH=8 BPE=100 python tafno.py train nofsm 35
python figures_paperstyle.py
```
Model weights and generated data files are not included (large); the scripts recreate them.

## References
- Ooi EH, Lee KW, Yap S, Khattab MA, Liao IY, Ooi ET, Foo JJ, Nair SR, Mohd Ali AF. The effects of electrical and thermal boundary condition on the simulation of radiofrequency ablation of liver cancer for tumours located near to the liver boundary. Comput Biol Med. 2019;106:12-23. doi 10.1016/j.compbiomed.2019.01.003
- Bhutta MA, Liao IY, Ooi EH. A preliminary study on Fourier neural operator-based surrogate models for radiofrequency ablation for small liver cancer treatment planning. IEEE IECBES 2024, 255-260. doi 10.1109/IECBES61011.2024.10991019
- Fezovich AJ, Liao IY, Ooi EH. Time-aware neural operator for liver radiofrequency ablation planning. IEEE ISBI 2026. doi 10.1109/ISBI61048.2026.11515419
