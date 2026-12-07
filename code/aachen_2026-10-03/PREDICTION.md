# Multiplexed experiment on ibm_aachen (Heron r3): prediction registered before the run, 3 Oct 2026

Protocol: N=3, 19 phases × 18 tomographic circuits, 14 disjoint six-qubit patches in one job, 300 shots per circuit and patch,
31 CZ and 1 reset per circuit, fixed skeleton (angle parameter on qubit 2). Assignment: target dt=0.5 ×3, control dt=0.5 ×8, target dt=0.15 ×2, target dt=0.3 ×1.
Model: density-matrix simulation with the Aachen calibration of 3 Oct 2026 (per-qubit T1, T2, CZ/sx/readout errors, idle relaxation along the ALAP schedule).
Prediction = 10 virtual experiments (simulated distributions sampled with 300 shots), 300 bootstrap resamples.

| configuration | copies | predicted class | P(pooled: class correct) | P(pooled: class correct and bootstrap ≥ 0.95) | P(single patch correct) |
|---|---|---|---|---|---|
| target dt=0.5 | 3 | 3-cycle | 1.0 | 1.0 | 1.00 |
| control dt=0.5 | 8 | identity | 1.0 | 0.9 | 0.80 |
| target dt=0.15 | 2 | 3-cycle (weak) | 1.0 | 0.0 | 0.55 |
| target dt=0.3 | 1 | ambiguous (0.2 correct) | 0.2 | 0.0 | 0.20 |

Noiseless simulation: 3-cycle over the whole range dt = 0.1–1.0, control at dt=0.5 = identity; failures at larger dt come from noise and the branch of the logarithm.
Main success criterion (fixed before the measurement): pooled target dt=0.5 = 3-cycle and pooled control dt=0.5 = identity, each with a bootstrap frequency ≥ 0.95.
Scripts: aachen_mux.py (plan and simulation), aachen_run.py (submission), predict.py (prediction). Calibration: aachen_cal.json.
