# QEC4QEA / art-perm: package v5 for IQM Spark "Odra" (N = 3)

One script, `run_spark_v5.py`, one run with a checkpoint, as before. Please send back
`spark_v5_ckpt.json` (all counts + metadata) and `spark_v5_result.png`.
**No MILP is needed this time**: standard Qiskit transpilation of these circuits gives about 30 CZ.

## Why v4 failed, in numbers

The v4 run of 24.09 used 104–109 CZ per circuit. Almost all of them come from the generic synthesis of
the three 3-qubit collision gates, not from routing on the star: the same circuits need 65 CZ even with
all-to-all connectivity. A noise model built only from the Odra calibration of 24.09 (T1 16.3 µs,
T2 Ramsey 4.4 µs, CZ 99.12 %, readout 98 %, reset 1.572 µs, CZ 60 ns, PRX 20 ns, idle decoherence
along the schedule) reproduces the v4 outcome without any fitted parameter: the target collapses to
the identity. The v4 data also contain an error that depends on the loop phase θ and is almost the same in the target and the control (correlation 0.90 across phases, 0.13 with the phases shuffled). The simplest explanation: in v4 the phase changed the angles of the physical pulses in two gates shared by both configurations, so any fixed error of those pulses depended on θ in the same way in both. More shots do not remove such an error. The v4 circuits are 110 CZ long and last about 11 µs with the operation times of 04.08, i.e. more than 2.5 × T2.

## What is new in v5

1. **Structured compilation in the one-excitation sector.** The ideal circuit never leaves the subspace
   with at most one excitation (seed (|vac⟩+|1_k⟩)/√2, excitation-conserving hopping and collisions,
   reset removes the excitation). Each collision is written as Givens(i,j) → partial exchange (i, ancilla)
   → Givens(i,j)†, which is exact on that subspace (the script checks it at start, error ~1e-16).
   **About 30 CZ and 1 reset per circuit** on the star, instead of about 110.
2. **One fixed pulse skeleton for all phases.** θ enters only the (0,2) bond and its collision, and there
   it is an exact frame rotation on ring qubit 2: U(θ) = RZ₂(a) U(0) RZ₂(−a) with a = −θ. The circuits   are transpiled once with a symbolic angle a and then bound, so all 19 phases have the same number and
   order of gates; θ enters only through z rotations on one qubit (after compilation for a basis without
   RZ: through the phases of PRX pulses). The checkpoint records `fixed_skeleton: true`.
3. **A longer Trotter step.** The circuit cost does not depend on the step dt, while the separation of
   the eigenvalues of the one-step channel grows with dt. The braid is topological, so a coarse step is
   better, up to a limit set by the topology itself (at dt ≈ 1.2 even the noiseless circuit gives a
   transposition). Main runs at dt = 0.5.
4. **A test of the prediction.** A third configuration runs the target at dt = 0.15, the step of v4,
   with the new compilation. The noise model predicts that this still fails (P(3-cycle) 0.07–0.23 for   dt = 0.10–0.15), while dt = 0.5 succeeds. If the hardware reproduces both, the result is a confirmed
   prediction, not a single successful run: the shorter compilation alone is not enough, the longer
   step is needed as well.
5. As in v4: one reset per step, bootstrap inside the script, fixed seeds; in addition a null model with
   the phases shuffled in every bootstrap replicate (reported, not used as the criterion: the decisive
   comparison is the target against the control of the same depth).

## Compilation: what is allowed (unchanged from v4)

Any compiler may be used on top of this, under one condition: on an ideal QPU the compiled circuits must
reproduce the joint per-shot distribution of all measured qubits (ring and ancillas). The estimator
measures X or Y on ring qubit i and, within the same shot, post-selects the other ring qubits and all
ancillas on |0⟩. Please do **not** recompile per phase: the fixed skeleton is part of the protocol.

## How to run

```bash
pip install -r requirements.txt           # qiskit >= 1.0, qiskit-aer, numpy, scipy (+ iqm-client[qiskit] for hardware)
SPARK_BACKEND=clean python run_spark_v5.py    # noiseless check, a few minutes
SPARK_BACKEND=iqm IQM_URL=<cocos URL> python run_spark_v5.py
```

| variable | default | meaning |
|---|---|---|
| `SPARK_CONFIGS` | `target:0.5,control:0.5,target:0.15` | kind:dt, run in this order |
| `SPARK_LAYOUT` | (auto) | optional initial layout, logical 0..4 → physical, e.g. `0,1,3,2,4` |
| `SPARK_NTHETA` | 19 | phases per orbit |
| `SPARK_SHOTS` | 30000 | shots per circuit |
| `SPARK_BOOT` | 500 | bootstrap replicates (analysis only) |
| `SPARK_CKPT` | `spark_v5_ckpt.json` | checkpoint file |

QPU budget as in v4: 342 circuits per configuration. **Please run in the morning, right after
calibration, on the qubits with the best T2**, and if possible keep the three configurations on the same
day. If time is short, the order of priority is: target 0.5, control 0.5, target 0.15.

## Registered prediction

See `prediction_v5.json` (noise model of 24.09, 19 phases × 30 000 shots, 500 bootstrap replicates).
It was committed to our repository before this package was sent. In short:

| configuration | predicted outcome | P(wanted type), 95 % |
|---|---|---|
| target, dt = 0.5 | 3-cycle | 1.00 [0.99, 1.00] |
| control, dt = 0.5 | identity | 1.00 [0.99, 1.00] |
| target, dt = 0.15 | fails (mostly transposition) | 0.23 [0.20, 0.27] vs 1/3 by chance |

The model assumes equal T1/T2 on all qubits and no crosstalk or leakage, so it is optimistic; a
hardware P somewhat lower than 1.00 at dt = 0.5 would not contradict it, a collapse would.

`prediction_v5.json` is kept byte-for-byte as registered, so its keys and description are in Polish
(identical copies: `manuscript/data/odra_prediction.json`, `manuscript/data_processed/odra_prediction.json`).
Glossary: `opis` = description; `data` = date of registration; `konfiguracje` = configurations;
`punkt` = point estimate of the cycle type; `bootstrap` = bootstrap frequencies of the cycle types; `resety` = resets per circuit;
`glebokosc` = circuit depth; `staly_szkielet` = same gate skeleton for all phases; `skan_dt_cel` / `skan_dt_kontrola` =
dt scan, bootstrap P(wanted type) for the target / control.
English translation of `opis`: "Prediction for v5 (Odra), registered before the package was sent to PWr. Model: Odra
calibration of 24.09.2026 (T1 16.34 us, T2 Ramsey 4.41 us, PRX 1.2e-3, CZ 8.8e-3, readout 2.03e-2), durations from
A. Gnatowski's e-mail of 04.08 (reset 1572 ns, CZ 60 ns, PRX 20 ns, measurement 1072 ns), idle decoherence following the
ALAP schedule, equal T1/T2 on all qubits, no crosstalk or leakage. 19 phases x 30 000 shots, 500 bootstrap replicas.
Qubit layout: automatic (optimization_level=3, seed 20260925)."

## Files

`run_spark_v5.py`, `iqm_spark_circuit.py`, `iqm_spark_backend.py`, `requirements.txt`, `prediction_v5.json`,
this README.
