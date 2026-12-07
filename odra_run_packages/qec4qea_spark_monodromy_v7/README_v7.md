# QEC4QEA / art-perm: package v7 for IQM Spark "Odra": competing return paths on a three-mode network, with and without DD

One script, `run_spark_v7.py`, one run with a checkpoint, as in v5 and v6. Please send back `spark_v7_ckpt.json` and
`spark_v7_result.png`, together with the printed output of the run (the analysis is printed at the end).

## Why this run

The central claim of the manuscript is that in a non-reciprocal network the competition of return paths selects which permutation
one fixed loop produces. v5 measured the monodromy of a single ring (one return path). v7 tests the claim itself: the SAME loop
of the feedback phase theta, in the SAME compiled circuit, should give two different permutations depending only on the
amplitude b of a competing short path.

The network has three modes and four one-way links:

| link | amplitude | role |
|---|---|---|
| 0 -> 2 | c = e^{i theta} | swept feedback link (the loop) |
| 2 -> 0 | b | short return path (closes a cycle of length 2 with the swept link) |
| 2 -> 1, 1 -> 0 | 1, 1 | long return path (closes a cycle of length 3) |

When the long path dominates (b = 0.2) the loop braids all three mode frequencies into a **3-cycle**. When the short path
dominates (b = 1.4) the same loop exchanges two frequencies and leaves the third in place (**transposition**). Both values lie
far from the threshold, both in the ideal circuit (exact one-step maps at dt = 0.5) and in the continuous model; b = 1.0, which we
also simulated, is a transposition in the circuit but a 3-cycle in the continuous model, so we do not use it.

## What is new in v7 (everything else is as in v6: DD arms, paired design, checkpoint, bootstrap)

1. **Network.** Three mode qubits and two ancillas, as before. Each link is a coherent hop plus a collision with an ancilla
   (the v5 construction); collisions 3 and 4 reuse the two ancillas after a reset, so there are **2 resets per step** (v5/v6: 1).
   41 CZ per circuit (v5: 32), about 6.7 µs with the operation times of 04.08 (v5: 4.7 µs).
2. **Same circuit for both b.** theta enters only the 0 -> 2 link as a frame rotation on mode qubit 2 (as in v5/v6). The value of b
   changes only single-qubit rotation angles in the gates of the 2 -> 0 link: with the transpiler seed of the package the compiled
   skeleton (order of CZ, reset and measurement) is identical for b = 0.2 and b = 1.4. The script checks and prints this at start-up.
3. **Registered analysis.** The b = 1.4 run is analysed raw, as in v5 and v6. It also serves as a calibration run: from it we
   estimate three real diagonal offsets (mode-dependent extra damping, uniform part removed) and apply them to the b = 0.2 run of the
   same DD arm, re-estimated on every bootstrap replicate. Reason, from simulation: in the noise model the raw class at b = 0.2
   depends on how the circuit is routed on the star (transpiler seed), while the corrected class does not (table below). The other
   option for each run is printed as a secondary result.
4. **Budget.** 15 000 shots per setting, 19 phases x 18 settings, two configurations x two DD arms: 4 blocks, about 2.4 h at the
   v6 rate (about 1.9 min per phase and arm). Order of priority when time is short: b = 1.4 on/off first (it is needed to analyse
   b = 0.2), then b = 0.2 on/off.

## How to run

```bash
pip install -r requirements.txt            # as for v6
# smoke test (a few minutes, checks that the server accepts the DD option and that both arms run):
SPARK_BACKEND=iqm IQM_URL=<cocos URL> SPARK_NTHETA=2 SPARK_SHOTS=500 SPARK_BOOT=20 SPARK_CKPT=smoke.json python run_spark_v7.py
# the run (b = 1.4 first):
SPARK_BACKEND=iqm IQM_URL=<cocos URL> python run_spark_v7.py
```

| variable | default | meaning |
|---|---|---|
| `SPARK_CONFIGS` | `b:1.4,b:0.2` | values of b in the order of measurement (b = 1.4 first) |
| `SPARK_DD` | `pair` | `pair` = both arms interleaved phase by phase, `on`, `off` |
| `SPARK_DD_STRATEGY` | `standard` | `standard` or `xx` |
| `SPARK_SHOTS` | 15000 | shots per setting |
| `SPARK_LAYOUT` | (auto) | leave empty; the checkpoint records the initial and final layouts |
| `SPARK_DT`, `SPARK_NTHETA`, `SPARK_BOOT`, `SPARK_CKPT` | 0.5, 19, 500, `spark_v7_ckpt.json` | as in v6 |

Please run in the morning, right after calibration. The script resumes from the checkpoint if it is restarted.
`SPARK_BACKEND=clean python run_spark_v7.py` runs the whole pipeline on a noiseless simulator (under a minute on 8 cores): it returns the
3-cycle at b = 0.2 and the transposition at b = 1.4 with bootstrap frequencies of 0.99 to 1.00 (100 resamples, 20 000 shots).

## Request: measurements around the run

Right before and right after the run, if possible: T2(Ramsey), T2(echo) and T1 of the five qubits used, and the calibration snapshot
(gate and readout fidelities, reset and readout durations). The prediction depends on rho = T2(echo)/T2(Ramsey). If v6 has already
been run, its T2(echo) values are enough.

## Registered prediction (noise model of 24.09.2026)

Noise model as for v5/v6 (T1 16.34 µs, T2 4.41 µs, PRX 1.2e-3, CZ 8.8e-3, readout 2.0e-2, ALAP idle decoherence). DD is modelled by XX
echoes centred in every idle window that fits them (32 pulses per circuit) and by T2(echo) = rho x T2(Ramsey) during protected idling.
19 phases x 15 000 shots, 300 resamples. Entries: bootstrap frequency of the intended class with the registered analysis, for the
transpiler seed of the package, and in brackets the mean (minimum) over four transpiler seeds. See `prediction_v7.json`.

| configuration | DD off | DD on, rho = 1 | rho = 1.5 | rho = 2 | rho = 3 |
|---|---|---|---|---|---|
| b = 0.2: P(3-cycle), corrected | 0.96 (0.93; 0.81) | 0.87 (0.89; 0.76) | 0.99 (0.97; 0.91) | 1.00 (1.00; 0.99) | 1.00 (1.00; 0.98) |
| b = 1.4: P(transposition), raw | 0.62 (0.51; 0.29) | 0.91 (0.62; 0.45) | 0.94 (0.88; 0.84) | 0.96 (0.91; 0.82) | 1.00 (0.96; 0.91) |
| amplitude scale s, b = 0.2 (model) | 0.16 | 0.15 | 0.17 | 0.18 | 0.20 |

Notes: (i) the model underestimated the absolute amplitude scale of v5 (0.16 against 0.31 measured), so s should only be compared
between the arms; (ii) the transposition at b = 1.4 is the weaker side: without DD the model predicts that it is recovered in only
about half of the resamples, and with the uncorrected analysis the class at b = 0.2 is a lottery over the routing (raw mean 0.50 without
DD, minimum 0.05); (iii) the model is Markovian except for the assumed T2(echo).

## What counts as a result (fixed before the run)

In the DD-on arm, with the registered analysis: b = 0.2 returns the 3-cycle and b = 1.4 returns the transposition, each with a
bootstrap frequency of at least 0.95 and above the shuffled-phase null of the same run. This is the hardware test of the threshold
law: one loop, one compiled circuit, two permutations selected by the competing path. The model gives this outcome for rho of about
2 or more; for rho = 1 (DD without gain in T2) it predicts that b = 1.4 falls short. The DD-off arm is reported in the same way; the
model predicts that it fails at b = 1.4. A partial result (correct classes below 0.95) will be reported as such.

## Files

`run_spark_v7.py`, `iqm_spark_circuit.py`, `requirements.txt`, `prediction_v7.json`, `predict_v7.py` (how the prediction was made;
the simulated counts are in `prediction_v7_parts/`), this README.
