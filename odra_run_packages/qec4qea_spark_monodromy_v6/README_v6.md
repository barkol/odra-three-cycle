# QEC4QEA / art-perm: package v6 for IQM Spark "Odra" (N = 3): v5 circuits with and without dynamical decoupling

One script, `run_spark_v6.py`, one run with a checkpoint, as before. Please send back `spark_v6_ckpt.json` and `spark_v6_result.png`,
together with the output of the run (the analysis is printed at the end).

## Why this run

The v5 run of 29 September worked at dt = 0.5 (target: three-cycle, control: identity), but the post-selected amplitudes are only about 0.31 of
their ideal value, and the same circuits still fail at dt = 0.15. The v5 circuit lasts 4.7 µs with the operation times of 04.08 (32 CZ, one reset
of 1.57 µs, one readout of 1.07 µs) against T2(Ramsey) = 4.4 µs, and the ring qubits idle for 34-73 % of that time (the central qubit for 9 %).
Dynamical decoupling acts on exactly this idle time. We cannot tell in advance how much it helps, because that depends on how much longer
T2(echo) is than T2(Ramsey) on the qubits used. That is why the package also asks for a T2(echo) measurement (below).

## What is new in v6 (everything else is identical to v5: circuits, seed, layout request, analysis)

1. **Server-side DD.** The IQM client (`iqm-client` 22.x, `CircuitCompilationOptions` with `dd_mode` and `dd_strategy`) inserts the DD pulses into the
   idle windows of the pulse schedule. The circuits sent to the device contain no delay gates and keep the fixed pulse skeleton of v5.
   Arm "on": `DDMode.ENABLED` with the standard strategy shipped in `iqm-client` (`STANDARD_DD_STRATEGY`: 8-, 4- and 2-pulse sequences
   chosen by window length); alternative `SPARK_DD_STRATEGY=xx` uses only the two-pulse XX echo. Arm "off": `DDMode.DISABLED`.
2. **Paired design.** The two arms use the same compiled circuits and are measured in alternation, phase by phase (phase 0 on, phase 0 off,
   phase 1 on, ...). Calibration drift is then common to both arms.
3. **Shorter budget.** 15 000 shots per setting (v5: 30 000), target and control at dt = 0.5 only: 4 blocks of 19 phases x 18 settings, about 2.4 h
   at the v5 rate (3.8 min per phase and 30 000 shots, i.e. about 1.9 min per phase and arm at 15 000 shots). A configuration is complete only when
   all 19 phases of both arms are done; order of priority when time is short: target, then control, then (optional) target at dt = 0.15 (add it with
   `SPARK_CONFIGS=target:0.5,control:0.5,target:0.15`).

## How to run

```bash
pip install -r requirements.txt            # qiskit >= 1.0, qiskit-aer, numpy, scipy, iqm-client[qiskit] with CircuitCompilationOptions / DDMode
# smoke test (a few minutes, checks that the server accepts the DD option and that both arms run):
SPARK_BACKEND=iqm IQM_URL=<cocos URL> SPARK_NTHETA=2 SPARK_SHOTS=500 SPARK_BOOT=20 SPARK_CKPT=smoke.json python run_spark_v6.py
# the run:
SPARK_BACKEND=iqm IQM_URL=<cocos URL> python run_spark_v6.py
```

| variable | default | meaning |
|---|---|---|
| `SPARK_DD` | `pair` | `pair` = both arms interleaved, `on`, `off` |
| `SPARK_DD_STRATEGY` | `standard` | `standard` or `xx` |
| `SPARK_CONFIGS` | `target:0.5,control:0.5` | kind:dt in priority order |
| `SPARK_SHOTS` | 15000 | shots per setting |
| `SPARK_LAYOUT` | (auto) | leave empty: v5 used the automatic layout [2,3,0,4,1] with seed 20260925; the checkpoint records the layout, so please check that it is the same |
| `SPARK_NTHETA`, `SPARK_BOOT`, `SPARK_CKPT` | 19, 500, `spark_v6_ckpt.json` | as in v5 |

Please run in the morning, right after calibration, on the same qubits as v5. The script resumes from the checkpoint if it is restarted.
If the server rejects `circuit_compilation_options` or `dd_mode` (older server version), please send us the error message; we then fall back to
inserting echo pulses ourselves.

## Request: measurements around the run

Right before and right after the run, if possible: T2(Ramsey), T2(echo) and T1 of the five qubits used, and the calibration snapshot (gate and readout
fidelities, reset and readout durations). T2(echo)/T2(Ramsey) is the number the prediction below depends on.

## Registered prediction (noise model of 24.09.2026; committed to our repository before this package is sent)

Noise model as for v5 (T1 16.34 µs, T2 4.41 µs, PRX 1.2e-3, CZ 8.8e-3, readout 2.0e-2, ALAP idle decoherence), 19 phases x 15 000 shots, 300 resamples.
DD is modelled by XX echoes centred in every idle window that fits them (about 26 pulses per circuit; the standard IQM strategy may use more) and by
T2(echo) = rho x T2(Ramsey) during DD-protected idling. rho = 1 is the pure cost of the pulses. See `prediction_v6_dd.json`.

| configuration | DD off | DD on, rho = 1 | rho = 1.5 | rho = 2 | rho = 3 |
|---|---|---|---|---|---|
| target dt = 0.5: class (bootstrap P of three-cycle) | 3-cycle (1.00) | 3-cycle (1.00) | 3-cycle (1.00) | 3-cycle (1.00) | 3-cycle (1.00) |
| control dt = 0.5: class (P of identity) | identity (1.00) | identity (1.00) | identity (1.00) | identity (1.00) | identity (1.00) |
| target dt = 0.15: class (P of three-cycle) | identity (0.09) | transposition (0.34) | 3-cycle (0.67) | 3-cycle (0.79) | 3-cycle (0.91) |
| amplitude scale s, target dt = 0.5 (model) | 0.161 | 0.173 | 0.199 | 0.215 | 0.230 |

Notes: (i) the model underestimates the absolute amplitude (the v5 hardware gave s = 0.31, the model gives 0.16), so only the relative change of s
(+7 % for rho = 1 up to +43 % for rho = 3) should be compared with the data; (ii) at dt = 0.5 the class does not change in the model, because the
v5 result was already clean; (iii) the model is Markovian except for the assumed T2(echo), so it cannot tell whether DD helps: that is what the run measures.

What would count as a result, fixed before the run: DD improves the amplitude scale s of both target and control by more than 10 % (paired, same phases) and,
if the dt = 0.15 block is run, the three-cycle bootstrap frequency at dt = 0.15 rises above the DD-off value of the same run. A null result (no change in s) is
informative as well: it would mean that the idle dephasing is not the limit.

## Files

`run_spark_v6.py`, `iqm_spark_circuit.py`, `iqm_spark_backend.py`, `requirements.txt`, `prediction_v6_dd.json`, `predict_dd.py` (how the prediction was made), this README.
