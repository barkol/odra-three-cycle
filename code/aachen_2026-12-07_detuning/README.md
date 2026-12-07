# Detuning point t = 0.5 on ibm_aachen (7 December 2026)

One point of the detuning scan t(2i, 0, -2i)eps of the main text: three copies at t = 0.5 (`half`), one target (t = 0) and one
control (t = 1) copy in one multiplexed run (300 shots, 19 phases, dt = 0.5).

- `probe.py`, `snapshot.py`, `common.py`: coupler/reset probe and calibration snapshot used to select the copies.
- `plan.py`: copy selection, random assignment and the noise-model prediction (`prediction.json`), written and committed before submission.
- `run.py`: submission (two jobs, with a safety gate after the first). Raw counts and job ids: `../run_artifacts/hardware_IBM_aachen_2026-12-07/`.
- `analyse.py`: class, bootstrap, shuffled-phase null and eigenvalue displacement per copy and pooled -> `result_recomputed.json` (= `result.json`).
- `permutation_test.py`: permutation test of Supplementary Section S16 (bootstrap frequency of the three-cycle in the measured order of
  the phases against 1000 random orders, pooled and per copy) -> `permutation_test.jsonl` (one line per order) and `permutation_test.json`;
  `python permutation_test.py --check` recomputes four entries.
- `all_copies.py`: Supplementary Table S4, every copy of run 1, run 2 and of 7 December without the fault criterion -> `all_copies.json`, `table_S4.tex`.

`plan.py`, `run.py`, `probe.py` and `snapshot.py` are kept as executed; their paths refer to the working layout (`dane/` = data, `hw_run/`).

`plan.json` and `prediction.json` are the files written by `plan.py` (`dane/plan_half.json` and `dane/prognoza_half.json`) and are
kept unchanged as registered, so some keys and the note are in Polish. Glossary:
- `plan.json`: `asg` = assignment (name, kind, dt, replica, qubits); `zakaz` = excluded qubits; `zly_reset` = qubits with a bad reset
  (P(1) after X and reset above `reset_max`); `kopie_wszystkie` = all candidate copies.
- `prediction.json`: `created` = time of registration; `kopie` = number of copies; `klasa` = intended class; `P_klasa` = probability
  that the pooled point class is the intended class (10 virtual experiments); `P_klasa_i_095` = the same with bootstrap frequency ≥ 0.95;
  `sr_boot` = mean bootstrap frequency of the intended class; `P_pojedyncza` = probability that a single copy returns the intended class;
  `proba_zerowa_3cykl` = shuffled-phase null, frequency of the 3-cycle.
- `note`: "prediction registered before submission; H05 = detunings 0.5*(2i,0,-2i)eps, ideally a 3-cycle, ideal shuffled-phase null 0.31".
- Paths: `dane/` = data, `sonda_*` = probe, `kal.json` = calibration snapshot, `prognoza` = prediction, `prog_sim` = prediction simulations.
