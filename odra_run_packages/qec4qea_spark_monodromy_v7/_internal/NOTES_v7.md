# v7 (6 Nov 2026): notes on the choice of b, made before the run

- Choice of b: noise scan (seed 20261106, model of 24 Sep), P(intended class), raw, DD off / on with ρ=1 / 1.5 / 2 / 3:
  b=1.0: 0.58 / 0.59 / 0.71 / 0.62 / 0.65 (the continuous model gives a 3-cycle, the circuit a transposition: an artefact of the step, rejected);
  b=1.2: 0.66 / 0.82 / 0.87 / 0.92 / 0.97 (continuous: transposition, but gap 0.31, close to the threshold);
  b=1.4: 0.62 / 0.91 / 0.94 / 0.96 / 1.00 (chosen: both definitions agree, gaps 0.86/0.86);
  b=2.0: 0.08 / 0.40 / 0.51 / 0.60 / 0.51 (fails, confused with the identity).
- Ideal gaps (step of 19 phases / continuous model): b=0.2 1.17/1.61; b=1.4 0.86/0.86; threshold about 0.85 in the circuit and about 1.1 in the continuous model.
- Sensitivity to the transpiler seed (same 41 CZ, layout differs only in the leaves of the star and routing): raw b=0.2 DD off: 0.85 / 0.11 / 0.05 / 0.98 for seeds 20261106 / 20261105 / 20260925 / 1. The damping correction from b=1.4 gives 0.96 / 0.93 / 0.86 / 0.96. For b=1.4 the "self" correction is worse in the DD arm (mean 0.73–0.82 against 0.88–0.96 raw), so the registered analysis is: b=0.2 with the correction from b=1.4, b=1.4 raw.
- Log: predict_v7.log; the scan parts for b=1.0/1.2/2.0 were removed, the numbers are given above.
