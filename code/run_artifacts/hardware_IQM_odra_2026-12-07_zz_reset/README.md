# ZZ and reset test on Odra, 7 December 2026

- `zz_reset_odra.py` — circuits (45: Ramsey on the four neighbours of QB3 with QB3 in |0> or |1>, 21 delays 0–3 µs, artificial detuning 1 MHz; reset of QB3 and readout references) and a quick analysis. On the device the counts were retrieved with a small local change to `run` (retrieval of `counts` only); circuits and shots are as in this file.
- `zz_reset_odra_counts.json` — raw counts (1000 shots per Ramsey circuit, 4000 per reset/reference circuit).
- `analyse_zz.py` → `zz_result.json` — damped-cosine fits; static ZZ of QB3 to QB1, QB2, QB4, QB5 and the readout-corrected failed-reset fraction of QB3 (Supplementary Section S15).
