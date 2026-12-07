# Braiding eigenvalues around a third-order exceptional point on superconducting quantum computers: code and data

Code and raw measurement data for the manuscript
*K. Bartkiewicz, A. Miranowicz, A. Gnatowski, K. Święcicki, J. Rudy, "Braiding eigenvalues around a third-order
exceptional point on superconducting quantum computers"*.

We measure the three-cycle monodromy of a cascaded three-mode bosonic ring on the five-qubit IQM Spark
processor *Odra* (Wrocław University of Science and Technology) and obtain consistent pooled results on an IBM Heron processor
(*ibm_aachen*) with 13–14 multiplexed copies on one chip, including one point of a detuning scan (7 December 2026).

## Layout

| Folder | Content |
|---|---|
| `code/run_artifacts/hardware_PWR_2026-09-24/` | Odra run v4 (24 Sep 2026): raw counts (`spark_v4_ckpt.json`) |
| `code/run_artifacts/hardware_PWR_2026-09-29_v5/` | Odra run v5 (29 Sep 2026): raw counts, main result |
| `code/run_artifacts/hardware_IQM_odra_2026-11-08/` | Odra runs v6 (dynamical decoupling) and v7 (competing return path), 8 Nov 2026: raw counts, logs, calibration |
| `code/run_artifacts/hardware_IQM_odra_2026-12-07_zz_reset/` | Odra ZZ and reset test (7 Dec 2026): Ramsey of the neighbours of QB3, failed resets of QB3; raw counts and analysis (`analyse_zz.py`) |
| `code/run_artifacts/hardware_IBM_aachen_2026-10-03/`, `..._2026-10-04/` | ibm_aachen multiplexed runs: raw counts per job, job identifiers, metadata |
| `odra_run_packages/qec4qea_spark_monodromy_v{5,6,7}/` | Run packages executed on Odra (`run_spark_v5.py`, `run_spark_v6.py`, `run_spark_v7.py`) with the predictions registered before each run |
| `code/aachen_2026-12-07_detuning/`, `code/run_artifacts/hardware_IBM_aachen_2026-12-07/` | Detuning point t = 0.5 on ibm_aachen (7 Dec 2026): probe, registered prediction, raw counts, analysis, permutation test (Supplementary Section S16) and the table of all ibm_aachen copies (Supplementary Table S4) |
| `code/aachen_2026-10-03/` | Multiplexed compilation and submission for ibm_aachen (`aachen_mux.py`, `aachen_run.py`), registered prediction |
| `manuscript/code/` | Simulation and analysis library; `compute_results.py` recomputes all numbers behind Figs. 2–4 from the raw counts |
| `manuscript/data/` | Copies of the raw inputs read by `compute_results.py` (same files as in `code/run_artifacts`); `odra_prediction.json` is the registered v5 prediction, see `odra_run_packages/qec4qea_spark_monodromy_v5/README_v5.md` for a glossary of its Polish keys |
| `manuscript/data_processed/` | Cached processed results (`results.json/.npz`, `run2.json`, `sensitivity.json`, `error_structure.json`, `device_model*.json`) |
| `manuscript/code/device_model/` | Device model of Odra (Supplementary Section S15): density-matrix simulation of the compiled v6 circuits with calibrated decoherence, reset errors and effective ZZ phases from the central qubit, and its maximum-likelihood fit (`fit_zz_reset.py`) |
| `code/analysis_v6v7_2026-11-09/` | Independent analysis of runs v6 and v7 (`compute.py`, `frame.py`) |
| `code/fig_3d_2026-11-07/` | Figure composition (Blender renders + matplotlib overlays, `overlay_3d.py`) |
| `code/fig_interference_2026-11-06/`, `code/advantage_2026-11-07/` | Supplementary figures (readout statistics, many-body cost) |

Some variable names are in Polish, as in the working repository; comments and documentation are in English.

## Reproducing the numbers

```bash
conda create -n odra python=3.12 numpy=2.2.2 scipy=1.17.1 matplotlib
pip install qiskit==2.1.2 iqm-client==34.0.4 qiskit-ibm-runtime qiskit-aer
pip install torch --index-url https://download.pytorch.org/whl/cpu   # device model only
cd manuscript/code
for s in compute_results compute_run2 exact_perm compute_sensitivity compute_error_structure compute_device_model; do python $s.py --force; done
# -> ../figures/data/{results,run2,exact_perm,sensitivity,error_structure,device_model}.json, identical to ../data_processed/
# (device_model.json: equal to rounding, the simulation runs in single precision)
cd ../../code/analysis_v6v7_2026-11-09 && python compute.py --force     # runs v6 and v7
```

The device model simulates the v6 circuits exactly as executed, compiled with qiskit 2.1.2 and stored as QPY in
`manuscript/data/v6_circuits_qiskit212/`. The fit (`cd device_model && python fit_zz_reset.py`, about 200 likelihood evaluations,
about 10 minutes on a GPU) starts from `data_processed/device_model_start.json` and gives `device_model_fit.json`;
`device_model_two_starts.json` holds the optimum reached from two starting points.

All scripts follow a compute-if-missing pattern: analysis writes cached `.json/.npz` files, and plotting
scripts only read them. Every bootstrap block draws from its own random stream, seeded by a fixed seed and
the block name, outcomes are resampled in sorted order and the linear algebra runs on one thread, so the
recomputed files are bit-identical to the cached ones with the pinned numpy and scipy versions above
(other versions change the bootstrap streams and shift low-count frequencies by up to a few percent). `manuscript/data` and `data2` hold copies
of the Aachen runs of 3 and 4 October and the Odra runs of 24 and 29 September in the layout the scripts read.

Re-running on hardware needs your own access: `aachen_run.py` uses a saved `QiskitRuntimeService` account,
and the Odra packages need an IQM server URL and token supplied by the device operator. No credentials are
included in this repository.

## License

MIT (see `LICENSE`).

## Use of AI tools

The code in this repository was written and run with the AI assistant Claude Code (Anthropic), as stated in the Methods of the
manuscript; the authors checked the code and take responsibility for it.
