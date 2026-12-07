# Repeat of the multiplexed experiment on ibm_aachen, 4 Oct 2026: registration before the run

Goal: repeat the circuits whose ancillas were faulty (copies 8 and 12 of the run of 3 Oct) on other qubits and check whether the weakness of the control comes from placement.
Changes with respect to the run of 3 Oct: patches selected anew, excluding the qubit sets {40,41,42,43,56,63} and {128,127,126,129,118,109} entirely;
assignment: target dt=0.5 ×2, control dt=0.5 ×10, target dt=0.15 ×1 (13 patches); 180 shots per circuit and copy (QPU budget 26 s, estimate about 21 s).
Fault criterion fixed BEFORE the measurement: a copy whose ancilla 4 reads 1 with probability > 0.5 (mean over fixed settings and phases) is faulty.
Main analysis: all copies; sensitivity analysis: without faulty copies. Combined result: pooled new + old control copies (both runs), reported next to the result of the new run alone.
Success criterion of the control (unchanged): pooled bootstrap frequency of the class "identity" ≥ 0.95 (3000 resamples). The threshold is not changed.
Prediction (simulation with the calibration of 3 Oct 2026, 10 virtual repeats, 180 shots): see prediction2_S180.json.
 - target dt=0.5 (2 copies): correct class 1.0; pooled ≥ 0.95 in 0.8 of repeats; single copy 1.0
 - control dt=0.5 (10 copies): correct class 1.0; pooled ≥ 0.95 in 0.3 of repeats (mean 0.89); single copy 0.66
 - target dt=0.15 (1 copy): correct class 0.3
Note: in the run of 3 Oct the model overestimated the purity of the control (predicted pooled mean 0.99, measured 0.94).
