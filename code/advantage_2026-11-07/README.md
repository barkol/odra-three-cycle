# Where could an advantage appear? (7 Nov 2026, estimate)

**Model** (`mb_monodromy.py`). N qubits in a one-way ring with feedback c=e^{iθ}, sector of k excitations. The no-jump evolution has the generator
G_k = Σ M_ij σ⁺_i σ⁻_j − iU Σ n_j n_{j+1} with random detunings (W=0.4, fixed seed). The detunings break translation invariance and integrability; without them the homogeneous ring has exact degeneracies and is solvable by the Bethe ansatz.

**Measured quantity.** The cycle type of the permutation of the D=C(N,k) eigenvalues after one loop in θ. The phase grid is refined until the step is below 0.3 of the minimum gap. Results are in `data/mb_N_k_U_w0.4.json`, one file per configuration, so the computation can be resumed.

## Results
- **U=0:** the class agrees with the free-fermion prediction (Jordan–Wigner with boundary sign (−1)^{k−1}) in all non-degenerate cases; a correctness check of the code.
- **U=3:** the class is irregular and does not follow from the free picture, i.e., it is a genuinely many-body function. Examples: N=7, k=3: [10,5,4,4,3,2,1×7]; N=9, k=4: [24,18,17,16,13,9,6,6,4,2,1,…].
- **Minimum gap at U=3:** decreases as ≈ D^−1.6 for 10≤D≤126 (`fig_advantage.py`); including the point D=6 gives D^−0.86, so the exponent is uncertain (0.9–1.6).
- **The interaction needed to change the class decreases with D:** at D=126, U=0.5 suffices, whereas at D≤56 even U=1 does not.

## Cost estimate of the full class
Dense diagonalization, 25 D³ flop per phase, number of phases ∝ 1/gap, 330 GFLOPS (one workstation).

| N | k | D | classical time | memory |
|---|---|---|---|---|
| 12 | 6 | 924 | ~1 h | — |
| 14 | 7 | 3432 | ~5 days (D^−0.86) to ~100 days (D^−1.6) | — |
| 16 | 8 | 12 870 | ~2 years to ~100 years | — |
| 18 | 9 | 48 620 | — | 38 GB per matrix |

**The full class gives no advantage.** Resolving eigenvalues separated by a gap Δ requires a quantum evolution time T ≳ 1/Δ ∝ D^0.86, i.e., exponential in N, and the output itself is exponentially large (a permutation of D elements). The hardness is on both sides.

**Coarse functions** (the cycle of a few edge eigenvalues, e.g., the least damped ones, with an O(1) gap) have a polynomial-size output. Classically they are computed by shift-invert Arnoldi with memory of about 30·16·D bytes, feasible up to N≈30 (D≈1.6·10⁸) with 94 GB. Tensor networks may reach further in 1D, less certainly in 2D (heavy-hex).

**Main obstacle on the quantum side: damping.** In the cascade a one-way coupling requires damping of the same order (g). The coherence of the k sector with the vacuum (measured by the first-moment readout; jumps do not affect it, since L|0⟩=0) therefore decays as e^{−k g T}, and the number of shots grows as e^{2kgT}/ε². Example: k=15 and gT=3 give e^{90}. The window for an advantage at k ~ N/2 does not open unless the damping is compensated by gain, either parametric (Wanjura et al. 2020) or by a faithful block encoding on an error-corrected computer. Amplitude amplification reduces this cost only to its square root, which still grows exponentially in k.

**Circuit size** at N≈35: about 10 CZ per link per step, about 350 CZ per step, and about 6·10³ CZ for 15–20 steps. This requires a CZ error ≲ 10⁻⁴ (Heron has about 1.5·10⁻³).

**Figure:** `fig_advantage.py` reads `data/*.json` and writes `fig_si_advantage.pdf` (Fig. S6 of the Supplementary Information, Section S12).
