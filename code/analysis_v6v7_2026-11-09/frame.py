#!/usr/bin/env python3
"""Test of the theta frame (post hoc, 09.11.2026). Requires qiskit (see README). No bootstrap, runs in seconds.
For each v6/v7 block: (1) phase of the measured element M[2,0] (swept link 0->2) versus theta: slope of the fit
after phase unwrapping (ideal: 1), (2) dependence of the mode frequency shift (Im diag M - Im diag M_ref) on theta: amplitude
of the first harmonic and spread, (3) the same for the modulus |M[2,0]|. Writes data/frame.json. Numbers from log(A) use the principal
branch of the logarithm, so we also report |arg mu| (mu = eigenvalues of A) closest to pi, i.e. the distance from the branch cut."""
import os, sys, json, numpy as np
from scipy.linalg import logm
TU = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
g = {"__file__": f"{TU}/compute.py", "__name__": "frame"}
exec(open(f"{TU}/compute.py").read().split("# consistency check")[0], g)
V6, V7, TH, DT, step_map_v6, DANE = g["V6"], g["V7"], np.array(g["TH"]), g["DT"], g["step_map_v6"], g["DANE"]
c6 = json.load(open(f"{DANE}/spark_v6_ckpt.json")); c7 = json.load(open(f"{DANE}/spark_v7_ckpt.json"))
B = []
for kind in ("target", "control"):
    for dd in ("on", "off"):
        B.append((f"v6:{kind}:dd={dd}", c6[f"{kind}:dt=0.5:dd={dd}"], lambda t, k=kind: step_map_v6(k, t)))
for b in (1.4, 0.2):
    for dd in ("on", "off"):
        B.append((f"v7:b={b}:dd={dd}", c7[f"net:b={b}:dt=0.5:dd={dd}"], lambda t, bb=b: V7.step_map(bb, t, DT)))
out = {}
for tag, ck, ref in B:
    A = [V7.measured_A(ck[str(n)]) for n in range(len(TH))]; Ms = [logm(a) / DT for a in A]
    Tr = [ref(t) for t in TH]; Mr = [logm(t) / DT for t in Tr]
    # (1) phase of the swept element, directly from A (no logarithm) and from M
    ph_A = np.unwrap([np.angle(a[2, 0]) for a in A]); ph_Ar = np.unwrap([np.angle(t[2, 0]) for t in Tr])
    ph_M = np.unwrap([np.angle(m[2, 0]) for m in Ms]); ph_Mr = np.unwrap([np.angle(m[2, 0]) for m in Mr])
    sl = lambda y: float(np.polyfit(TH, y, 1)[0])
    # (2) mode frequency shift vs theta
    dIm = np.array([np.imag(np.diag(m) - np.diag(r)) for m, r in zip(Ms, Mr)])
    harm = [float(2 * abs(np.mean(dIm[:, k] * np.exp(-1j * TH)))) for k in range(3)]
    # distance from the branch cut: max |arg mu| over the phases
    mu_arg = [float(np.max(np.abs(np.angle(np.linalg.eigvals(a))))) for a in A]
    out[tag] = dict(phase_slope_A=sl(ph_A), phase_slope_A_ideal=sl(ph_Ar), phase_slope_M=sl(ph_M), phase_slope_M_ideal=sl(ph_Mr),
                    abs_A20_rel=float(np.mean([abs(a[2, 0]) / abs(t[2, 0]) for a, t in zip(A, Tr)])),
                    dIm_mean=dIm.mean(axis=0).tolist(), dIm_harm1=harm, dIm_spread=dIm.std(axis=0).tolist(),
                    max_arg_mu=max(mu_arg), phase_of_max_arg_mu=int(np.argmax(mu_arg)))
    o = out[tag]
    print(f"{tag:20s} slope arg A20 {o['phase_slope_A']:+.2f} (ideal {o['phase_slope_A_ideal']:+.2f}), arg M20 {o['phase_slope_M']:+.2f} "
          f"(ideal {o['phase_slope_M_ideal']:+.2f}), |A20|/ideal {o['abs_A20_rel']:.2f}; dIm mean {np.round(o['dIm_mean'],2)} "
          f"harm1 {np.round(harm,2)} spread {np.round(o['dIm_spread'],2)}; max|arg mu| {o['max_arg_mu']:.2f} (pi=3.14) at phase {o['phase_of_max_arg_mu']}")
json.dump(out, open(f"{TU}/data/frame.json", "w"), indent=1)

# (4) Fourier components of the elements A[j,i](theta), n = -2..2: robust to noise (no phase unwrapping). For each element we report
# the weight |c_n|^2 / sum |c|^2 for n=+1 (winding with theta) in the data and in the ideal circuit.
four = {}
for tag, ck, ref in B:
    A = np.array([V7.measured_A(ck[str(n)]) for n in range(len(TH))]); Tr = np.array([ref(t) for t in TH])
    F = lambda X, n: np.mean(X * np.exp(-1j * n * TH)[:, None, None], axis=0)
    Cm = {n: F(A, n) for n in range(-2, 3)}; Cr = {n: F(Tr, n) for n in range(-2, 3)}
    def udz(C, i, j, n=1):
        tot = sum(abs(C[m][i, j]) ** 2 for m in C); return float(abs(C[n][i, j]) ** 2 / tot)
    four[tag] = {f"A{i}{j}": dict(data=udz(Cm, i, j), ideal=udz(Cr, i, j), c1_data=float(abs(Cm[1][i, j])), c1_ideal=float(abs(Cr[1][i, j])))
                 for i in range(3) for j in range(3)}
    f = four[tag]
    print(f"{tag:20s} weight n=+1: " + "  ".join(f"A{i}{j} {f[f'A{i}{j}']['data']:.2f}/{f[f'A{i}{j}']['ideal']:.2f}" for i in range(3) for j in range(3)
                                              if f[f'A{i}{j}']['ideal'] > 0.2))
json.dump(dict(frame=out, fourier=four), open(f"{TU}/data/frame.json", "w"), indent=1)
