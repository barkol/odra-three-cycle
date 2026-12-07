#!/usr/bin/env python3
"""Device model of Odra (Supplementary Section S15): does the fitted model explain the reconstruction error?
Compares, for target and control at dt = 0.5 without DD (repeat of 8 November 2026):
  data - measured counts, fit - fitted device model (exact probabilities), nozz - same model with ZZ = 0 and detunings = 0.
Quantities: per-mode amplitude scale (rows of the one-step map), relative traceless error, eigenvalue displacement vs ideal,
point class, shuffled-phase null (fraction of 3-cycles over 2000 random phase orders), mode frequency shifts.
The fit itself (device_model/fit_zz_reset.py, GPU recommended) is stored in data_processed/device_model_fit.json.
Compute-if-missing -> figures/data/device_model.json (use --force to recompute)."""
import os, sys, json, numpy as np
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..'))
OUTF = os.path.join(ROOT, 'figures', 'data', 'device_model.json'); os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF) and '--force' not in sys.argv:
    print(open(OUTF).read()); sys.exit()
sys.path.insert(0, os.path.join(HERE, 'device_model'))
import odra_model as M, fast_sim_qutrit as S3, likelihood as W
R = M.R
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment
TH = np.array(R.THETAS); NPH = len(TH)
FIT = json.load(open(os.path.join(ROOT, 'data_processed', 'device_model_fit.json')))
zeta = list(FIT['zeta_kHz'].values()); delta = FIT['delta_kHz']; kappa = FIT['kappa']
U3 = S3.Uklad(qutrits={4, 1})
NSHOT = 10 ** 6

def model_pcs(kind, zz, dl):
    P = S3.probs3(U3, {kind: W.TQ[kind]}, [(kind, 'off')], kappa, list(zz) + list(dl), 0.0, TH)
    pcs = []
    for i in range(NPH):
        d = {}
        for key, qc in W.TQ[kind].items():
            p = np.clip(P[(kind, 'off', i, key)], 0, None); n = qc.num_clbits
            d[key] = {format(x, f'0{n}b'): float(v * NSHOT) for x, v in enumerate(p) if v > 0}
        pcs.append(d)
    return pcs
def data_pcs(kind):
    e = W.D[f'{kind}:dt=0.5:dd=off']; return [e[str(i)] for i in range(NPH)]

def nq_of(pcs): return len(next(iter(pcs[0]['00X'])).replace(' ', ''))
def A_of(pc, nq):
    a = np.zeros((3, 3), complex)
    for k in range(3):
        for i in range(3):
            a[i, k] = R._sigma_cond(pc[f'{k}{i}X'], i, nq) + 1j * R._sigma_cond(pc[f'{k}{i}Y'], i, nq)
    return a
def ls(a, b): return float(np.real(np.vdot(b, a)) / np.real(np.vdot(b, b)))

def analyse(pcs, kind, dt=0.5, nshuf=2000, seed=1):
    nq = nq_of(pcs); A = np.array([A_of(pc, nq) for pc in pcs]); Ms = [R.reconstruct_M(pc, nq, dt) for pc in pcs]
    Mi = [R.ideal_drift(t, kind) for t in TH]; Ai = np.array([expm(m * dt) for m in Mi])
    s_row = [ls(A[:, i, :], Ai[:, i, :]) for i in range(3)]
    fro, disp, freq = [], [], []
    for m, mi in zip(Ms, Mi):
        a = m - np.trace(m) / 3 * np.eye(3); b = mi - np.trace(mi) / 3 * np.eye(3)
        fro.append(np.linalg.norm(a - b) / np.linalg.norm(b))
        la, lb = np.linalg.eigvals(a), np.linalg.eigvals(b); r, c = linear_sum_assignment(np.abs(la[:, None] - lb[None, :]))
        disp.append(np.abs(la[r] - lb[c]).max())
        freq.append(np.diag(m - np.trace(m) / 3 * np.eye(3)).imag - np.diag(b).imag)   # mode frequency shifts (diag, traceless)
    _, perm = R.track_braid(Ms)
    rng = np.random.default_rng(seed); n3 = 0
    for _ in range(nshuf):
        o = rng.permutation(NPH)
        try:
            _, pm = R.track_braid([Ms[j] for j in o]); n3 += R.cycle_type(pm) == '3-cycle'
        except Exception: pass
    return dict(s_all=ls(A, Ai), s_row=s_row, rel_fro=float(np.mean(fro)), eig_disp_mean=float(np.mean(disp)), eig_disp_max=float(np.max(disp)),
                perm=list(map(int, perm)), cls=R.cycle_type(perm), shuffled_3cycle=n3 / nshuf,
                mode_freq_shift_mean=np.mean(freq, axis=0).tolist())

out = dict(fit=FIT)
for kind in ('target', 'control'):
    out[f'data/{kind}'] = analyse(data_pcs(kind), kind)
    out[f'fit/{kind}'] = analyse(model_pcs(kind, zeta, delta), kind)
    out[f'nozz/{kind}'] = analyse(model_pcs(kind, [0] * 4, [0] * 5), kind)
    for src in ('data', 'fit', 'nozz'):
        v = out[f'{src}/{kind}']
        print(f"{kind:8s} {src:5s} s={v['s_all']:.3f} rows {np.round(v['s_row'],3)} relF={v['rel_fro']:.2f} "
              f"disp {v['eig_disp_mean']:.2f}/{v['eig_disp_max']:.2f} class {v['cls']} {v['perm']} null3={v['shuffled_3cycle']:.2f} "
              f"freq {np.round(v['mode_freq_shift_mean'],2)}", flush=True)
json.dump(out, open(OUTF, 'w'), indent=1)
print('saved', OUTF)
