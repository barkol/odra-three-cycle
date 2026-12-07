#!/usr/bin/env python3
"""Compute-if-missing: structure of the reconstruction error behind the robustness discussion.
For each block (Odra v5 target/control dt=0.5, Aachen run-1 pooled target/control dt=0.5) and each of the 19 phases:
  - amplitude scale fitted separately for every row i (readout mode) and every column k (prepared mode) of the one-step map A,
  - traceless generator error dM = (M - tr M/3) - (M_ideal - tr M_ideal/3): Frobenius and spectral norm, share of the diagonal,
    share on the elements that are nonzero in the ideal generator,
  - eigenvalue displacement of the traceless generator from the ideal one (optimal matching) against half the ideal gap.
Writes figures/data/error_structure.json. Point estimates from the measured counts (no bootstrap)."""
import os, sys, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
os.environ['SPARK_BACKEND'] = 'clean'; sys.path.insert(0, HERE)
import run_spark_v5 as R
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment
OUT = os.path.join(ROOT, 'figures', 'data'); os.makedirs(OUT, exist_ok=True)
FN = os.path.join(OUT, 'error_structure.json')
if os.path.exists(FN) and '--force' not in sys.argv:
    print('cache present'); sys.exit()
TH = np.array(R.THETAS); KEYS = list(R.tomo_circuits('target', 0.5).keys())

def nq_of(pcs): return len(next(iter(pcs[0]['00X'])).replace(' ', ''))
def A_of(pc, nq):
    a = np.zeros((3, 3), complex)
    for k in range(3):
        for i in range(3):
            a[i, k] = R._sigma_cond(pc[f'{k}{i}X'], i, nq) + 1j * R._sigma_cond(pc[f'{k}{i}Y'], i, nq)
    return a
def ls_scale(a, b):   # least-squares real factor s with a ~ s b
    return float(np.real(np.vdot(b, a)) / np.real(np.vdot(b, b)))

def structure(pcs, dt, kind):
    nq = nq_of(pcs)
    A = [A_of(pc, nq) for pc in pcs]; Ms = [R.reconstruct_M(pc, nq, dt) for pc in pcs]
    Mi = [R.ideal_drift(t, kind) for t in TH]; Ai = [expm(m * dt) for m in Mi]
    Acat, Aicat = np.array(A), np.array(Ai)                       # (19, 3, 3)
    s_all = ls_scale(Acat, Aicat)
    s_row = [ls_scale(Acat[:, i, :], Aicat[:, i, :]) for i in range(3)]
    s_col = [ls_scale(Acat[:, :, k], Aicat[:, :, k]) for k in range(3)]
    fro, spec, dshare, supp_share, disp, halfgap = [], [], [], [], [], []
    for m, mi in zip(Ms, Mi):
        a = m - np.trace(m) / 3 * np.eye(3); b = mi - np.trace(mi) / 3 * np.eye(3); d = a - b
        f2 = np.linalg.norm(d) ** 2
        fro.append(np.sqrt(f2) / np.linalg.norm(b)); spec.append(np.linalg.norm(d, 2))
        dshare.append(float(np.sum(np.abs(np.diag(d)) ** 2) / f2))
        mask = (np.abs(b) > 1e-9) & ~np.eye(3, dtype=bool)
        supp_share.append(float(np.sum(np.abs(d[mask]) ** 2) / f2))
        la, lb = np.linalg.eigvals(a), np.linalg.eigvals(b)
        r, c = linear_sum_assignment(np.abs(la[:, None] - lb[None, :]))
        disp.append(float(np.abs(la[r] - lb[c]).max()))
        g = min(abs(lb[x] - lb[y]) for x in range(3) for y in range(x + 1, 3)); halfgap.append(g / 2)
    disp, halfgap = np.array(disp), np.array(halfgap)
    return dict(s_all=s_all, s_row=s_row, s_col=s_col,
                s_row_spread=float(max(s_row) / min(s_row)), s_col_spread=float(max(s_col) / min(s_col)),
                rel_fro_mean=float(np.mean(fro)), spec_mean=float(np.mean(spec)), spec_max=float(np.max(spec)),
                diag_share_mean=float(np.mean(dshare)), ideal_support_share_mean=float(np.mean(supp_share)),
                eig_disp_max=float(disp.max()), eig_disp_mean=float(disp.mean()),
                halfgap_min=float(halfgap.min()), disp_over_halfgap_max=float((disp / halfgap).max()))

res = {}
def phases_of(entry): return [entry[str(n)] for n in range(19)]
v5 = json.load(open(os.path.join(ROOT, 'data', 'odra_v5_ckpt.json')))
for tag, kind in (('target:dt=0.5', 'target'), ('control:dt=0.5', 'control')):
    res['odra_v5/' + tag] = structure(phases_of(v5[tag]), 0.5, kind)
meta = json.load(open(os.path.join(ROOT, 'data', 'aachen_meta.json'))); asg = meta['asg']
cnt = {}
for j in (0, 1):
    for pi, kd in json.load(open(os.path.join(ROOT, 'data', f'aachen_counts_job{j}.json'))).items(): cnt.setdefault(pi, {}).update(kd)
def patch_pcs(pi): return [{k: cnt[str(pi)][k][n] for k in KEYS} for n in range(19)]
def pooled(lst):
    import collections
    out = []
    for n in range(19):
        d = {}
        for k in KEYS:
            acc = collections.Counter()
            for pcs in lst: acc.update(pcs[n][k])
            d[k] = dict(acc)
        out.append(d)
    return out
for name, kind in (('T05', 'target'), ('C05', 'control')):
    pis = [i for i, a in enumerate(asg) if a[0] == name]
    res[f'aachen_run1_pooled/{name}'] = structure(pooled([patch_pcs(pi) for pi in pis]), 0.5, kind)
json.dump(res, open(FN, 'w'), indent=1)
for k, v in res.items():
    print(f"{k:26s} s={v['s_all']:.3f} rows {np.round(v['s_row'],3)} cols {np.round(v['s_col'],3)} | relF={v['rel_fro_mean']:.2f} "
          f"||dM||2={v['spec_mean']:.2f}/{v['spec_max']:.2f} diag={v['diag_share_mean']:.2f} supp={v['ideal_support_share_mean']:.2f} | "
          f"eig disp max {v['eig_disp_max']:.3f} mean {v['eig_disp_mean']:.3f} vs halfgap {v['halfgap_min']:.3f} (ratio max {v['disp_over_halfgap_max']:.2f})")
print('saved', FN)
