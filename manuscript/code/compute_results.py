#!/usr/bin/env python3
"""Compute-if-missing: all numbers/arrays behind Figs 2-4 and the result tables -> figures/data/results.npz (+ results.json).
Plotting scripts only load these files. Odra v4/v5 (PWr) and Aachen multiplexed data are read from ../data."""
import os, sys, json, collections, zlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'   # LAPACK results independent of core count
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
os.environ['SPARK_BACKEND'] = 'clean'; sys.path.insert(0, HERE)
import run_spark_v5 as R
from scipy.linalg import expm
OUT = os.path.join(ROOT, 'figures', 'data'); os.makedirs(OUT, exist_ok=True)
if os.path.exists(os.path.join(OUT, 'results.json')) and '--force' not in sys.argv:
    print('cache present'); sys.exit()
NQ = 5; TH = np.array(R.THETAS); KEYS = list(R.tomo_circuits('target', 0.5).keys())
NB = 500; SEED = 20261004
def rng_for(tag):   # one independent stream per analysed block: results do not depend on the order of blocks
    return np.random.default_rng([SEED, zlib.crc32(tag.encode())])

def sigma_stats(counts):   # acceptance of post-selection for X settings
    pass
def phases_of(entry): return [entry[str(n)] for n in range(19)]
def nq_of(pcs): return len(next(iter(pcs[0]['00X'])).replace(' ', ''))
def Ms_of(pcs, dt): return [R.reconstruct_M(pc, nq_of(pcs), dt) for pc in pcs]
def boot_counts(pcs):
    pre = []
    for pc in pcs:
        d = {}
        for key in pc:
            bits = sorted(pc[key].keys()); p = np.array([pc[key][b] for b in bits], float); d[key] = (bits, p / p.sum(), int(p.sum()))
        pre.append(d)
    return pre
def boot_once(pre, rng):
    return [{k: dict(zip(b, rng.multinomial(n, p))) for k, (b, p, n) in sorted(d.items())} for d in pre]
def sorted_tracks(traj_ref, traj):
    """align bootstrap trajectory labels to the reference at phase 0 by assignment"""
    from scipy.optimize import linear_sum_assignment
    _, c = linear_sum_assignment(np.abs(traj_ref[0][:, None] - traj[0][None, :]))
    return traj[:, c]
def analyse(pcs, dt, kind, want, nb=NB, tag=''):
    rng = rng_for(tag)
    Ms = Ms_of(pcs, dt); traj, perm = R.track_braid(Ms); pre = boot_counts(pcs)
    types = collections.Counter(); perms = collections.Counter(); trajs = []
    for _ in range(nb):
        bc = boot_once(pre, rng)
        try:
            tj, pm = R.track_braid(Ms_of(bc, dt)); types[R.cycle_type(pm)] += 1; perms[pm] += 1; trajs.append(sorted_tracks(traj, tj))
        except Exception: types['failed'] += 1
    trajs = np.array(trajs)
    lo = np.percentile(-trajs.imag, 16, axis=0); hi = np.percentile(-trajs.imag, 84, axis=0)
    Mi = [R.ideal_drift(t, kind) for t in TH]
    # ideal trajectory
    tji, pmi = R.track_braid(Mi)
    # amplitude scale, uniform shift, residual after shift
    A = []; Ai = []
    for pc, M, m in zip(pcs, Ms, Mi):
        a = np.zeros((3, 3), complex)
        for k in range(3):
            for i in range(3):
                a[i, k] = R._sigma_cond(pc[f'{k}{i}X'], i, nq_of(pcs)) + 1j * R._sigma_cond(pc[f'{k}{i}Y'], i, nq_of(pcs))
        A.append(a); Ai.append(expm(m * dt))
    s = float(np.mean([np.real(np.vdot(b, a)) / np.real(np.vdot(b, b)) for a, b in zip(A, Ai)]))
    cosA = float(np.mean([abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b) for a, b in zip(A, Ai)]))
    sh = [np.trace(m) / 3 for m in Ms]; shi = [np.trace(m) / 3 for m in Mi]
    res = float(np.mean([np.linalg.norm((a - x * np.eye(3)) - (b - y * np.eye(3))) for a, x, b, y in zip(Ms, sh, Mi, shi)]))
    nrm = float(np.mean([np.linalg.norm(b - y * np.eye(3)) for b, y in zip(Mi, shi)]))
    lam = [np.sort(np.linalg.eigvals(m - x * np.eye(3)).imag) for m, x in zip(Ms, sh)]
    gap = float(min(np.abs(traj[:, a] - traj[:, b]).min() for a in range(3) for b in range(a + 1, 3)))
    acc = []
    for pc in pcs:
        for k in range(3):
            for i in range(3):
                c = pc[f'{k}{i}X']; t = sum(c.values()); acc.append(sum(v for bb, v in c.items() if all(bb[::-1][q] == '0' for q in range(nq_of(pcs)) if q != i)) / t)
    return dict(perm=perm, type=R.cycle_type(perm), types={k: v / nb for k, v in types.items()}, perms={str(k): v / nb for k, v in perms.items()},
                P_want=types[want] / nb, traj_re=traj.real, traj_im=traj.imag, lo=lo, hi=hi, ideal_im=tji.imag, ideal_perm=pmi,
                scale=s, cosA=cosA, shift=float(np.mean([x.real for x in sh])), resid=res, resid_rel=res / nrm, gap=gap, acc=float(np.mean(acc)), n_boot=nb)

res = {}; arrays = {}
def store(tag, r):
    for k in ('traj_re', 'traj_im', 'lo', 'hi', 'ideal_im'): arrays[f'{tag}/{k}'] = r.pop(k)
    res[tag] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()}
# ---------------- Odra v5 (29.09.2026), v4 (24.09.2026)
v5 = json.load(open(os.path.join(ROOT, 'data', 'odra_v5_ckpt.json')))
for tag, kind, dt in (('target:dt=0.5', 'target', 0.5), ('control:dt=0.5', 'control', 0.5), ('target:dt=0.15', 'target', 0.15)):
    store('odra_v5/' + tag, analyse(phases_of(v5[tag]), dt, kind, '3-cycle' if kind == 'target' else 'identity', tag='odra_v5/' + tag))
v4 = json.load(open(os.path.join(ROOT, 'data', 'odra_v4_ckpt.json')))
for tag, kind in (('target:onereset', 'target'), ('control:onereset', 'control'), ('target:reset', 'target')):
    store('odra_v4/' + tag, analyse(phases_of(v4[tag]), 0.15, kind, '3-cycle' if kind == 'target' else 'identity', nb=200, tag='odra_v4/' + tag))
# ---------------- Aachen (03.10.2026)
meta = json.load(open(os.path.join(ROOT, 'data', 'aachen_meta.json'))); asg = meta['asg']
cnt = {}
for j in (0, 1):
    for pi, kd in json.load(open(os.path.join(ROOT, 'data', f'aachen_counts_job{j}.json'))).items(): cnt.setdefault(pi, {}).update(kd)
def patch_pcs(pi): return [{k: cnt[str(pi)][k][n] for k in KEYS} for n in range(19)]
def pooled(pcs_list):
    out = []
    for n in range(19):
        d = {}
        for k in KEYS:
            acc = collections.Counter()
            for pcs in pcs_list: acc.update(pcs[n][k])
            d[k] = dict(acc)
        out.append(d)
    return out
aach = {}
for name, kind, dt in (('T05', 'target', 0.5), ('C05', 'control', 0.5), ('T015', 'target', 0.15), ('T030', 'target', 0.30)):
    pis = [i for i, a in enumerate(asg) if a[0] == name]; want = '3-cycle' if kind == 'target' else 'identity'
    singles = []
    for pi in pis:
        r = analyse(patch_pcs(pi), dt, kind, want, nb=200, tag=f'aachen/{name}/patch{pi}')
        singles.append(dict(patch=pi, qubits=asg[pi][4], type=r['type'], perm=r['perm'], P=r['P_want'], scale=r['scale'], acc=r['acc'], resid_rel=r['resid_rel']))
    store(f'aachen/{name}', analyse(pooled([patch_pcs(pi) for pi in pis]), dt, kind, want, nb=500, tag=f'aachen/{name}'))
    res[f'aachen/{name}']['singles'] = singles; res[f'aachen/{name}']['dt'] = dt; res[f'aachen/{name}']['replicas'] = len(pis)
import scipy; res['meta'] = dict(shots_aachen=meta['shots'], n_phases=19, thetas=[float(t) for t in TH], seed=SEED, n_threads=1, numpy=np.__version__, scipy=scipy.__version__)
json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'), indent=1, default=str)
np.savez_compressed(os.path.join(OUT, 'results.npz'), **arrays)
print('saved', len(res), 'entries;', len(arrays), 'arrays')
