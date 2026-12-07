#!/usr/bin/env python3
"""Run 2 (04.10.2026, new qubits) + combined analysis with run 1. Compute-if-missing -> figures/data/run2.json."""
import os, sys, json, collections
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'   # LAPACK results independent of core count
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); os.environ['SPARK_BACKEND'] = 'clean'; sys.path.insert(0, HERE)
import run_spark_v5 as R
from scipy.linalg import expm
OUT = os.path.join(ROOT, 'figures', 'data', 'run2.json')
if os.path.exists(OUT) and '--force' not in sys.argv: print('cache present'); sys.exit()
KEYS = list(R.tomo_circuits('target', 0.5).keys()); rng = np.random.default_rng(16180); TH = np.array(R.THETAS)
def load(dirn, metaf, pref):
    meta = json.load(open(os.path.join(ROOT, dirn, metaf))); cnt = {}
    for j in (0, 1):
        for pi, kd in json.load(open(os.path.join(ROOT, dirn, f'{pref}{j}.json'))).items(): cnt.setdefault(pi, {}).update(kd)
    return meta['asg'], cnt
asg1, cnt1 = load('data', 'aachen_meta.json', 'aachen_counts_job'); asg2, cnt2 = load('data2', 'meta.json', 'counts_job')
def patch(cnt, pi): return [{k: cnt[str(pi)][k][n] for k in KEYS} for n in range(19)]
def pooled(plist):
    out = []
    for n in range(19):
        d = {}
        for k in KEYS:
            a = collections.Counter()
            for pcs in plist: a.update(pcs[n][k])
            d[k] = dict(a)
        out.append(d)
    return out
def anc4(cnt, pi):
    m = []
    for k in ('00X', '11X', '22X', '01Y'):
        for n in (0, 5, 10, 15):
            c = cnt[str(pi)][k][n]; t = sum(c.values()); m.append(sum(v for b, v in c.items() if b[::-1][4] == '1') / t)
    return float(np.mean(m))
def boot(pcs, dt, nb, want):
    pre = []
    for pc in pcs:
        d = {}
        for key in pc:
            bits = sorted(pc[key].keys()); p = np.array([pc[key][b] for b in bits], float); d[key] = (bits, p / p.sum(), int(p.sum()))
        pre.append(d)
    t = collections.Counter(); per = collections.Counter()
    for _ in range(nb):
        bc = [{k: dict(zip(b, rng.multinomial(n, p))) for k, (b, p, n) in sorted(d.items())} for d in pre]
        try:
            pm = R.track_braid([R.reconstruct_M(x, 5, dt) for x in bc])[1]; t[R.cycle_type(pm)] += 1; per[str(pm)] += 1
        except Exception: t['failed'] += 1
    return {k: v / nb for k, v in t.items()}, {k: v / nb for k, v in per.items()}
def scale(pcs, dt, kind):
    Mi = [R.ideal_drift(t, kind) for t in TH]; s = []
    for pc, m in zip(pcs, Mi):
        a = np.zeros((3, 3), complex)
        for k in range(3):
            for i in range(3): a[i, k] = R._sigma_cond(pc[f'{k}{i}X'], i, 5) + 1j * R._sigma_cond(pc[f'{k}{i}Y'], i, 5)
        b = expm(m * dt); s.append(np.real(np.vdot(b, a)) / np.real(np.vdot(b, b)))
    return float(np.mean(s))
res = dict(run2=[]); kind_of = {'T05': ('target', 0.5, '3-cycle'), 'C05': ('control', 0.5, 'identity'), 'T015': ('target', 0.15, '3-cycle')}
for pi, (name, kind, dt, r, S) in enumerate(asg2):
    pcs = patch(cnt2, pi); t, per = boot(pcs, dt, 200, kind_of[name][2]); a4 = anc4(cnt2, pi)
    tp = max(t, key=t.get)
    res['run2'].append(dict(patch=pi, cfg=name, qubits=S, anc4=a4, scale=scale(pcs, dt, kind), P=t.get(kind_of[name][2], 0.0), top=tp, types=t))
    print(res['run2'][-1], flush=True)
bad2 = [x['patch'] for x in res['run2'] if x['anc4'] > 0.5]; res['fault2'] = bad2
NB = 3000
for name in ('T05', 'C05', 'T015'):
    kind, dt, want = kind_of[name]
    p2 = [i for i, a in enumerate(asg2) if a[0] == name]; g2 = [i for i in p2 if i not in bad2]
    r = dict(n_all=len(p2), n_good=len(g2))
    r['run2_all'], r['run2_all_perm'] = boot(pooled([patch(cnt2, i) for i in p2]), dt, NB, want)
    if g2 != p2 and g2: r['run2_good'], _ = boot(pooled([patch(cnt2, i) for i in g2]), dt, NB, want)
    if name == 'C05':   # combined with run 1 (fault-free copies of run 1 by the same criterion)
        p1 = [i for i, a in enumerate(asg1) if a[0] == name]; g1 = [i for i in p1 if anc4(cnt1, i) <= 0.5]
        allp = [patch(cnt1, i) for i in p1] + [patch(cnt2, i) for i in p2]; goodp = [patch(cnt1, i) for i in g1] + [patch(cnt2, i) for i in g2]
        r['n1_all'], r['n1_good'] = len(p1), len(g1)
        r['comb_all'], _ = boot(pooled(allp), dt, NB, want); r['comb_good'], _ = boot(pooled(goodp), dt, NB, want)
    res[name] = r; print(name, r, flush=True)
json.dump(res, open(OUT, 'w'), indent=1, default=str)
