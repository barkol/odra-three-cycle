#!/usr/bin/env python3
"""Sensitivity of the Aachen pooled results: (a) all replicas (registered analysis), (b) excluding two fault patches (ancilla stuck near 1).
Compute-if-missing -> figures/data/sensitivity.json (3000 bootstrap replicates)."""
import os, sys, json, collections
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'   # LAPACK results independent of core count
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); os.environ['SPARK_BACKEND'] = 'clean'; sys.path.insert(0, HERE)
import run_spark_v5 as R
OUT = os.path.join(ROOT, 'figures', 'data', 'sensitivity.json')
if os.path.exists(OUT) and '--force' not in sys.argv: print('cache present'); sys.exit()
KEYS = list(R.tomo_circuits('target', 0.5).keys()); rng = np.random.default_rng(31415)
meta = json.load(open(os.path.join(ROOT, 'data', 'aachen_meta.json'))); asg = meta['asg']; cnt = {}
for j in (0, 1):
    for pi, kd in json.load(open(os.path.join(ROOT, 'data', f'aachen_counts_job{j}.json'))).items(): cnt.setdefault(pi, {}).update(kd)
def patch(pi): return [{k: cnt[str(pi)][k][n] for k in KEYS} for n in range(19)]
def pooled(pis):
    out = []
    for n in range(19):
        d = {}
        for k in KEYS:
            a = collections.Counter()
            for pi in pis: a.update(patch(pi)[n][k])
            d[k] = dict(a)
        out.append(d)
    return out
def anc4_marginal(pi):
    m = []; 
    for k in ('00X', '11X', '22X', '01Y'):
        for n in (0, 5, 10, 15):
            c = cnt[str(pi)][k][n]; t = sum(c.values()); m.append(sum(v for b, v in c.items() if b[::-1][4] == '1') / t)
    return float(np.mean(m))
def boot(pcs, dt, nb):
    pre = []
    for pc in pcs:
        d = {}
        for key in pc:
            bits = sorted(pc[key].keys()); p = np.array([pc[key][b] for b in bits], float); d[key] = (bits, p / p.sum(), int(p.sum()))
        pre.append(d)
    t = collections.Counter()
    for _ in range(nb):
        bc = [{k: dict(zip(b, rng.multinomial(n, p))) for k, (b, p, n) in sorted(d.items())} for d in pre]
        try: t[R.cycle_type(R.track_braid([R.reconstruct_M(x, 5, dt) for x in bc])[1])] += 1
        except Exception: t['failed'] += 1
    return {k: v / nb for k, v in t.items()}
anc = {pi: anc4_marginal(pi) for pi in range(len(asg))}
bad = [pi for pi, v in anc.items() if v > 0.5]
res = dict(anc4_marginal=anc, fault_patches=bad, fault_phys_ancilla4={pi: asg[pi][4][4] for pi in bad})
NB = 3000
for name, kind, dt in (('T05', 'target', 0.5), ('C05', 'control', 0.5), ('T015', 'target', 0.15), ('T030', 'target', 0.3)):
    pis = [i for i, a in enumerate(asg) if a[0] == name]; good = [i for i in pis if i not in bad]
    r = dict(all_patches=pis, good_patches=good, boot_all=boot(pooled(pis), dt, NB))
    if good != pis and good: r['boot_good'] = boot(pooled(good), dt, NB)
    res[name] = r; print(name, r, flush=True)
json.dump(res, open(OUT, 'w'), indent=1, default=str)
