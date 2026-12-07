#!/usr/bin/env python3
"""Exact-permutation bootstrap (2000 resamples) for Odra v5 target/control dt=0.5. Compute-if-missing -> figures/data/exact_perm.json."""
import os, sys, json, collections
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'   # LAPACK results independent of core count
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); os.environ['SPARK_BACKEND'] = 'clean'; sys.path.insert(0, HERE)
import run_spark_v5 as R
OUT = os.path.join(ROOT, 'figures', 'data', 'exact_perm.json')
if os.path.exists(OUT) and '--force' not in sys.argv: print('cache present'); sys.exit()
ck = json.load(open(os.path.join(ROOT, 'data', 'odra_v5_ckpt.json'))); rng = np.random.default_rng(12345); res = {}
for tag, dt, nb in (('target:dt=0.5', 0.5, 2000), ('control:dt=0.5', 0.5, 2000)):
    pcs = [ck[tag][str(n)] for n in range(19)]; pre = []
    for pc in pcs:
        d = {}
        for key in pc:
            bits = sorted(pc[key].keys()); p = np.array([pc[key][b] for b in bits], float); d[key] = (bits, p / p.sum(), int(p.sum()))
        pre.append(d)
    c = collections.Counter()
    for _ in range(nb):
        Ms = [R.reconstruct_M({k: dict(zip(b, rng.multinomial(n, p))) for k, (b, p, n) in sorted(d.items())}, 5, dt) for d in pre]
        c[str(R.track_braid(Ms)[1])] += 1
    res[tag] = dict(n=nb, perms=dict(c))
json.dump(res, open(OUT, 'w'), indent=1); print(res)
