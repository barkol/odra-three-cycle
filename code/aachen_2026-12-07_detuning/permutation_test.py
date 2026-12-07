"""Permutation test for the t = 0.5 point (7 December 2026), Supplementary Section S16.
Statistic S(order) = bootstrap frequency of the three-cycle (B resamples) when the eigenvalues are tracked in a FIXED order of the
phases. Null distribution: S for K random orders of the same phases (same counts, same number of resamples).
p = (1 + #{S_null >= S_measured}) / (K + 1). Groups: pooled counts of the three t = 0.5 copies and each copy separately.
Incremental and resumable: one JSON line per (group, order) in permutation_test.jsonl; summary in permutation_test.json.
Seeds are explicit. About 30 min on 24 cores."""
import os, sys, json, numpy as np
os.environ.setdefault("SPARK_BACKEND", "clean")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "..", "manuscript", "code"))   # iqm_spark_circuit
import aachen_mux3 as A
from multiprocessing import Pool
R = A.R; OUT = os.path.join(HERE, '..', 'run_artifacts', 'hardware_IBM_aachen_2026-12-07')
meta = json.load(open(f'{OUT}/meta.json')); asg = meta['asg']; NTH = len(meta['thetas'])
K, B, DT = 1000, 200, 0.5
LOG = os.path.join(HERE, 'permutation_test.jsonl')
cnt = {}
for j in (0, 1):
    for pi, kd in json.load(open(f'{OUT}/counts_job{j}.json')).items():
        for key, lst in kd.items(): cnt.setdefault(pi, {}).setdefault(key, lst)
def data_of(pi): return {str(n): {key: cnt[str(pi)][key][n] for key in cnt[str(pi)]} for n in range(NTH)}
H = [pi for pi, a in enumerate(asg) if a[0] == 'H05']
GROUPS = {'pooled': A.pool_counts([data_of(pi) for pi in H])}
for i, pi in enumerate(H): GROUPS[f'copy{i + 1}'] = data_of(pi)
GIDX = {g: i for i, g in enumerate(GROUPS)}
def S(args):
    g, k = args
    d = GROUPS[g]; rng = np.random.default_rng(1000003 * (GIDX[g] + 1) + k)
    order = list(range(NTH)) if k == 0 else list(rng.permutation(NTH))     # k = 0: measured order
    R.NBOOT = B; r = R.bootstrap([d[str(n)] for n in order], R.NQ, DT, rng)
    return dict(group=g, k=k, order=[int(x) for x in order], s=r.get('3-cycle', 0.0), failed=r.get('failed', 0.0))
def summary():
    rows = [json.loads(l) for l in open(LOG)]; res = {}
    for g in GROUPS:
        s0 = [x['s'] for x in rows if x['group'] == g and x['k'] == 0][0]
        nul = np.array([x['s'] for x in rows if x['group'] == g and x['k'] > 0])
        res[g] = dict(S0=s0, K=int(len(nul)), B=B, p=float((1 + (nul >= s0).sum()) / (len(nul) + 1)), null_mean=float(nul.mean()),
                      null_q95=float(np.quantile(nul, 0.95)), null_max=float(nul.max()), frac_null_3cycle_majority=float((nul > 0.5).mean()))
    json.dump(res, open(os.path.join(HERE, 'permutation_test.json'), 'w'), indent=1); return res
if __name__ == '__main__':
    if '--check' in sys.argv:   # recompute a few entries and compare with permutation_test.jsonl
        rows = {(x['group'], x['k']): x for x in map(json.loads, open(LOG))}
        for gk in [('pooled', 0), ('pooled', 1), ('copy3', 0), ('copy3', 500)]:
            x = S(gk); print(gk, x['s'], rows[gk]['s'], 'OK' if x['s'] == rows[gk]['s'] else 'DIFFERENT')
        sys.exit()
    done = set()
    if os.path.exists(LOG):
        for line in open(LOG):
            try: x = json.loads(line); done.add((x['group'], x['k']))
            except Exception: pass
    todo = [(g, k) for g in GROUPS for k in range(K + 1) if (g, k) not in done]
    print(f'to compute {len(todo)}, done {len(done)}', flush=True)
    if todo:
        with Pool(min(24, os.cpu_count())) as P, open(LOG, 'a') as f:
            for n, x in enumerate(P.imap_unordered(S, todo, chunksize=4)):
                f.write(json.dumps(x) + '\n')
                if n % 25 == 0: f.flush()
    print(json.dumps(summary(), indent=1))
