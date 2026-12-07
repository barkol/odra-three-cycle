"""Analysis of the t = 0.5 point (07.12.2026): class and bootstrap (500) per copy and pooled, shuffled-phase null (500 phase shuffles),
eigenvalue displacement relative to the ideal generator and half of the gap. Output: result_recomputed.json (compare with result.json)."""
import os, sys, json, numpy as np
os.environ.setdefault("SPARK_BACKEND", "clean"); os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "manuscript", "code"))   # iqm_spark_circuit
import aachen_mux3 as A
from scipy.optimize import linear_sum_assignment
R = A.R; HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'run_artifacts', 'hardware_IBM_aachen_2026-12-07')
meta = json.load(open(f'{OUT}/meta.json')); asg = meta['asg']; NTH = len(meta['thetas'])
cnt = {}
for j in (0, 1):
    for pi, kd in json.load(open(f'{OUT}/counts_job{j}.json')).items():
        for key, lst in kd.items(): cnt.setdefault(pi, {}).setdefault(key, lst)
def data_of(pi): return {str(n): {key: cnt[str(pi)][key][n] for key in cnt[str(pi)]} for n in range(NTH)}
WANT = {'half': '3-cycle', 'target': '3-cycle', 'control': 'identity'}
def gap(M):
    e = np.linalg.eigvals(M); return min(abs(e[i] - e[j]) for i in range(3) for j in range(i + 1, 3))
def disp(data, kind, dt):
    out = []; hg = []
    for n, th in enumerate(meta['thetas']):
        m = R.reconstruct_M(data[str(n)], R.NQ, dt); mi = R.ideal_drift(th, kind)
        a = np.linalg.eigvals(m - np.trace(m) / 3 * np.eye(3)); b = np.linalg.eigvals(mi - np.trace(mi) / 3 * np.eye(3))
        r, c = linear_sum_assignment(np.abs(a[:, None] - b[None, :])); out.append(np.abs(a[r] - b[c]).max()); hg.append(gap(mi) / 2)
    return float(np.mean(out)), float(np.max(out)), float(min(hg))
res = {}
groups = {}
for pi, (nm, kind, dt, r, S) in enumerate(asg): groups.setdefault(nm, []).append(pi)
for nm, pis in groups.items():
    kind, dt = asg[pis[0]][1], asg[pis[0]][2]; want = WANT[kind]
    rows = []
    for i, pi in enumerate(pis):
        d = data_of(pi); x = A.analyse_data(d, dt, 500, 10 + pi)
        R.NBOOT = 500; nul = R.bootstrap([d[str(n)] for n in range(NTH)], R.NQ, dt, np.random.default_rng(50 + pi), shuffle=True)
        rows.append(dict(qubits=asg[pi][4], perm=list(x['perm']), cls=x['type'], boot=x['boot'].get(want, 0.0), null3=nul.get('3-cycle', 0.0), disp=disp(d, kind, dt)))
    pc = A.pool_counts([data_of(pi) for pi in pis]); x = A.analyse_data(pc, dt, 500, 7)
    R.NBOOT = 500; nul = R.bootstrap([pc[str(n)] for n in range(NTH)], R.NQ, dt, np.random.default_rng(77), shuffle=True)
    res[nm] = dict(kind=kind, want=want, single=rows, pooled=dict(perm=list(x['perm']), cls=x['type'], boot=x['boot'].get(want, 0.0), null3=nul.get('3-cycle', 0.0), disp=disp(pc, kind, dt)))
    print(nm, 'pooled', res[nm]['pooled'], flush=True)
    for rw in rows: print('   ', rw, flush=True)
json.dump(res, open(os.path.join(HERE, 'result_recomputed.json'), 'w'), indent=1)
