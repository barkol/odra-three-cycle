"""Supplementary Table S4: every copy on ibm_aachen (run 1, 3 Oct 2026; run 2, 4 Oct 2026; detuning point, 7 Dec 2026), without the
fault criterion. Per copy: configuration, physical qubits, probability that the second ancilla (logical qubit 4) reads 1 (mean over
16 settings and phases), amplitude scale s, class of the point estimate, and the bootstrap frequency P of the intended class of the
single copy, taken from the processed results behind the main text (manuscript/data_processed/results.json and run2.json) and from
result.json (7 Dec). Output: all_copies.json and table_S4.tex."""
import os, sys, json, numpy as np
os.environ.setdefault("SPARK_BACKEND", "clean")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MS = os.path.join(HERE, '..', '..', 'manuscript'); sys.path.append(os.path.join(MS, 'code'))
import aachen_mux3 as A
from scipy.linalg import expm
R = A.R; KEYS = list(R.tomo_circuits('target', 0.5).keys()); TH = np.array(R.THETAS)
KIND = {'target': '3-cycle', 'half': '3-cycle', 'control': 'identity'}
def load(metaf, pref):
    meta = json.load(open(metaf)); cnt = {}
    for j in (0, 1):
        for pi, kd in json.load(open(f'{pref}{j}.json')).items(): cnt.setdefault(pi, {}).update(kd)
    return meta['asg'], cnt
D7 = os.path.join(HERE, '..', 'run_artifacts', 'hardware_IBM_aachen_2026-12-07')
RUNS = {'run 1 (3 Oct)': load(f'{MS}/data/aachen_meta.json', f'{MS}/data/aachen_counts_job'),
        'run 2 (4 Oct)': load(f'{MS}/data2/meta.json', f'{MS}/data2/counts_job'),
        '7 Dec': load(f'{D7}/meta.json', f'{D7}/counts_job')}
res1 = json.load(open(f'{MS}/data_processed/results.json'))
P = {'run 1 (3 Oct)': {x['patch']: x['P'] for key in ('aachen/T05', 'aachen/C05', 'aachen/T015', 'aachen/T030') for x in res1[key]['singles']},
     'run 2 (4 Oct)': {x['patch']: x['P'] for x in json.load(open(f'{MS}/data_processed/run2.json'))['run2']}}
wh = json.load(open(os.path.join(HERE, 'result.json'))); it = {g: iter(v['single']) for g, v in wh.items()}
P['7 Dec'] = {pi: next(it[a[0]])['boot'] for pi, a in enumerate(RUNS['7 Dec'][0])}
def patch(cnt, pi): return [{k: cnt[str(pi)][k][n] for k in KEYS} for n in range(len(TH))]
def anc4(cnt, pi):
    m = []
    for k in ('00X', '11X', '22X', '01Y'):
        for n in (0, 5, 10, 15):
            c = cnt[str(pi)][k][n]; t = sum(c.values()); m.append(sum(v for b, v in c.items() if b[::-1][4] == '1') / t)
    return float(np.mean(m))
def scale(pcs, dt, kind):
    s = []
    for pc, th in zip(pcs, TH):
        a = np.zeros((3, 3), complex)
        for k in range(3):
            for i in range(3): a[i, k] = R._sigma_cond(pc[f'{k}{i}X'], i, 5) + 1j * R._sigma_cond(pc[f'{k}{i}Y'], i, 5)
        b = expm(R.ideal_drift(th, kind) * dt); s.append(np.real(np.vdot(b, a)) / np.real(np.vdot(b, b)))
    return float(np.mean(s))
NAME = {'target': 'target', 'control': 'control', 'half': '$t=0.5$'}
CLS = {'3-cycle': 'three-cycle', 'identity': 'identity', 'transposition': 'transposition'}
out, rows = [], []
for run, (asg, cnt) in RUNS.items():
    for pi, (name, kind, dt, r, S) in enumerate(asg):
        pcs = patch(cnt, pi); pm = R.track_braid([R.reconstruct_M(x, R.NQ, dt) for x in pcs])[1]
        x = dict(run=run, patch=pi, configuration=kind, dt=dt, qubits=S, second_ancilla=anc4(cnt, pi), scale=scale(pcs, dt, kind),
                 point_class=R.cycle_type(pm), intended=KIND[kind], P=P[run][pi]); out.append(x)
        flag = '$^\\ast$' if x['second_ancilla'] > 0.5 else ''
        rows.append(f"{run} & {NAME[kind]} & {dt} & {', '.join(map(str, S))} & {x['second_ancilla']:.2f}{flag} & {x['scale']:.2f} & {CLS[x['point_class']]} & {x['P']:.2f}\\\\")
json.dump(out, open(os.path.join(HERE, 'all_copies.json'), 'w'), indent=1)
open(os.path.join(HERE, 'table_S4.tex'), 'w').write('\n'.join(rows) + '\n'); print(len(rows), 'copies')
