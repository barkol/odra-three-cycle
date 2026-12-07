"""Detuning-scan point t = 0.5 on ibm_aachen (07.12.2026). Detunings t*(2i,0,-2i)eps, t = 0.5 ('half'); ideal class: 3-cycle
(threshold of Lemma S1 at t ~ 0.68), shuffled-phase null of ideal data 31% (C3 symmetry broken). Alongside, in the same multiplex: target (t = 0)
and control (t = 1) as a reference from the same session. Copies from the calibration and probe of 07.12 (common.kopie), random assignment (seed 20261207).
Prediction from a noisy simulation of each copy, written BEFORE submission (dane/prognoza_half.json). No QPU submissions.
Checkpoint: dane/prog_sim/<name>_<r>.pkl (resumable). Output keys are in Polish; see the glossary in README.md."""
import os, sys, json, pickle, pathlib, time, hashlib
os.environ.setdefault("SPARK_BACKEND", "clean"); os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
SHOTS = int(os.environ.get("RUN_SHOTS", 300)); RESET_MAX = 0.05; ZAKAZ = {41, 127}
cal0 = cal_load(DANE / "kal.json"); P = json.load(open(DANE / "sonda_2026-12-07" / "probe.json"))
zly_reset = {int(q) for q, p in P["reset"].items() if p > RESET_MAX}
E_all = [tuple(map(int, k.split('-'))) for k in cal0['cz']]
G0 = graf(cal0, P, wyklucz=zly_reset | ZAKAZ); K = kopie(G0, E_all)
c = dict(num_qubits=156, rep_delay=cal0['rep_delay'], q={k: dict(T1=v['t1'] * 1e-6, T2=(v['t2'] or 1) * 1e-6, ro=v['ro'], sx=v['sx'], x=v['sx']) for k, v in cal0['q'].items()},
         e2={f"{a}-{b}": dict(err=d['err'], dur=68e-9) for a, b, d in G0.edges(data=True)})
json.dump(c, open(HERE / 'aachen_cal.json', 'w'))
import aachen_mux3 as A
R = A.R
PRZ = ['H05'] * 3 + ['T05'] + ['C05']
if len(K) < len(PRZ): sys.exit(f'too few copies: {len(K)}')
rng = np.random.default_rng(20261207); prz = list(PRZ); rng.shuffle(prz)
KF = {'H05': ('half', .5), 'T05': ('target', .5), 'C05': ('control', .5)}
WANT = {'half': '3-cycle', 'target': '3-cycle', 'control': 'identity'}
asg = []; n = {}
for S, nm in zip(K[:len(PRZ)], prz):
    r = n.get(nm, 0); n[nm] = r + 1; asg.append((nm, *KF[nm], r, [int(x) for x in S]))
def praca(a):
    nm, kind, dt, r, S = a; f = HERE / f'dane/prog_sim/{nm}_{r}.pkl'
    if f.exists(): return pickle.load(open(f, 'rb'))
    cal = A.load_cal(); G = A.build_graph(cal); e = A.patch_edges(G, S)
    tcs = {k: A.compile_circuit((kind, dt, S, k, e))[1] for k in A.KEYS}
    out = A.sim_task((nm, kind, dt, r, S, tcs, 20000)); pickle.dump(out, open(f, 'wb')); return out
def null3(data, dt, nboot, seed):
    pcs = [data[str(i)] for i in range(A.NTH)]; R.NBOOT = nboot
    return R.bootstrap(pcs, R.NQ, dt, np.random.default_rng(seed), shuffle=True).get('3-cycle', 0.0)
if __name__ == '__main__':
    (HERE / 'dane/prog_sim').mkdir(exist_ok=True)
    print('bad reset', sorted(zly_reset), '| copies', len(K), flush=True); print('assignment', [(a[0], a[3], a[4]) for a in asg], flush=True)
    json.dump(dict(asg=asg, shots=SHOTS, reset_max=RESET_MAX, zakaz=sorted(ZAKAZ), zly_reset=sorted(zly_reset), kopie_wszystkie=[[int(x) for x in S] for S in K], seed=20261207), open(DANE / 'plan_half.json', 'w'), indent=1)
    t0 = time.time()
    with Pool(len(asg)) as p: wyn = p.map(praca, asg)
    sim = {k: v for k, v, _ in wyn}; dur = max(d for *_, d in wyn); per_shot = dur * 1e-9 + cal0['rep_delay']
    est = 342 * SHOTS * per_shot + 2 * 2.2
    print('sim', round(time.time() - t0), 's; circuit duration', dur, 'ns; QPU estimate', round(est, 1), 's', flush=True)
    pickle.dump(dict(asg=asg, sim=sim, dur_ns=dur), open(DANE / 'plan_half_sim.pkl', 'wb'))
    out = dict(created=time.strftime('%F %T'), shots=SHOTS, est_qpu_s=est, dur_ns=dur, asg=asg,
               note='prognoza zarejestrowana przed wysylka; H05 = odstrojenia 0.5*(2i,0,-2i)eps, idealnie 3-cykl, idealna proba zerowa 0.31')   # kept verbatim as registered in prediction.json; translation in README.md
    for nm, (kind, dt) in KF.items():
        ks = [k for k in sim if k[0] == nm]; want = WANT[kind]; pool = []; sing = []; nul = []
        for v in range(10):
            g = np.random.default_rng(300 + v); vs = [A.virtual_experiment(sim[k], SHOTS, g) for k in ks]
            pc = A.pool_counts(vs); r = A.analyse_data(pc, dt, 300, v); pool.append((r['type'], r['boot'][want]))
            if kind == 'half': nul.append(null3(pc, dt, 300, 900 + v))
            for i, x in enumerate(vs): q = A.analyse_data(x, dt, 100, v * 20 + i); sing.append(q['type'] == want)
        out[nm] = dict(kind=kind, kopie=len(ks), klasa=want, P_klasa=float(np.mean([t == want for t, _ in pool])),
                       P_klasa_i_095=float(np.mean([t == want and b >= .95 for t, b in pool])),
                       sr_boot=float(np.mean([b for _, b in pool])), P_pojedyncza=float(np.mean(sing)),
                       **({'proba_zerowa_3cykl': float(np.mean(nul))} if nul else {}))
        print(nm, out[nm], flush=True)
    f = DANE / 'prognoza_half.json'; json.dump(out, open(f, 'w'), indent=1)
    print('sha256', hashlib.sha256(open(f, 'rb').read()).hexdigest(), '| done', round(time.time() - t0), 's')
