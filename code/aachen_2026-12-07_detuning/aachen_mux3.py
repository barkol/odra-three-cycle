"""Multiplexed art-perm monodromy experiment for ibm_aachen (Heron r3). Library + CLI: plan | (build/run in aachen_run.py)."""
import os, sys, json, pickle, time, collections
import numpy as np, networkx as nx
os.environ.setdefault("SPARK_BACKEND", "clean"); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_spark_v5 as R
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.transpiler import CouplingMap, InstructionDurations
STAGE = os.path.dirname(os.path.abspath(__file__)); SEED = 20261003
BASIS = ['rz', 'sx', 'x', 'cz', 'reset', 'measure']
M_PATCH = 6
NTH = R.NTHETA; THETAS = R.THETAS; KEYS = list(R.tomo_circuits('target', 0.5).keys())
# configuration list in priority order: (name, kind, dt, replicas)
CONFIGS = [("T05", "target", 0.5, 3), ("C05", "control", 0.5, 8), ("T015", "target", 0.15, 2), ("T030", "target", 0.30, 1)]

def load_cal():
    cal = json.load(open(f'{STAGE}/aachen_cal.json')); return cal
def build_graph(cal):
    G = nx.Graph()
    for k, v in cal['e2'].items():
        a, b = map(int, k.split('-'))
        if v['err'] < 0.02: G.add_edge(a, b, err=v['err'], dur=v['dur'])
    return G
def qprop(cal, i):
    q = cal['q'][str(i)]; T1 = q['T1']; T2 = min(q['T2'], 2 * T1)
    return dict(T1=T1, T2=T2, ro=q['ro'] if q['ro'] is not None else 0.05, sx=q.get('sx') or 3e-4, x=q.get('x') or 3e-4)

def select_patches(cal, n_max=20, m=M_PATCH, buffer=1):
    G = build_graph(cal); ro = lambda i: qprop(cal, i)['ro']
    def grow(seed):
        S = [seed]
        while len(S) < m:
            cand = set(n for s in S for n in G[s]) - set(S)
            if not cand: return None
            S.append(min(cand, key=lambda n: ro(n) + np.mean([G[n][s]['err'] for s in S if G.has_edge(n, s)])))
        return S
    cands = []
    for s in G.nodes:
        S = grow(s)
        if S and nx.is_connected(G.subgraph(S)):
            sub = G.subgraph(S); sc = np.mean([d['err'] for *_, d in sub.edges(data=True)]) + np.mean([ro(i) for i in S]) + np.mean([1 / qprop(cal, i)['T2'] for i in S]) * 1e-6
            cands.append((sc, tuple(sorted(S)), S))
    cands.sort(key=lambda x: x[0]); chosen = []; used = set()
    for sc, key, S in cands:
        zone = set(S) | set(n for s in S for n in G[s])
        if any(z in used for z in S) or any(n in used for n in zone if n in G and buffer and False): continue
        if set(S) & used: continue
        # keep one-edge gap: no patch node adjacent to already used nodes
        if any(n in used for s in S for n in G[s]): continue
        chosen.append(S); used |= set(S)
        if len(chosen) >= n_max: break
    return chosen

def compile_circuit(args):
    kind, dt, S, key, cal_edges = args
    idx = {p: i for i, p in enumerate(S)}
    cm = CouplingMap([(idx[a], idx[b]) for a, b in cal_edges] + [(idx[b], idx[a]) for a, b in cal_edges])
    c = R.tomo_circuits(kind, dt)[key]
    tc = transpile(c, coupling_map=cm, basis_gates=BASIS, optimization_level=3, seed_transpiler=SEED)
    return key, tc

def patch_edges(G, S):
    return [(a, b) for a, b in G.subgraph(S).edges]

def noise_sim_circuits(tcs, cal, S, shots):
    """Aer density-matrix noisy simulation of transpiled sub-circuits on patch S (physical qubits S[j] -> local j)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, thermal_relaxation_error, depolarizing_error, ReadoutError, RelaxationNoisePass, reset_error
    from qiskit.circuit import Delay
    G = build_graph(cal); P = [qprop(cal, p) for p in S]; idx = {p: i for i, p in enumerate(S)}
    nm = NoiseModel(basis_gates=['rz', 'sx', 'x', 'cz'])
    for j, pr in enumerate(P):
        for g, d in (('sx', 32e-9), ('x', 32e-9)):
            e = thermal_relaxation_error(pr['T1'], pr['T2'], d).compose(depolarizing_error(pr[g], 1)); nm.add_quantum_error(e, g, [j])
        nm.add_readout_error(ReadoutError([[1 - pr['ro'], pr['ro']], [pr['ro'], 1 - pr['ro']]]), [j])
        nm.add_quantum_error(reset_error(pr['ro'], pr['ro']), 'reset', [j])
    for a, b in G.subgraph(S).edges:
        ja, jb = idx[a], idx[b]; err = G[a][b]['err']
        e = thermal_relaxation_error(P[ja]['T1'], P[ja]['T2'], 68e-9).tensor(thermal_relaxation_error(P[jb]['T1'], P[jb]['T2'], 68e-9)).compose(depolarizing_error(err * 4 / 3 if err < 0.75 else 0.75, 2))
        nm.add_quantum_error(e, 'cz', [ja, jb]); nm.add_quantum_error(e, 'cz', [jb, ja])
    durs = InstructionDurations([('sx', None, 32), ('x', None, 32), ('rz', None, 0), ('cz', None, 68), ('reset', None, 2212), ('measure', None, 2180)], dt=1e-9)
    post = RelaxationNoisePass(t1s=[p['T1'] for p in P], t2s=[p['T2'] for p in P], dt=1e-9, op_types=[Delay])
    sim = AerSimulator(method='density_matrix', noise_model=nm, seed_simulator=SEED)
    out = {}
    for key, tc in tcs.items():
        out[key] = tc
    return sim, durs, post

def schedule(tc, durs):
    """ALAP schedule with delay padding; returns (scheduled circuit, duration in ns)."""
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
    pm = PassManager([ALAPScheduleAnalysis(durs), PadDelay(durations=durs)])
    sc = pm.run(tc); nst = pm.property_set['node_start_time']
    dur = max(nst[n] + durs.get(n.op, [tc.find_bit(q).index for q in n.qargs], 'dt') for n in nst) if nst else 0
    return sc, dur

# ---------------------------------------------------------------- planning pipeline
from multiprocessing import Pool
def assign(patches):
    out = []; i = 0
    for name, kind, dt, rep in CONFIGS:
        for r in range(rep):
            if i < len(patches): out.append((name, kind, dt, r, patches[i])); i += 1
    return out

def sim_task(args):
    name, kind, dt, r, S, tcs, simshots = args
    cal = load_cal(); sim, durs, post = noise_sim_circuits(tcs, cal, S, simshots)
    from qiskit import transpile as tp
    res = {}; dur = 0
    for n, th in enumerate(THETAS):
        circs = []
        for key, tc in tcs.items():
            sc, d_ = schedule(tc, durs)
            dur = max(dur, d_)
            circs.append(post(sc.assign_parameters({R.ALPHA: -th})))
        counts = sim.run(circs, shots=simshots).result().get_counts()
        if not isinstance(counts, list): counts = [counts]
        res[str(n)] = {key: dict(counts[j]) for j, key in enumerate(tcs.keys())}
    return (name, r), res, dur

def virtual_experiment(simcounts, shots, rng):
    out = {}
    for n, d in simcounts.items():
        out[n] = {}
        for key, c in d.items():
            bits = list(c.keys()); p = np.array([c[b] for b in bits], float); p /= p.sum()
            out[n][key] = {b: int(v) for b, v in zip(bits, rng.multinomial(shots, p)) if v}
    return out

def pool_counts(datasets):
    out = {}
    for n in datasets[0]:
        out[n] = {}
        for key in datasets[0][n]:
            acc = collections.Counter()
            for d in datasets: acc.update(d[n][key])
            out[n][key] = dict(acc)
    return out

def analyse_data(data, dt, nboot=300, seed=1):
    pcs = [data[str(n)] for n in range(NTH)]
    traj, perm = R.track_braid([R.reconstruct_M(pc, R.NQ, dt) for pc in pcs])
    rng = np.random.default_rng(seed); R.NBOOT = nboot
    boot = R.bootstrap(pcs, R.NQ, dt, rng)
    return dict(perm=perm, type=R.cycle_type(perm), boot=boot)

if __name__ == '__main__' and sys.argv[1:2] == ['plan']:
    S_SHOTS = int(os.environ.get('MUX_SHOTS', 350)); SIM = int(os.environ.get('MUX_SIMSHOTS', 20000))
    cal = load_cal(); G = build_graph(cal); patches = select_patches(cal)
    print(f"patches found: {len(patches)} (m={M_PATCH}):"); [print('  ', p) for p in patches]
    asg = assign(patches); print("assigned", [(a[0], a[3], a[4]) for a in asg])
    t0 = time.time()
    jobs = [(kind, dt, S, key, patch_edges(G, S)) for (name, kind, dt, r, S) in asg for key in KEYS]
    with Pool(24) as pool: comp = pool.map(compile_circuit, jobs, chunksize=4)
    tcs_all = {}; k = 0
    for (name, kind, dt, r, S) in asg:
        tcs_all[(name, r)] = {key: comp[k + j][1] for j, key in enumerate(KEYS)}; k += len(KEYS)
    cz = [dict(tc.count_ops()).get('cz', 0) for d in tcs_all.values() for tc in d.values()]
    print(f"compiled {len(comp)} circuits in {time.time() - t0:.0f}s; CZ per circuit min/mean/max {min(cz)}/{np.mean(cz):.1f}/{max(cz)}")
    t0 = time.time()
    sj = [(name, kind, dt, r, S, tcs_all[(name, r)], SIM) for (name, kind, dt, r, S) in asg]
    with Pool(min(24, len(sj))) as pool: sims = pool.map(sim_task, sj)
    print(f"simulated in {time.time() - t0:.0f}s")
    sim = {k: v for k, v, _ in sims}; dur_ns = max(d for *_, d in sims)
    pickle.dump(dict(asg=asg, sim=sim, dur_ns=dur_ns, shots=S_SHOTS), open(f'{STAGE}/plan_sim.pkl', 'wb'))
    rep_delay = cal['rep_delay']; per_shot = dur_ns * 1e-9 + rep_delay
    print(f"longest circuit {dur_ns} ns; per shot incl. rep_delay {per_shot * 1e6:.0f} us")
    for sh in (250, 300, 350, 400, 500):
        print(f"  shots {sh}: QPU time {342 * sh * per_shot + 2 * 2.2:.1f} s (342 circuits, 2 jobs x 2.2 s overhead)")
    rng = np.random.default_rng(7); summary = {}
    for name, kind, dt, rep in CONFIGS:
        keys = [(name, r) for r in range(rep) if (name, r) in sim]
        if not keys: continue
        vs = [virtual_experiment(sim[k], S_SHOTS, rng) for k in keys]
        pooled = analyse_data(pool_counts(vs), dt); single = [analyse_data(v, dt, 200, 2 + i) for i, v in enumerate(vs)]
        want = '3-cycle' if kind == 'target' else 'identity'
        summary[name] = dict(kind=kind, dt=dt, replicas=len(keys), pooled=pooled, single=[(s['type'], s['boot'][want]) for s in single])
        print(f"{name} (dt {dt}, {len(keys)} replicas): pooled {pooled['type']} {pooled['perm']} boot {pooled['boot']} | per-patch {[(s['type'], round(s['boot'][want], 2)) for s in single]}")
    json.dump(dict(shots=S_SHOTS, summary=summary, patches=[list(map(int, p)) for p in patches]), open(f'{STAGE}/plan_summary.json', 'w'), default=str)
