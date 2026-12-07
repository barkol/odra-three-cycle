"""Scan point t = 0.5 (07.12.2026): build and (with --go) submit the multiplex to ibm_aachen according to dane/plan_half.json (copies from the 07.12 probe).
Copy of aachen_2026-10-03/aachen_run.py; changes: assignment from the plan, simulation from plan_half_sim.pkl for the safety gate."""
import os, sys, json, pickle, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aachen_mux3 as A
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister, transpile
from qiskit.circuit import Parameter
ap = argparse.ArgumentParser(); ap.add_argument('--shots', type=int, default=300); ap.add_argument('--go', action='store_true')
ap.add_argument('--account', default='eu-de-aachen-156'); ap.add_argument('--margin', type=float, default=8.0)
args = ap.parse_args()
OUT = f'{A.STAGE}/hw_run'; os.makedirs(OUT, exist_ok=True)
cal = A.load_cal(); G = A.build_graph(cal); asg = [tuple(a[:4]) + (a[4],) for a in json.load(open(f'{A.STAGE}/dane/plan_half.json'))['asg']]
from multiprocessing import Pool
jobs = [(kind, dt, S, key, A.patch_edges(G, S)) for (name, kind, dt, r, S) in asg for key in A.KEYS]
with Pool(16) as pool: comp = pool.map(A.compile_circuit, jobs, chunksize=4)
sub = {}; k = 0
for pi, (name, kind, dt, r, S) in enumerate(asg):
    sub[pi] = {key: comp[k + j][1] for j, key in enumerate(A.KEYS)}; k += len(A.KEYS)
nq = cal['num_qubits']; pvals = {}
pubs_circ = {}
for key in A.KEYS:
    big = QuantumCircuit(nq); regs = []
    for pi in range(len(asg)):
        cr = ClassicalRegister(5, f'c{pi}'); big.add_register(cr); regs.append(cr)
    alphas = {}
    for pi, (name, kind, dt, r, S) in enumerate(asg):
        a = Parameter(f'a{pi}'); alphas[pi] = a
        tc = sub[pi][key].assign_parameters({A.R.ALPHA: a})
        big.compose(tc, qubits=list(S), clbits=list(regs[pi]), inplace=True)
    pubs_circ[key] = (big, alphas)
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
svc = QiskitRuntimeService(name=args.account); backend = svc.backend('ibm_aachen')
isa = {key: transpile(c, backend, optimization_level=0, initial_layout=list(range(nq))) for key, (c, al) in pubs_circ.items()}
# sanity: ISA circuits must contain no gate outside the target and keep patch qubits only
for key, c in isa.items():
    assert set(c.count_ops()) <= {'rz', 'sx', 'x', 'cz', 'reset', 'measure', 'delay', 'barrier'}, c.count_ops()
tot_params = len(asg)
def pub(key):
    c, al = pubs_circ[key]; vals = {al[pi]: np.array([-th for th in A.THETAS]) for pi in range(tot_params)}
    return (isa[key], {p: v for p, v in vals.items()})
# map parameters of ISA circuit (same objects) -- transpile keeps Parameter objects
split = [A.KEYS[:9], A.KEYS[9:]]
use = svc.usage(); rem = use['usage_remaining_seconds']
dur = pickle.load(open(f'{A.STAGE}/dane/plan_half_sim.pkl', 'rb'))['dur_ns'] * 1e-9; per_shot = dur + cal['rep_delay']; est = 342 * args.shots * per_shot + 2 * 2.2
print(f"patches {len(asg)}; ISA depth {max(c.depth() for c in isa.values())}; shots {args.shots}; estimated QPU {est:.1f} s; remaining {rem} s; margin {args.margin}")
meta = dict(asg=[(n, k, d, r, list(S)) for n, k, d, r, S in asg], shots=args.shots, thetas=list(A.THETAS), keys=A.KEYS, split=split, est=est)
json.dump(meta, open(f'{OUT}/meta.json', 'w'))
if not args.go:
    print("DRY RUN (no submission). Use --go."); sys.exit()
assert est + args.margin <= rem, f"insufficient budget: need {est + args.margin:.1f}, have {rem}"
sampler = SamplerV2(mode=backend); sampler.options.dynamical_decoupling.enable = False
ids_path = f'{OUT}/job_ids.json'; ids = json.load(open(ids_path)) if os.path.exists(ids_path) else {}
for j, keys in enumerate(split):
    if str(j) in ids: print("job", j, "already submitted:", ids[str(j)]); continue
    job = sampler.run([pub(k) for k in keys], shots=args.shots); ids[str(j)] = job.job_id(); json.dump(ids, open(ids_path, 'w'))
    print("submitted job", j, job.job_id(), flush=True)
    res = job.result()
    out = {}
    for pi, (name, kind, dt, r, S) in enumerate(asg):
        for ik, key in enumerate(keys):
            ba = getattr(res[ik].data, f'c{pi}')
            out.setdefault(str(pi), {})[key] = [ba.get_counts(n) for n in range(len(A.THETAS))]
    json.dump(out, open(f'{OUT}/counts_job{j}.json', 'w')); print("job", j, "done, saved", flush=True)
    if j == 0:   # safety gate: post-selection acceptance on hardware vs noisy simulation of the same circuits
        sp = pickle.load(open(f'{A.STAGE}/dane/plan_half_sim.pkl', 'rb'))['sim']
        def acc(counts, i):
            tot = sum(counts.values()); return sum(c for b, c in counts.items() if all(b.replace(' ', '')[::-1][q] == '0' for q in range(5) if q != i)) / tot
        bad = 0; rows = []
        for pi, (name, kind, dt, r, S) in enumerate(asg):
            ks = [k for k in keys if k.endswith('X')]
            hw = np.mean([acc(out[str(pi)][k][n], int(k[1])) for k in ks for n in (0, 6, 12)])
            sm = np.mean([acc(sp[(name, r)][str(n)][k], int(k[1])) for k in ks for n in (0, 6, 12)])
            rows.append((pi, name, round(hw, 3), round(sm, 3)))
            bad += abs(hw - sm) > 0.15
        print("gate (patch, cfg, acceptance HW, SIM):", rows)
        if bad > 1:
            print("GATE FAILED: hardware acceptance differs from simulation on", bad, "patches; job 1 NOT submitted"); sys.exit(2)
    print("usage now:", svc.usage()['usage_remaining_seconds'], "s remaining")
