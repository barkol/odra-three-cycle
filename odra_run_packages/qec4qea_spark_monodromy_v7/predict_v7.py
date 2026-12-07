#!/usr/bin/env python3
"""Noise-model prediction for package v7 (three-mode network, Odra calibration of 24.09.2026), same pipeline as predict_dd.py of v6.
DD is modelled by XX echoes centred in every idle window that fits them and by T2_echo = rho * T2_Ramsey during DD-protected idling.
rho = 1 is the pure cost of the pulses. Baseline: DD off, T2 = T2_Ramsey.
Resumable: one file per task in prediction_v7_parts/ (written atomically); the summary prediction_v7.json is rebuilt from the parts.
The prediction is repeated for four transpiler seeds (the shipped seed 20261106 and three others), because in the model the class
at b = B_SMALL depends on how the circuit is routed on the star; the registered numbers are those of the shipped seed and the seed average.
Usage: python predict_v7.py.  Heavy: run on a Linux host (about 10 min on 24 cores)."""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("SPARK_BACKEND", "clean"); sys.path.insert(0, HERE)
import run_spark_v7 as R
from qiskit import transpile
from qiskit.circuit.library import XGate
from qiskit.transpiler import CouplingMap, InstructionDurations, PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay, PadDynamicalDecoupling
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error, depolarizing_error, ReadoutError, RelaxationNoisePass
from qiskit.circuit import Delay
from multiprocessing import Pool
PARTS = os.path.join(HERE, "prediction_v7_parts"); OUT = os.path.join(HERE, "prediction_v7.json")
T1, T2R = 16.34e-6, 4.41e-6
DURS = InstructionDurations([("r", None, 20), ("x", None, 20), ("rz", None, 0), ("cz", None, 60), ("reset", None, 1572), ("measure", None, 1072)], dt=1e-9)
SHOTS = int(os.environ.get("PRED_SHOTS", 15000)); NB = int(os.environ.get("PRED_BOOT", 300))
SCEN = [("off", None)] + [("on", rho) for rho in (1.0, 1.5, 2.0, 3.0)]
SEEDS = [20261106, 20261105, 20260925, 1]

def noise(t2):
    nm = NoiseModel(basis_gates=["r", "x", "cz"])
    e1 = thermal_relaxation_error(T1, T2R, 20e-9).compose(depolarizing_error(1.2e-3, 1)); nm.add_all_qubit_quantum_error(e1, ["r", "x"])
    ec = thermal_relaxation_error(T1, T2R, 60e-9); nm.add_all_qubit_quantum_error(ec.tensor(ec).compose(depolarizing_error(8.8e-3, 2)), ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - 0.0203, 0.0203], [0.0203, 1 - 0.0203]]))
    return nm, RelaxationNoisePass(t1s=[T1] * 5, t2s=[min(t2, 2 * T1)] * 5, dt=1e-9, op_types=[Delay])

def key(b, dd, rho): return f"b{b}_{dd}_{rho}"

def task(args):
    seed, b, dd, rho = args; R.SEED = seed; d = os.path.join(PARTS, f"seed{seed}"); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, key(b, dd, rho) + ".json")
    if os.path.exists(f): return json.load(open(f))
    t0 = time.time(); cm = CouplingMap(R.STAR)
    tcs = {k: transpile(c, coupling_map=cm, basis_gates=["r", "cz", "reset", "measure", "rz"], optimization_level=3, seed_transpiler=R.SEED)
           for k, c in R.tomo_circuits(b, R.DT).items()}
    t2 = T2R if dd == "off" else rho * T2R
    nm, post = noise(t2); sim = AerSimulator(method="density_matrix", noise_model=nm, seed_simulator=R.SEED)
    pad = [ALAPScheduleAnalysis(DURS), PadDelay(durations=DURS)]
    if dd == "on": pad.append(PadDynamicalDecoupling(DURS, dd_sequence=[XGate(), XGate()]))
    pm = PassManager(pad); sched = {k: pm.run(c) for k, c in tcs.items()}
    xs = float(np.mean([dict(c.count_ops()).get("x", 0) for c in sched.values()]))
    data = []
    for th in R.THETAS:
        cs = [post(c.assign_parameters({R.ALPHA: -th})) for c in sched.values()]
        cnt = sim.run(cs, shots=SHOTS).result().get_counts(); data.append({k: dict(cnt[j]) for j, k in enumerate(sched)})
    R.NBOOT = NB; rng = np.random.default_rng(7)
    traj, perm = R.track_braid([R.reconstruct_M(pc, R.NQ, R.DT) for pc in data]); boot = R.bootstrap(data, R.NQ, R.DT, rng)
    ops = [dict(c.count_ops()) for c in tcs.values()]
    out = dict(seed=seed, b=b, dd=dd, rho=rho, want=R.want_of(b), expected=R.expected_class(b, R.DT), x_pulses_mean=xs, type=R.cycle_type(perm),
               perm=list(map(int, perm)), boot=boot, scale=R.amplitude_scale(data, b, R.DT),
               cz_mean=float(np.mean([o.get("cz", 0) for o in ops])), seconds=time.time() - t0, counts=data)
    with open(f + ".tmp", "w") as fo: json.dump(out, fo)
    os.replace(f + ".tmp", f); return out

def primary(r, large, seed):
    """damping offsets from the b = B_LARGE data of the same seed and scenario, applied to r"""
    R.NBOOT = NB; rng = np.random.default_rng(11 + seed % 1000)
    return R.bootstrap(r["counts"], R.NQ, R.DT, rng, corr=(large["b"], large["counts"]))

def summarize(args):
    seed, dd, rho = args; out = []
    rs = {b: task((seed, b, dd, rho)) for b in (R.B_SMALL, R.B_LARGE)}
    for b, r in rs.items():
        out.append(dict({k: v for k, v in r.items() if k != "counts"}, seed=seed, boot_primary=primary(r, rs[R.B_LARGE], seed)))
    return out

if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True); t0 = time.time(); NP = int(os.environ.get("PRED_PROC", 20))
    jobs = [(s, b, dd, rho) for s in SEEDS for b in (R.B_SMALL, R.B_LARGE) for (dd, rho) in SCEN]
    with Pool(min(NP, len(jobs))) as p: p.map(task, jobs)
    with Pool(min(NP, len(SEEDS) * len(SCEN))) as p: summ = [x for y in p.map(summarize, [(s, dd, rho) for s in SEEDS for (dd, rho) in SCEN]) for x in y]
    for s in summ:
        print(f"@@V7 seed={s['seed']} b={s['b']} dd={s['dd']} rho={s['rho']}: want {s['want']} | PRIMARY P(want) {s['boot_primary'][s['want']]:.2f}"
              f" | raw class {s['type']} P(want) {s['boot'][s['want']]:.2f} | scale {s['scale']:.3f} CZ {s['cz_mean']:.0f} pulses {s['x_pulses_mean']:.1f}", flush=True)
    table = {}
    for b in (R.B_SMALL, R.B_LARGE):
        for dd, rho in SCEN:
            row = [s for s in summ if s["b"] == b and s["dd"] == dd and s["rho"] == rho]; w = row[0]["want"]
            sh = [s for s in row if s["seed"] == SEEDS[0]][0]
            pk = "boot_primary" if b == R.B_SMALL else "boot"          # registered rule: correct B_SMALL with offsets from B_LARGE, B_LARGE raw
            sk = "boot" if b == R.B_SMALL else "boot_primary"
            table[f"b={b} dd={dd} rho={rho}"] = dict(want=w, primary="corrected (offsets from b_large)" if b == R.B_SMALL else "raw",
                primary_shipped_seed=sh[pk][w], primary_seed_mean=float(np.mean([s[pk][w] for s in row])), primary_seed_min=float(min(s[pk][w] for s in row)),
                secondary_shipped_seed=sh[sk][w], secondary_seed_mean=float(np.mean([s[sk][w] for s in row])),
                class_shipped_seed_raw=sh["type"], scale_shipped_seed=sh["scale"])
            print("@@TAB", f"b={b} dd={dd} rho={rho}", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in table[f'b={b} dd={dd} rho={rho}'].items()}, flush=True)
    json.dump(dict(shots=SHOTS, n_boot=NB, dt=R.DT, b_small=R.B_SMALL, b_large=R.B_LARGE, seeds=SEEDS, shipped_seed=SEEDS[0], T1_us=T1 * 1e6, T2_ramsey_us=T2R * 1e6,
                   note="DD = XX echo centred in idle windows; delays use T2 = rho * T2_ramsey in the DD arms. PRIMARY (registered): b_small corrected with damping offsets "
                        "from the b_large run of the same arm, b_large raw; results[].boot = raw, results[].boot_primary = corrected with offsets from b_large. Counts of each task in prediction_v7_parts/seed*/",
                   table=table, results=summ), open(OUT, "w"), indent=1)
    print("done in %.0f s" % (time.time() - t0))
