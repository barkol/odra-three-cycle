#!/usr/bin/env python3
"""Noise-model prediction for the effect of dynamical decoupling on the v5/v6 circuits (Odra calibration of 24.09.2026).
DD is modelled by echo pulses (X-X, centred in every idle window that fits them) and by a longer dephasing time during DD-protected idling,
T2_echo = rho * T2_Ramsey (rho unknown: to be measured by the PWr team). rho = 1 is the pure cost of the pulses.
Baseline: no DD, T2 = T2_Ramsey. Output: prediction_v6_dd.json (compute-if-missing).  Heavy: run on a Linux host."""
import os, sys, json, time, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("SPARK_BACKEND", "clean"); sys.path.insert(0, HERE)
import run_spark_v6 as R
from qiskit import transpile
from qiskit.circuit.library import XGate
from qiskit.transpiler import CouplingMap, InstructionDurations, PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay, PadDynamicalDecoupling
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error, depolarizing_error, ReadoutError, RelaxationNoisePass
from qiskit.circuit import Delay
from multiprocessing import Pool
OUT = os.path.join(HERE, "prediction_v6_dd.json")
STAR = [(0, 2), (2, 0), (1, 2), (2, 1), (2, 3), (3, 2), (2, 4), (4, 2)]
T1, T2R = 16.34e-6, 4.41e-6
DURS = InstructionDurations([("r", None, 20), ("x", None, 20), ("rz", None, 0), ("cz", None, 60), ("reset", None, 1572), ("measure", None, 1072)], dt=1e-9)
SHOTS = int(os.environ.get("PRED_SHOTS", 15000)); NB = int(os.environ.get("PRED_BOOT", 300))
SCEN = [("off", None)] + [("on", rho) for rho in (1.0, 1.5, 2.0, 3.0)]
CFG = [("target", 0.5), ("control", 0.5), ("target", 0.15)]

def noise(t2):
    nm = NoiseModel(basis_gates=["r", "x", "cz"])
    e1 = thermal_relaxation_error(T1, T2R, 20e-9).compose(depolarizing_error(1.2e-3, 1)); nm.add_all_qubit_quantum_error(e1, ["r", "x"])
    ec = thermal_relaxation_error(T1, T2R, 60e-9); nm.add_all_qubit_quantum_error(ec.tensor(ec).compose(depolarizing_error(8.8e-3, 2)), ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - 0.0203, 0.0203], [0.0203, 1 - 0.0203]]))
    return nm, RelaxationNoisePass(t1s=[T1] * 5, t2s=[min(t2, 2 * T1)] * 5, dt=1e-9, op_types=[Delay])

def compiled(kind, dt):
    cm = CouplingMap(STAR)
    return {k: transpile(c, coupling_map=cm, basis_gates=["r", "cz", "reset", "measure", "rz"], optimization_level=3, seed_transpiler=R.SEED)
            for k, c in R.tomo_circuits(kind, dt).items()}

def task(args):
    kind, dt, dd, rho = args
    tcs = compiled(kind, dt); t2 = T2R if dd == "off" else rho * T2R
    nm, post = noise(t2); sim = AerSimulator(method="density_matrix", noise_model=nm, seed_simulator=R.SEED)
    pad = [ALAPScheduleAnalysis(DURS), PadDelay(durations=DURS)]
    if dd == "on": pad.append(PadDynamicalDecoupling(DURS, dd_sequence=[XGate(), XGate()]))
    pm = PassManager(pad); sched = {k: pm.run(c) for k, c in tcs.items()}
    ops = np.mean([dict(c.count_ops()).get("x", 0) for c in sched.values()])
    data = {}
    for n, th in enumerate(R.THETAS):
        cs = [post(c.assign_parameters({R.ALPHA: -th})) for c in sched.values()]
        cnt = sim.run(cs, shots=SHOTS).result().get_counts(); data[str(n)] = {k: dict(cnt[j]) for j, k in enumerate(sched)}
    pcs = [data[str(n)] for n in range(R.NTHETA)]
    R.NBOOT = NB; rng = np.random.default_rng(7)
    traj, perm = R.track_braid([R.reconstruct_M(pc, R.NQ, dt) for pc in pcs]); boot = R.bootstrap(pcs, R.NQ, dt, rng)
    return dict(kind=kind, dt=dt, dd=dd, rho=rho, x_pulses_mean=float(ops), type=R.cycle_type(perm), perm=list(map(int, perm)), boot=boot,
                scale=R.amplitude_scale(pcs, dt, kind))

if __name__ == "__main__":
    if os.path.exists(OUT) and "--force" not in sys.argv: print("cache present"); sys.exit()
    jobs = [(k, dt, dd, rho) for (k, dt) in CFG for (dd, rho) in SCEN]
    t0 = time.time()
    with Pool(min(24, len(jobs))) as p: res = p.map(task, jobs)
    json.dump(dict(shots=SHOTS, n_boot=NB, T1_us=T1 * 1e6, T2_ramsey_us=T2R * 1e6, note="DD = XX echo centred in idle windows; delays use T2=rho*T2_ramsey in the DD arms",
                   results=res), open(OUT, "w"), indent=1)
    for r in res: print(f"@@DD {r['kind']} dt={r['dt']} dd={r['dd']} rho={r['rho']}: pulses {r['x_pulses_mean']:.1f} class {r['type']} scale {r['scale']:.3f} boot {{{', '.join(f'{k} {v:.2f}' for k, v in r['boot'].items())}}}")
    print("done in %.0f s" % (time.time() - t0))
