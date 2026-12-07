"""Crosstalk model of Odra (IQM Spark, 5 qubits, star with centre QB3) fitted to the v6 counts (8.11.2026).
Parameters: zeta[4] (effective ZZ applied in idle intervals, kHz, edges QB3-QB1, QB3-QB2, QB3-QB4, QB3-QB5), delta[5] (static detunings, kHz),
kappa (dephasing rate: 1/T2 = 1/T2e + kappa*(1/T2* - 1/T2e)). T1, T2*, T2e, gates and readout from the calibration of 8.11.
H_ZZ = (pi*zeta/2) Z Z  -> RZZ(pi*zeta*tau) per segment tau (zeta = neighbour-dependent shift of the qubit frequency).
Detuning delta: RZ(2*pi*delta*tau). DD: emulated as a pair of X gates at 1/4 and 3/4 of every idle window >= 120 ns.
Imports nothing with side effects; run_spark_v6 holds only configuration at module level."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..', '..'))
_OUT = _os.path.join(_ROOT, 'manuscript', 'figures', 'data', 'device_model'); _os.makedirs(_OUT, exist_ok=True)
import os, sys, json, numpy as np
V6 = _os.path.join(_ROOT, 'odra_run_packages', 'qec4qea_spark_monodromy_v6')
DATA = _os.path.join(_ROOT, 'code', 'run_artifacts', 'hardware_IQM_odra_2026-11-08')
os.environ.setdefault('SPARK_BACKEND', 'clean'); sys.path.insert(0, V6)
import run_spark_v6 as R
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from qiskit_aer.noise import thermal_relaxation_error, depolarizing_error

CAL = {o['dut_field'].replace('metrics.', ''): o['value'] for o in json.load(open(f'{DATA}/2026-11-08T04_35_57.066510Z.json'))['observations']}
Q = [f'QB{i}' for i in range(1, 6)]
T1 = [CAL[f'characterization.model.{q}.t1_time'] for q in Q]
T2s = [CAL[f'characterization.model.{q}.t2_time'] for q in Q]
T2e = [CAL[f'characterization.model.{q}.t2_echo_time'] for q in Q]
P1 = [2 * (1 - CAL[f'rb.prx.drag_crf.{q}.fidelity:par=d2']) for q in Q]
CZF = {tuple(sorted((int(k.split('.')[3].split('__')[0][2:]) - 1, int(k.split('.')[3].split('__')[1][2:]) - 1))): v
       for k, v in CAL.items() if k.startswith('irb.cz.') and k.endswith('fidelity:par=d2')}
RO = [(CAL[f'ssro.measure_fidelity.constant.{q}.error_0_to_1'], CAL[f'ssro.measure_fidelity.constant.{q}.error_1_to_0']) for q in Q]
EDGES = [(2, 0), (2, 1), (2, 3), (2, 4)]                 # physical: QB3-QB1, QB3-QB2, QB3-QB4, QB3-QB5
DUR = {'r': 20, 'rz': 0, 'cz': 60, 'reset': 1572, 'measure': 1072, 'barrier': 0}
ZETA = [Parameter(f'z{i}') for i in range(4)]; DELTA = [Parameter(f'd{i}') for i in range(5)]

def compile_v6(kind, layout=(2, 3, 0, 4, 1)):
    _, kw, _ = R.get_backend(); kw = {k: v for k, v in kw.items() if k not in ('scheduling_method', 'instruction_durations')}; kw.update(optimization_level=3, seed_transpiler=R.SEED, initial_layout=list(layout))
    return {k: transpile(c, **kw) for k, c in R.tomo_circuits(kind, R.DT_MAIN).items()}

def timeline(qc):
    """ALAP: (t0, t1, name, physical qubits, instruction); t in ns, measurements aligned at the end."""
    data = [(ins, [qc.find_bit(q).index for q in ins.qubits]) for ins in qc.data if ins.operation.name not in ('barrier', 'delay')]
    t = [0] * qc.num_qubits; asap = []
    for ins, qs in data:
        d = DUR.get(ins.operation.name, 0); t0 = max(t[q] for q in qs); asap.append(t0 + d)
        for q in qs: t[q] = t0 + d
    T = max(t); lat = [T] * qc.num_qubits; ev = []
    for (ins, qs) in reversed(data):
        d = DUR.get(ins.operation.name, 0); t1 = min(lat[q] for q in qs); t0 = t1 - d
        for q in qs: lat[q] = t0
        ev.append((t0, t1, ins.operation.name, qs, ins))
    ev.reverse(); s0 = min(e[0] for e in ev)
    return [(a - s0, b - s0, n, q, i) for a, b, n, q, i in ev], T

def noisy(qc, kappa, dd, clean=False):
    """Aer circuit: events + free-evolution segments with ZZ/detuning/relaxation; returns (circuit, measured qubits by clbit)."""
    ev, T = timeline(qc); n = qc.num_qubits
    meas = {}; ops = []
    for (t0, t1, nm, qs, ins) in ev:
        if nm == 'measure': meas[qc.find_bit(ins.clbits[0]).index] = qs[0]
        else: ops.append((t0, t1, nm, qs, ins))
    tend = max([o[1] for o in ops] + [0])
    if dd:                                                # idle windows of every qubit -> X at 1/4 and 3/4
        busy = {q: sorted((a, b) for a, b, nm, qs, _ in ops if q in qs and nm != 'rz') for q in range(n)}
        for q in range(n):
            prev = None
            for a, b in busy[q]:
                if prev is not None and a - prev >= 120:
                    w = a - prev
                    for f in (0.25, 0.75):
                        s = int(prev + f * w - 10); ops.append((s, s + 20, 'x', [q], None))
                prev = b
    ops = [o for _, o in sorted(enumerate(ops), key=lambda io: (io[1][0], io[0]))]
    cuts = sorted({0, tend} | {o[0] for o in ops} | {o[1] for o in ops})
    out = QuantumCircuit(n); g2 = [1 / T2e[q] + kappa * (1 / T2s[q] - 1 / T2e[q]) for q in range(n)]
    T2eff = [min(1 / g, 2 * T1[q]) for q, g in enumerate(g2)]
    i = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        while i < len(ops) and ops[i][0] <= a:
            _, _, nm, qs, ins = ops[i]; i += 1
            if nm == 'x':
                out.x(qs[0])
                if not clean: out.append(depolarizing_error(P1[qs[0]], 1), [qs[0]])
            else:
                out.append(ins.operation, qs)
                if clean: continue
                if nm == 'r': out.append(depolarizing_error(P1[qs[0]], 1), qs)
                if nm == 'cz': out.append(depolarizing_error(max(0.0, (1 - CZF[tuple(sorted(qs))]) * 4 / 3), 2), qs)
        tau = (b - a) * 1e-9
        incz = {tuple(sorted(o[3])) for o in ops if o[2] == 'cz' and o[0] <= a < o[1]}
        for k, (c, s) in enumerate(EDGES):
            if tuple(sorted((c, s))) not in incz: out.rzz(np.pi * 1e3 * tau * ZETA[k], c, s)
        for q in range(n):
            out.rz(2 * np.pi * 1e3 * tau * DELTA[q], q)
            if not clean and tau > 0: out.append(thermal_relaxation_error(T1[q], T2eff[q], tau), [q])
    qubits = [meas[c] for c in sorted(meas)]
    out.save_probabilities(qubits)
    return out

def confusion():
    M = np.ones((1, 1))
    for q in range(5): pass
    return None

def apply_ro(p, qubits):
    """p: vector over 2^n (bit i = clbit i = qubit qubits[i]); confusion matrices per qubit."""
    P = p.reshape([2] * len(qubits))                     # axes: most significant bit first -> clbit n-1 ... 0
    for ax, cb in enumerate(reversed(range(len(qubits)))):
        e01, e10 = RO[qubits[cb]]; A = np.array([[1 - e01, e10], [e01, 1 - e10]])
        P = np.moveaxis(np.tensordot(A, P, axes=([1], [ax])), 0, ax)
    return P.reshape(-1)
