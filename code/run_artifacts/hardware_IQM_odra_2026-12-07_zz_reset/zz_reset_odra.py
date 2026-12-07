"""ZZ coupling of the central qubit QB3 to its neighbours and failed-reset rate on Odra 5 (IQM Spark).

Usage (in your environment, with an IQM backend object):
    import zz_reset_odra as Z
    counts = Z.run(backend, shots=1000)      # 42 + 3 circuits, about 50 000 shots in total
    Z.save(counts, "zz_reset_odra_counts.json")
    print(Z.analyse(counts))                 # ZZ in kHz for QB1, QB2, QB4, QB5, failed-reset fraction

Only the JSON file needs to be sent back; the analysis can be repeated on our side.

Layout: physical qubits QB1..QB5 = indices 0..4, QB3 (index 2) is the centre of the star.
ZZ: Ramsey on all four neighbours in parallel, with QB3 in |0> or in |1>, delays 0..3 us,
artificial detuning 1 MHz; ZZ/2pi = f(QB3=|1>) - f(QB3=|0>).
Reset: QB3 prepared in |1>, reset, measured (fraction of 1 = failed resets + readout error),
plus |0> and |1> readout references.
"""
import json, numpy as np
from qiskit import QuantumCircuit, transpile

CENTRE, NEIGH = 2, [0, 1, 3, 4]
TAUS_US = np.round(np.arange(0, 3.0001, 0.15), 3)      # 21 delays
DET_MHZ = 1.0

def circuits():
    qcs = []
    for c in (0, 1):
        for tau in TAUS_US:
            qc = QuantumCircuit(5, 5, name=f"zz_c{c}_t{tau}")
            if c: qc.x(CENTRE)
            for n in NEIGH: qc.h(n)
            qc.barrier()
            if tau > 0:
                for q in range(5): qc.delay(float(tau), q, unit="us")
            qc.barrier()
            for n in NEIGH:
                qc.rz(2*np.pi*DET_MHZ*tau, n); qc.h(n)
            qc.measure(range(5), range(5))
            qcs.append(qc)
    for name in ("ref0", "ref1", "reset"):
        qc = QuantumCircuit(5, 1, name=name)
        if name != "ref0": qc.x(CENTRE)
        if name == "reset": qc.barrier(); qc.reset(CENTRE); qc.barrier()
        qc.measure(CENTRE, 0)
        qcs.append(qc)
    return qcs

def run(backend, shots=1000, reset_shots=4000):
    qcs = circuits()
    tq = transpile(qcs, backend, initial_layout=list(range(5)), optimization_level=1)
    out = {}
    zz = [t for t in tq if t.name.startswith("zz")]; rs = [t for t in tq if not t.name.startswith("zz")]
    r1 = backend.run(zz, shots=shots).result(); r2 = backend.run(rs, shots=reset_shots).result()
    for t in zz: out[t.name] = r1.get_counts(t)
    for t in rs: out[t.name] = r2.get_counts(t)
    return out

def save(counts, path): json.dump(counts, open(path, "w"), indent=1)

def _p1(counts, bit):
    tot = sum(counts.values()); return sum(v for k, v in counts.items() if k.replace(" ", "")[::-1][bit] == "1") / tot

def _freq(taus, p):
    """Frequency (MHz) of p(tau) = a + b cos(2 pi f tau + phi), grid search + least squares."""
    best = None
    for f in np.linspace(0.3, 2.0, 3401):
        X = np.c_[np.ones_like(taus), np.cos(2*np.pi*f*taus), np.sin(2*np.pi*f*taus)]
        r = np.linalg.lstsq(X, p, rcond=None); res = np.sum((X @ r[0] - p)**2)
        if best is None or res < best[0]: best = (res, f)
    return best[1]

def analyse(counts):
    res = {}
    for n in NEIGH:
        f = []
        for c in (0, 1):
            p = np.array([_p1(counts[f"zz_c{c}_t{t}"], n) for t in TAUS_US]); f.append(_freq(TAUS_US, p))
        res[f"QB{n+1}"] = {"f0_MHz": f[0], "f1_MHz": f[1], "ZZ_kHz": 1e3*(f[1]-f[0])}
    e0, e1, rr = (_p1(counts[k], 0) for k in ("ref0", "ref1", "reset"))
    res["reset"] = {"p1_after_reset": rr, "readout_p1_given_0": e0, "readout_p1_given_1": e1,
                    "failed_reset_corrected": (rr - e0) / max(e1 - e0, 1e-9)}
    return res
