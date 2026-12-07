"""
QEC4QEA / art-perm -- package v7 for IQM Spark "Odra": threshold law of competing return paths on a three-mode network,
with and without dynamical decoupling (DD).

What is new with respect to v6 (DD arms, paired design, checkpoint and analysis are unchanged):
  1. A different network. Three modes with four one-way links, all realized with the collision (reset) construction of v5/v6:
        2 -> 0 with amplitude b   (short return path, length 2 together with the swept link)
        2 -> 1 and 1 -> 0 with amplitude 1   (long return path, length 3)
        0 -> 2 with amplitude c = |c| e^{i theta}, |c| = 1   (the swept feedback link)
     The threshold law of the manuscript predicts that the SAME loop in theta gives the 3-cycle when the long path dominates
     (small b) and a transposition plus a fixed point when the short path dominates (large b). Two configurations are measured:
     b = B_SMALL (expected 3-cycle) and b = B_LARGE (expected transposition).
  2. The phase theta enters only the 0 -> 2 link and its collision, as an exact frame rotation on mode 2 (as in v5/v6), so all
     19 phases of one configuration run the same compiled circuit. The two values of b change the rotation angles of the gates of
     the 2 -> 0 link (the amplitude is not a frame phase); whether the compiled skeleton (sequence of CZ and reset) is the same
     for both b is checked and printed at start-up.
  3. Two ancillas, two resets per step (collisions 3 and 4 reuse ancillas 3 and 4 after a reset).
  4. Registered analysis. The b = B_LARGE run is analysed raw, as in v5/v6, and serves as the calibration run. The b = B_SMALL
     run is corrected by real diagonal offsets delta (mode-dependent extra damping, uniform part removed) estimated from the
     b = B_LARGE run of the same DD arm against the ideal circuit; delta is re-estimated on every bootstrap replicate.
     In the noise model the raw class at B_SMALL depends on how the circuit is routed (transpiler seed), the corrected one does not.

Run:
  SPARK_BACKEND=iqm IQM_URL=<cocos URL> python run_spark_v7.py
Environment variables (defaults): SPARK_DD=pair (pair | on | off), SPARK_DD_STRATEGY=standard (standard | xx),
SPARK_CONFIGS=b:<B_LARGE>,b:<B_SMALL>, SPARK_DT=0.5, SPARK_SHOTS=15000, SPARK_NTHETA=19, SPARK_BOOT=500, SPARK_CKPT=spark_v7_ckpt.json.
"""
import os, json, time, platform
import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import linear_sum_assignment
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from iqm_spark_circuit import coherent_bond_unitary, collision_unitary

# ----------------------------- CONFIG -----------------------------
B_SMALL, B_LARGE = 0.2, 1.4                           # registered values (README_v7.md)
DT      = float(os.environ.get("SPARK_DT", 0.5))
NTHETA  = int(os.environ.get("SPARK_NTHETA", 19))
THETAS  = list(np.linspace(0, 2 * np.pi, NTHETA, endpoint=False))
SHOTS   = int(os.environ.get("SPARK_SHOTS", 15000))
NBOOT   = int(os.environ.get("SPARK_BOOT", 500))
BACKEND = os.environ.get("SPARK_BACKEND", "clean")
IQM_URL = os.environ.get("IQM_URL", "https://cocos.resonance.meetiqm.com/spark")
CKPT    = os.environ.get("SPARK_CKPT", "spark_v7_ckpt.json")
LAYOUT  = os.environ.get("SPARK_LAYOUT", "")          # e.g. "0,1,3,2,4" (logical 0..4 -> physical); empty = auto
CONFIGS = [float(c.split(":")[1]) for c in os.environ.get("SPARK_CONFIGS", f"b:{B_LARGE},b:{B_SMALL}").split(",")]
DD_MODE = os.environ.get("SPARK_DD", "pair")
DD_STRATEGY = os.environ.get("SPARK_DD_STRATEGY", "standard")
SEED    = 20261106
N       = 3                                           # modes
NQ      = N + 2                                       # 3 mode qubits + 2 ancillas
ANC     = (3, 4, 3, 4)                                # ancilla of each collision; reset before the 3rd and 4th
D1 = D2 = 1.0; CMAG = 1.0
ALPHA   = Parameter("a")                              # frame angle on mode qubit 2, a = -theta
SWEPT   = (0, 2)                                      # (source, target) of the swept link

def links(b, theta=0.0):
    """(source i, target j, g, phi) for each one-way link; target j is driven by source i with amplitude a = -g e^{-i phi}."""
    Z = [(2, 0, b), (2, 1, D1), (1, 0, D2), (0, 2, CMAG * np.exp(1j * theta))]
    return [(i, j, abs(a), -np.angle(-a)) for i, j, a in Z]

def drift(b, theta):
    """Drift matrix of the continuous cascaded Lindbladian (first moments)."""
    M = np.zeros((N, N), complex)
    for i, j, g, p in links(b, theta):
        M[j, i] += -g * np.exp(-1j * p); M[i, i] += -g / 2; M[j, j] += -g / 2
    return M

# ------------------- structured (U(1)) collision -------------------
def _two_level(B2):
    M = np.eye(4, dtype=complex); M[np.ix_([1, 2], [1, 2])] = B2; return M

def u1_collision(g, phi, dt):
    """(G on [i,j], W on [i,anc]) with G^dag W G = collision_unitary on the <=1 excitation subspace."""
    q = QuantumCircuit(3); q.append(UnitaryGate(collision_unitary(g, phi, dt)), [0, 1, 2])
    U = Operator(q).data; idx = [1, 2, 4]; B = U[np.ix_(idx, idx)]; vac = U[0, 0]
    K = 1j * logm(B / vac); u = np.array([K[2, 0], K[2, 1]]); s = np.linalg.norm(u); m = u.conj() / s
    G = _two_level(np.array([m.conj(), [-m[1], m[0]]]))
    W = _two_level(expm(-1j * np.array([[0, s], [s, 0]])))
    return G, W

def net_body(b, dt):
    """One Trotter step, symbolic in ALPHA (theta enters only the swept link, as a frame rotation on its target qubit)."""
    qc = QuantumCircuit(NQ); L = links(b, 0.0)
    for i, j, g, p in L:
        sw = (i, j) == SWEPT
        if sw: qc.rz(ALPHA, j)
        qc.append(UnitaryGate(coherent_bond_unitary(g, p, dt), label=f"h{i}{j}"), [i, j])
        if sw: qc.rz(-ALPHA, j)
    for n, ((i, j, g, p), anc) in enumerate(zip(L, ANC)):
        sw = (i, j) == SWEPT
        if n >= 2: qc.reset(anc)
        if sw: qc.rz(ALPHA, j)
        G, W = u1_collision(g, p, dt)
        qc.append(UnitaryGate(G, label="G"), [i, j]); qc.append(UnitaryGate(W, label="W"), [i, anc])
        qc.append(UnitaryGate(G.conj().T, label="Gd"), [i, j])
        if sw: qc.rz(-ALPHA, j)
    return qc

def tomo_circuits(b, dt):
    body = net_body(b, dt); circs = {}
    for k in range(N):
        for i in range(N):
            for basis in ("X", "Y"):
                qc = QuantumCircuit(NQ, NQ); qc.h(k); qc.compose(body, inplace=True)
                if basis == "Y":
                    qc.sdg(i)
                qc.h(i); qc.measure(range(NQ), range(NQ)); circs[f"{k}{i}{basis}"] = qc
    return circs

def self_check(b, dt):
    """Frame-rotated structured gates equal the direct theta-dependent gates on the <=1 excitation subspace."""
    worst = 0.0; idx = [s for s in range(2 ** NQ) if bin(s).count("1") <= 1]
    for th in THETAS[::6]:
        L0, L = links(b, 0.0), links(b, th)
        for n, ((i, j, g, p), (_, _, _, p0), anc) in enumerate(zip(L, L0, ANC)):
            sw = (i, j) == SWEPT
            for part in ("hop", "col"):
                a = QuantumCircuit(NQ); bq = QuantumCircuit(NQ)
                if part == "hop":
                    a.append(UnitaryGate(coherent_bond_unitary(g, p, dt)), [i, j])
                    if sw: bq.rz(-th, j)
                    bq.append(UnitaryGate(coherent_bond_unitary(g, p0, dt)), [i, j])
                    if sw: bq.rz(th, j)
                else:
                    a.append(UnitaryGate(collision_unitary(g, p, dt)), [i, j, anc])
                    G, W = u1_collision(g, p0, dt)
                    if sw: bq.rz(-th, j)
                    bq.append(UnitaryGate(G), [i, j]); bq.append(UnitaryGate(W), [i, anc]); bq.append(UnitaryGate(G.conj().T), [i, j])
                    if sw: bq.rz(th, j)
                A, B = Operator(a).data[np.ix_(idx, idx)], Operator(bq).data[np.ix_(idx, idx)]
                ph = np.vdot(B.ravel(), A.ravel()); ph /= abs(ph)
                worst = max(worst, float(np.abs(A - B * ph).max()))
    return worst

def step_map(b, theta, dt):
    """Exact post-selected one-step map A = <sigma_x> + i <sigma_y> of the ideal circuit (one-excitation block, vacuum-normalized)."""
    def blk(U, a, c):
        O = np.eye(N, dtype=complex); v = U[0, 0]
        O[np.ix_([a, c], [a, c])] = np.array([[U[1, 1], U[1, 2]], [U[2, 1], U[2, 2]]]) / v; return O
    T = np.eye(N, dtype=complex); L = links(b, theta)
    for i, j, g, p in L: T = blk(coherent_bond_unitary(g, p, dt), i, j) @ T
    for i, j, g, p in L:
        G, W = u1_collision(g, p, dt); s = np.arccos(min(1.0, abs(W[1, 1]))); K = np.eye(N, dtype=complex); K[i, i] = np.cos(s)
        T = blk(G.conj().T, i, j) @ K @ blk(G, i, j) @ T
    return T

# --------------------------- backends -----------------------------
def odra_noise():
    """Odra calibration of 24.09.2026 (K. Swiecicki) + operation times from A. Gnatowski (04.08)."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error, ReadoutError
    T1, T2 = 16.34e-6, 4.41e-6
    nm = NoiseModel(basis_gates=["r", "cz"])
    nm.add_all_qubit_quantum_error(thermal_relaxation_error(T1, T2, 20e-9).compose(depolarizing_error(1.2e-3, 1)), ["r"])
    e1 = thermal_relaxation_error(T1, T2, 60e-9)
    nm.add_all_qubit_quantum_error(e1.tensor(e1).compose(depolarizing_error(8.8e-3, 2)), ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - 0.0203, 0.0203], [0.0203, 1 - 0.0203]]))
    return nm, T1, T2

STAR = [(0, 2), (2, 0), (1, 2), (2, 1), (2, 3), (3, 2), (2, 4), (4, 2)]

def get_backend():
    if BACKEND in ("clean", "sim"):
        from qiskit_aer import AerSimulator
        from qiskit.transpiler import CouplingMap
        kw = dict(basis_gates=["r", "cz", "reset", "measure", "rz"], coupling_map=CouplingMap(STAR))
        if BACKEND == "sim":
            from qiskit_aer.noise import RelaxationNoisePass
            from qiskit.circuit import Delay
            nm, T1, T2 = odra_noise()
            post = RelaxationNoisePass(t1s=[T1] * 5, t2s=[T2] * 5, dt=1e-9, op_types=[Delay])
            sim = AerSimulator(method="density_matrix", noise_model=nm, seed_simulator=SEED)
        else:
            post = None; sim = AerSimulator(method="density_matrix", seed_simulator=SEED)
        return sim, kw, post
    if BACKEND == "iqm":
        from iqm.qiskit_iqm import IQMProvider
        backend = IQMProvider(IQM_URL).get_backend()
        return backend, dict(backend=backend), None
    raise ValueError(f"unknown backend {BACKEND} (clean, sim or iqm)")

def compile_config(b, dt, runner_kw):
    """Transpile the 18 symbolic circuits ONCE (same skeleton for every phase)."""
    kw = dict(runner_kw); kw.update(optimization_level=3, seed_transpiler=SEED)
    if LAYOUT:
        kw["initial_layout"] = [int(x) for x in LAYOUT.split(",")]
    return {key: transpile(c, **kw) for key, c in tomo_circuits(b, dt).items()}

def skeleton(qc):
    return [(ins.operation.name, tuple(qc.find_bit(q).index for q in ins.qubits)) for ins in qc.data
            if ins.operation.name not in ("rz", "delay", "barrier", "r")]

def describe(tq):
    ops = [dict(c.count_ops()) for c in tq.values()]
    return {"cz_mean": float(np.mean([o.get("cz", 0) for o in ops])),
            "reset_mean": float(np.mean([o.get("reset", 0) for o in ops])),
            "depth_mean": float(np.mean([c.depth() for c in tq.values()])),
            "layouts": sorted({str(c.layout.final_index_layout()) if c.layout else "none" for c in tq.values()}),
            "initial_layouts": sorted({str(c.layout.initial_index_layout()) if c.layout else "none" for c in tq.values()})}

def dd_options(dd):
    """circuit-compilation options of the IQM client for the arm dd in ("on", "off"); None for simulators."""
    if BACKEND != "iqm":
        return {}
    from iqm.iqm_client import CircuitCompilationOptions, DDMode, DDStrategy, STANDARD_DD_STRATEGY
    if dd == "off":
        return dict(circuit_compilation_options=CircuitCompilationOptions(dd_mode=DDMode.DISABLED))
    strat = STANDARD_DD_STRATEGY if DD_STRATEGY == "standard" else DDStrategy(gate_sequences=[(2, "XX", "center")])
    return dict(circuit_compilation_options=CircuitCompilationOptions(dd_mode=DDMode.ENABLED, dd_strategy=strat))

def run_phase(backend, tq, theta, post, dd="off"):
    bound = {k: c.assign_parameters({ALPHA: -theta}) for k, c in tq.items()}
    if post is not None:
        bound = {k: post(c) for k, c in bound.items()}
    res = backend.run(list(bound.values()), shots=SHOTS, **dd_options(dd)).result()
    return {k: res.get_counts(n) for n, k in enumerate(bound)}

# ----------------------- reconstruction (as v5/v6) -------------------
def _sigma_cond(counts, i, nq):
    tot = sum(counts.values()); s = 0
    for bit, c in counts.items():
        q = bit.replace(" ", "")[::-1]
        if all(q[r] == "0" for r in range(nq) if r != i):
            s += c * (1 if q[i] == "0" else -1)
    return s / max(tot, 1)

def measured_A(counts, nq=NQ):
    A = np.zeros((N, N), complex)
    for k in range(N):
        for i in range(N):
            A[i, k] = _sigma_cond(counts[f"{k}{i}X"], i, nq) + 1j * _sigma_cond(counts[f"{k}{i}Y"], i, nq)
    return A

def reconstruct_M(counts, nq, dt):
    return logm(measured_A(counts, nq)) / dt

def track_braid(Ms):
    lam = np.linalg.eigvals(Ms[0]); lam = lam[np.argsort(lam.imag)]; traj = [lam]
    for M in Ms[1:]:
        e = np.linalg.eigvals(M); _, c = linear_sum_assignment(np.abs(lam[:, None] - e[None, :]))
        lam = e[c]; traj.append(lam)
    traj = np.array(traj)
    _, c = linear_sum_assignment(np.abs(traj[-1][:, None] - traj[0][None, :]))
    return traj, tuple(int(x) for x in c)

def cycle_type(p):
    seen, lens = set(), []
    for s in range(len(p)):
        if s in seen: continue
        n, j = 0, s
        while j not in seen:
            seen.add(j); j = p[j]; n += 1
        lens.append(n)
    return {(1, 1, 1): "identity", (2, 1): "transposition", (3,): "3-cycle"}[tuple(sorted(lens, reverse=True))]

def damping_offsets(Ms, b, dt):
    """Primary analysis (registered): real diagonal offsets delta_m = mean_theta Re(Mref_mm - M_mm), minus their mean,
    where Mref = log(step_map)/dt of the ideal circuit. Removes mode-dependent extra damping, keeps the uniform shift."""
    Mr = [logm(step_map(b, th, dt)) / dt for th in THETAS]
    d = np.real(np.mean([np.diag(r) - np.diag(m) for r, m in zip(Mr, Ms)], axis=0)); return d - d.mean()

def _resample(pre, rng, order):
    return [{key: dict(zip(bits, rng.multinomial(n, p))) for key, (bits, p, n) in pre[o].items()} for o in order]

def _prep(phase_counts):
    pre = []
    for pc in phase_counts:
        d = {}
        for key in pc:
            bits = list(pc[key].keys()); p = np.array([pc[key][x] for x in bits], float)
            d[key] = (bits, p / p.sum(), int(p.sum()))
        pre.append(d)
    return pre

def bootstrap(phase_counts, nq, dt, rng, shuffle=False, corr=None):
    """Shot-level bootstrap. shuffle=True: phases permuted in every replicate (null model: no dependence on theta).
    corr=(b_ref, phase_counts_ref): damping offsets re-estimated on each replicate from the reference configuration."""
    pre = _prep(phase_counts); preR = _prep(corr[1]) if corr else None
    tallies = {"identity": 0, "transposition": 0, "3-cycle": 0, "failed": 0}
    for _ in range(NBOOT):
        try:
            order = rng.permutation(len(pre)) if shuffle else range(len(pre))
            Ms = [reconstruct_M(c, nq, dt) for c in _resample(pre, rng, order)]
            if corr:
                MR = [reconstruct_M(c, nq, dt) for c in _resample(preR, rng, range(len(preR)))]
                d = damping_offsets(MR, corr[0], dt); Ms = [m + np.diag(d) for m in Ms]
            tallies[cycle_type(track_braid(Ms)[1])] += 1
        except Exception:
            tallies["failed"] += 1
    return {k: v / NBOOT for k, v in tallies.items()}

def wilson(p, n, z=1.96):
    den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def expected_class(b, dt):
    """Class of the ideal circuit (exact one-step maps at the 19 phases) and of the continuous drift (dense loop)."""
    c_step = cycle_type(track_braid([logm(step_map(b, th, dt)) / dt for th in THETAS])[1])
    c_cont = cycle_type(track_braid([drift(b, th) for th in np.linspace(0, 2 * np.pi, 721)])[1])
    return c_step, c_cont

# ------------------------------ main ------------------------------
def _json_default(o):
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o).__name__)

def save_ckpt(d):
    with open(CKPT + ".tmp", "w") as f:
        json.dump(d, f, default=_json_default)
    os.replace(CKPT + ".tmp", CKPT)

def arms():
    return {"pair": ["on", "off"], "on": ["on"], "off": ["off"]}[DD_MODE]

def tag_of(b, dd):
    return f"net:b={b}:dt={DT}:dd={dd}"

def main():
    import qiskit
    err = max(self_check(b, DT) for b in CONFIGS)
    print(f"=== art-perm v7 | backend={BACKEND} | b={CONFIGS} | dt={DT} | DD={DD_MODE}/{DD_STRATEGY} | {NTHETA} phases x 18 x {SHOTS} shots")
    print(f"    self-check: frame-rotated structured gates vs direct gates on the <=1 excitation subspace: {err:.1e}")
    assert err < 1e-9, "self-check failed"
    for b in CONFIGS:
        print(f"    expected class at b={b}: circuit (exact one-step maps) {expected_class(b, DT)[0]}, continuous drift {expected_class(b, DT)[1]}")
    backend, kw, post = get_backend()
    ckpt = json.load(open(CKPT)) if os.path.exists(CKPT) else {}
    ckpt.setdefault("_meta", {}).update({"package": "v7", "backend": BACKEND, "ntheta": NTHETA, "shots": SHOTS, "dt": DT,
        "seed_transpiler": SEED, "layout_request": LAYOUT or "auto", "configs_b": CONFIGS, "dd_mode": DD_MODE, "dd_strategy": DD_STRATEGY,
        "qiskit": qiskit.__version__, "python": platform.python_version(), "numpy": np.__version__, "self_check": err})
    try:
        import scipy, iqm.iqm_client as _ic
        ckpt["_meta"].update({"scipy": scipy.__version__, "iqm_client": getattr(_ic, "__version__", "?")})
    except Exception:
        pass
    comp = {b: compile_config(b, DT, kw) for b in CONFIGS}
    sk0 = {k: skeleton(c.assign_parameters({ALPHA: 0.1})) for k, c in comp[CONFIGS[0]].items()}
    same_b = all(skeleton(c.assign_parameters({ALPHA: 0.1})) == sk0[k] for b in CONFIGS[1:] for k, c in comp[b].items())
    print(f"    same compiled skeleton (CZ, reset, measure) for all b: {same_b}")
    ckpt["_meta"]["same_skeleton_all_b"] = same_b
    for b in CONFIGS:                                          # groups run one after the other (priority order)
        tq = comp[b]
        sk = {k: skeleton(c.assign_parameters({ALPHA: 0.1})) == skeleton(c.assign_parameters({ALPHA: 2.3})) for k, c in tq.items()}
        desc = dict(describe(tq), fixed_skeleton=all(sk.values()))
        print(f"\n--- b={b}: CZ/circuit {desc['cz_mean']:.0f}, resets {desc['reset_mean']:.0f}, depth {desc['depth_mean']:.0f}, "
              f"layout {desc['layouts']}, same skeleton for all phases: {desc['fixed_skeleton']}")
        for dd in arms():
            ckpt.setdefault(tag_of(b, dd), {})["compiled"] = desc
        save_ckpt(ckpt)
        for n, th in enumerate(THETAS):                         # paired: phase n of every arm before phase n+1
            for dd in arms():
                entry = ckpt[tag_of(b, dd)]
                if str(n) in entry: continue
                t0 = time.time()
                entry[str(n)] = run_phase(backend, tq, th, post, dd)
                entry.setdefault("_timestamps", {})[str(n)] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_ckpt(ckpt)
                print(f"  b={b} dd={dd} theta[{n:2d}]={th:.3f} measured + checkpointed ({time.time() - t0:.0f} s)", flush=True)
    analyse(ckpt)

def amplitude_scale(pcs, b, dt):
    """least-squares factor between the measured A and the ideal one-step map of the circuit, averaged over phases"""
    s = []
    for th, pc in zip(THETAS, pcs):
        A = measured_A(pc); B = step_map(b, th, dt)
        s.append(float(np.real(np.vdot(B, A)) / np.real(np.vdot(B, B))))
    return float(np.mean(s))

def want_of(b):
    """intended class = class of the ideal circuit at this b (registered in README_v7.md)"""
    return expected_class(b, DT)[0]

def analyse(ckpt):
    rng = np.random.default_rng(SEED)
    chance = {"3-cycle": 2 / 6, "transposition": 3 / 6, "identity": 1 / 6}
    results = {}; done = {}
    for b in CONFIGS:
        for dd in arms():
            entry = ckpt.get(tag_of(b, dd), {})
            if all(str(n) in entry for n in range(NTHETA)): done[(b, dd)] = [entry[str(n)] for n in range(NTHETA)]
    for (b, dd), pcs in done.items():
        tag = tag_of(b, dd); w = want_of(b); ref = (B_LARGE, dd)
        if ref not in done:
            print(f"{tag}: the b={B_LARGE} run of the same arm is missing, so the primary (damping-corrected) analysis is skipped")
            continue
        # PRIMARY (registered): the b = B_LARGE run is the calibration run and is analysed raw (as in v5/v6); the b = B_SMALL run is
        # corrected with the damping offsets delta estimated from the b = B_LARGE run of the same arm (re-estimated on every bootstrap
        # replicate). SECONDARY: the other option for each run (raw for B_SMALL, self-corrected for B_LARGE).
        Ms = [reconstruct_M(pc, NQ, DT) for pc in pcs]; MR = [reconstruct_M(pc, NQ, DT) for pc in done[ref]]
        dcal = damping_offsets(MR, B_LARGE, DT)
        if b == B_SMALL:
            delta = dcal; corr = (B_LARGE, done[ref]); sec_name = "raw"
            traw, praw = track_braid(Ms); braw = bootstrap(pcs, NQ, DT, rng)
        else:
            delta = np.zeros(N); corr = None; sec_name = "self-corrected"
            traw, praw = track_braid([m + np.diag(dcal) for m in Ms]); braw = bootstrap(pcs, NQ, DT, rng, corr=(B_LARGE, done[ref]))
        traj, perm = track_braid([m + np.diag(delta) for m in Ms])
        boot = bootstrap(pcs, NQ, DT, rng, corr=corr)
        null = bootstrap(pcs, NQ, DT, rng, shuffle=True, corr=corr)
        lo, hi = wilson(boot[w], NBOOT); sc = amplitude_scale(pcs, b, DT)
        r = dict(b=b, dd=dd, want=w, delta=delta, perm=perm, type=cycle_type(perm), boot=boot, null_shuffled_theta=null, ci=(lo, hi),
                 amplitude_scale=sc, significant_vs_chance=lo > chance[w], significant_vs_shuffle=lo > null[w], success=boot[w] >= 0.95,
                 secondary=sec_name, secondary_perm=praw, secondary_type=cycle_type(praw), secondary_boot=braw, traj=traj)
        results[tag] = r
        print(f"\n{tag}: PRIMARY point {perm} = {cycle_type(perm)} (want {w}); delta {np.round(delta, 3)}; amplitude scale s = {sc:.3f}")
        print("   bootstrap: " + ", ".join(f"{k} {v:.3f}" for k, v in boot.items()))
        print("   null (shuffled theta): " + ", ".join(f"{k} {v:.3f}" for k, v in null.items()))
        print(f"   P({w}) = {boot[w]:.3f}, 95% [{lo:.3f}, {hi:.3f}] vs chance {chance[w]:.3f}, vs shuffled {null[w]:.3f}; criterion P >= 0.95: {boot[w] >= 0.95}")
        print(f"   secondary ({sec_name}): point {cycle_type(praw)}; " + ", ".join(f"{k} {v:.3f}" for k, v in braw.items()))
    ckpt["_analysis"] = {t: {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items() if k != "traj"} for t, r in results.items()}
    save_ckpt(ckpt)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        COL = ["#D55E00", "#0072B2", "#009E73"]; LS = ["-", "--", ":"]; MK = ["o", "s", "^"]
        fig, axs = plt.subplots(1, max(1, len(results)), figsize=(3.4 * max(1, len(results)), 3.0), sharey=True)
        for ax, (tag, r) in zip(np.atleast_1d(axs), results.items()):
            for k in range(N):
                ax.plot(np.array(THETAS) / np.pi, -r["traj"][:, k].imag, color=COL[k], ls=LS[k], marker=MK[k], ms=3)
            ax.set_title(f"{tag}\n{r['type']}, P={r['boot'][r['want']]:.2f}, s={r['amplitude_scale']:.2f}", fontsize=7)
            ax.set_xlabel(r"$\theta/\pi$")
        np.atleast_1d(axs)[0].set_ylabel(r"$-\mathrm{Im}\,\lambda_k$")
        fig.tight_layout(); fig.savefig("spark_v7_result.png", dpi=150); print("\nsaved spark_v7_result.png")
    except Exception as e:
        print("(plot skipped:", e, ")")

if __name__ == "__main__":
    main()
