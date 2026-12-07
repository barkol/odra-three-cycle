"""
QEC4QEA / art-perm -- package v6 for IQM Spark "Odra" (N = 3): v5 circuits with and without dynamical decoupling (DD).

What is new with respect to v5 (everything else is unchanged, including the circuits, the seed, the layout request and the analysis):
  1. Server-side dynamical decoupling. The circuits are IDENTICAL in the two arms; only the circuit-compilation option of the
     IQM client differs: dd_mode ENABLED (arm "on") or DISABLED (arm "off"). DD pulses are inserted by the IQM server into
     the idle windows of the pulse schedule, so the circuits sent to the device contain no delay gates and the fixed pulse
     skeleton of v5 is preserved.
  2. Paired design. For each configuration the two arms are measured phase by phase in alternation (phase 0 on, phase 0 off,
     phase 1 on, ...), so calibration drift between the arms is a common-mode effect.
  3. Shorter budget. Default 15 000 shots (v5: 30 000), configurations target:0.5 and control:0.5 only (optional target:0.15).
     Order of priority when time is short: target on/off, then control on/off, then target 0.15 on/off. A pair is complete only
     when all 19 phases of both arms are done.

Run:
  SPARK_BACKEND=iqm IQM_URL=<cocos URL> python run_spark_v6.py
Environment variables (defaults): SPARK_DD=pair (pair | on | off), SPARK_DD_STRATEGY=standard (standard | xx),
SPARK_CONFIGS=target:0.5,control:0.5, SPARK_SHOTS=15000, SPARK_NTHETA=19, SPARK_BOOT=500, SPARK_CKPT=spark_v6_ckpt.json.
SPARK_DD_STRATEGY=xx uses only the two-pulse XX echo in windows of at least two PRX durations; "standard" is the strategy
shipped with iqm-client (9-, 5- and 2-pulse sequences chosen by window length).
"""
import os, json, time, platform
import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import linear_sum_assignment
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from iqm_spark_circuit import coherent_bond_unitary, collision_unitary, _bonds, N

# ----------------------------- CONFIG -----------------------------
DT_MAIN = float(os.environ.get("SPARK_DT", 0.5))
NTHETA  = int(os.environ.get("SPARK_NTHETA", 19))
THETAS  = list(np.linspace(0, 2 * np.pi, NTHETA, endpoint=False))
SHOTS   = int(os.environ.get("SPARK_SHOTS", 15000))
NBOOT   = int(os.environ.get("SPARK_BOOT", 500))
BACKEND = os.environ.get("SPARK_BACKEND", "clean")
IQM_URL = os.environ.get("IQM_URL", "https://cocos.resonance.meetiqm.com/spark")
CKPT    = os.environ.get("SPARK_CKPT", "spark_v6_ckpt.json")
LAYOUT  = os.environ.get("SPARK_LAYOUT", "")          # e.g. "0,1,3,2,4" (logical 0..4 -> physical); empty = auto
CONFIGS = [(c.split(":")[0], float(c.split(":")[1])) for c in
           os.environ.get("SPARK_CONFIGS", f"target:{DT_MAIN},control:{DT_MAIN}").split(",")]
DD_MODE = os.environ.get("SPARK_DD", "pair")
DD_STRATEGY = os.environ.get("SPARK_DD_STRATEGY", "standard")
SEED    = 20260925
D_CTRL  = 2.0
NQ      = N + 2                                       # 3 ring qubits + 2 ancillas (one reset per step)
ALPHA   = Parameter("a")                              # frame angle on ring qubit 2, a = -theta

def detunings(kind):
    return np.array([-D_CTRL, 0.0, D_CTRL]) if kind == "control" else np.zeros(N)

def cascaded_drift(theta, cmag=1.0):
    M = np.zeros((N, N), dtype=complex)
    for i, j, g, phi in ((1, 0, 1.0, np.pi), (2, 1, 1.0, np.pi), (0, 2, cmag, -(theta + np.pi))):
        M[j, i] += -g * np.exp(-1j * phi); M[i, i] += -g / 2; M[j, j] += -g / 2
    return M

def ideal_drift(theta, kind):
    return cascaded_drift(theta) + np.diag(-1j * detunings(kind))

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

def ring_body(kind, dt):
    """One Trotter step, symbolic in ALPHA; theta-independent gates are fixed unitaries."""
    qc = QuantumCircuit(NQ)
    for q, d in enumerate(detunings(kind)):
        if d != 0.0:
            qc.rz(-d * dt, q)
    b = _bonds(0.0)                                   # reference theta = 0
    (i1, j1, g1, p1), (i2, j2, g2, p2), (i3, j3, g3, p3) = b
    qc.append(UnitaryGate(coherent_bond_unitary(g1, p1, dt), label="h10"), [i1, j1])
    qc.append(UnitaryGate(coherent_bond_unitary(g2, p2, dt), label="h21"), [i2, j2])
    qc.rz(ALPHA, 2); qc.append(UnitaryGate(coherent_bond_unitary(g3, p3, dt), label="h02"), [i3, j3]); qc.rz(-ALPHA, 2)
    for n, ((i, j, g, p), anc) in enumerate(zip(b, (N, N + 1, N))):
        if n == 2:
            qc.reset(N)                               # the single reset: ancilla 3 is reused
            qc.rz(ALPHA, 2)
        G, W = u1_collision(g, p, dt)
        qc.append(UnitaryGate(G, label="G"), [i, j]); qc.append(UnitaryGate(W, label="W"), [i, anc])
        qc.append(UnitaryGate(G.conj().T, label="Gd"), [i, j])
        if n == 2:
            qc.rz(-ALPHA, 2)
    return qc

def tomo_circuits(kind, dt):
    body = ring_body(kind, dt); circs = {}
    for k in range(N):
        for i in range(N):
            for basis in ("X", "Y"):
                qc = QuantumCircuit(NQ, NQ); qc.h(k); qc.compose(body, inplace=True)
                if basis == "Y":
                    qc.sdg(i)
                qc.h(i); qc.measure(range(NQ), range(NQ)); circs[f"{k}{i}{basis}"] = qc
    return circs

def self_check(dt):
    """Bound circuit equals the v4 construction on the <=1 excitation subspace (unitary part, no reset)."""
    from qiskit.quantum_info import Operator as Op
    worst = 0.0
    for th in THETAS[::6]:
        for n, ((i, j, g, p), anc) in enumerate(zip(_bonds(th), (N, N + 1, N))):
            a = QuantumCircuit(NQ); a.append(UnitaryGate(collision_unitary(g, p, dt)), [i, j, anc])
            G, W = u1_collision(g, _bonds(0.0)[n][3], dt)                # reference phase theta = 0
            bq = QuantumCircuit(NQ)
            if (i, j) == (0, 2): bq.rz(-th, 2)
            bq.append(UnitaryGate(G), [i, j]); bq.append(UnitaryGate(W), [i, anc]); bq.append(UnitaryGate(G.conj().T), [i, j])
            if (i, j) == (0, 2): bq.rz(th, 2)
            A, B = Op(a).data, Op(bq).data; idx = [s for s in range(2 ** NQ) if bin(s).count("1") <= 1]
            A, B = A[np.ix_(idx, idx)], B[np.ix_(idx, idx)]; ph = np.vdot(B.ravel(), A.ravel()); ph /= abs(ph)
            worst = max(worst, float(np.abs(A - B * ph).max()))
    return worst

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
        from qiskit.transpiler import CouplingMap, InstructionDurations
        durs = InstructionDurations([("r", None, 20), ("rz", None, 0), ("cz", None, 60), ("reset", None, 1572),
                                     ("measure", None, 1072)], dt=1e-9)
        kw = dict(basis_gates=["r", "cz", "reset", "measure", "rz"], coupling_map=CouplingMap(STAR),
                  scheduling_method="alap", instruction_durations=durs)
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

def compile_config(kind, dt, runner_kw):
    """Transpile the 18 symbolic circuits ONCE (same skeleton for every phase)."""
    kw = dict(runner_kw); kw.update(optimization_level=3, seed_transpiler=SEED)
    if LAYOUT:
        kw["initial_layout"] = [int(x) for x in LAYOUT.split(",")]
    try:
        return {key: transpile(c, **kw) for key, c in tomo_circuits(kind, dt).items()}
    except TypeError:                                    # newer qiskit: no scheduling arguments in transpile (simulator paths only)
        kw = {k: v for k, v in kw.items() if k not in ("scheduling_method", "instruction_durations")}
        return {key: transpile(c, **kw) for key, c in tomo_circuits(kind, dt).items()}

def skeleton(qc):
    return [(ins.operation.name, tuple(qc.find_bit(q).index for q in ins.qubits)) for ins in qc.data
            if ins.operation.name not in ("rz", "delay", "barrier")]

def describe(tq):
    ops = [dict(c.count_ops()) for c in tq.values()]
    return {"cz_mean": float(np.mean([o.get("cz", 0) for o in ops])),
            "reset_mean": float(np.mean([o.get("reset", 0) for o in ops])),
            "depth_mean": float(np.mean([c.depth() for c in tq.values()])),
            "layouts": sorted({str(c.layout.final_index_layout()) if c.layout else "none" for c in tq.values()})}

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

# ----------------------- reconstruction (as v4) -------------------
def _sigma_cond(counts, i, nq):
    tot = sum(counts.values()); s = 0
    for bit, c in counts.items():
        b = bit.replace(" ", "")[::-1]
        if all(b[q] == "0" for q in range(nq) if q != i):
            s += c * (1 if b[i] == "0" else -1)
    return s / max(tot, 1)

def reconstruct_M(counts, nq, dt):
    A = np.zeros((N, N), complex)
    for k in range(N):
        for i in range(N):
            A[i, k] = _sigma_cond(counts[f"{k}{i}X"], i, nq) + 1j * _sigma_cond(counts[f"{k}{i}Y"], i, nq)
    return logm(A) / dt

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

def bootstrap(phase_counts, nq, dt, rng, shuffle=False):
    """Shot-level bootstrap; with shuffle=True the phases are permuted in every replicate (null model:
    no dependence on theta)."""
    keys = list(phase_counts[0].keys()); pre = []
    for pc in phase_counts:
        d = {}
        for key in keys:
            bits = list(pc[key].keys()); p = np.array([pc[key][b] for b in bits], float)
            d[key] = (bits, p / p.sum(), int(p.sum()))
        pre.append(d)
    tallies = {"identity": 0, "transposition": 0, "3-cycle": 0, "failed": 0}
    for _ in range(NBOOT):
        try:
            order = rng.permutation(len(pre)) if shuffle else range(len(pre))
            Ms = [reconstruct_M({key: dict(zip(bits, rng.multinomial(n, p))) for key, (bits, p, n) in pre[o].items()}, nq, dt)
                  for o in order]
            tallies[cycle_type(track_braid(Ms)[1])] += 1
        except Exception:
            tallies["failed"] += 1
    return {k: v / NBOOT for k, v in tallies.items()}

def wilson(p, n, z=1.96):
    den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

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

def tag_of(kind, dt, dd):
    return f"{kind}:dt={dt}:dd={dd}"

def main():
    import qiskit
    err = max(self_check(dt) for _, dt in CONFIGS)
    print(f"=== art-perm v6 | backend={BACKEND} | configs={CONFIGS} | DD={DD_MODE}/{DD_STRATEGY} | {NTHETA} phases x 18 x {SHOTS} shots")
    print(f"    self-check: structured collisions vs v4 unitaries on the <=1 excitation subspace: {err:.1e}")
    assert err < 1e-9, "self-check failed"
    backend, kw, post = get_backend()
    ckpt = json.load(open(CKPT)) if os.path.exists(CKPT) else {}
    ckpt.setdefault("_meta", {}).update({"package": "v6", "backend": BACKEND, "ntheta": NTHETA, "shots": SHOTS,
        "seed_transpiler": SEED, "layout_request": LAYOUT or "auto", "configs": CONFIGS, "dd_mode": DD_MODE, "dd_strategy": DD_STRATEGY,
        "qiskit": qiskit.__version__, "python": platform.python_version(), "numpy": np.__version__, "self_check": err})
    try:
        import scipy, iqm.iqm_client as _ic
        ckpt["_meta"].update({"scipy": scipy.__version__, "iqm_client": getattr(_ic, "__version__", "?")})
    except Exception:
        pass
    for kind, dt in CONFIGS:                                   # groups run one after the other (priority order)
        tq = compile_config(kind, dt, kw)                      # one compilation, shared by both arms
        sk = {k: skeleton(c.assign_parameters({ALPHA: 0.1})) == skeleton(c.assign_parameters({ALPHA: 2.3})) for k, c in tq.items()}
        desc = dict(describe(tq), fixed_skeleton=all(sk.values()))
        c = desc
        print(f"\n--- {kind}:dt={dt}: CZ/circuit {c['cz_mean']:.0f}, resets {c['reset_mean']:.0f}, depth {c['depth_mean']:.0f}, "
              f"layout {c['layouts']}, same skeleton for all phases: {c['fixed_skeleton']}")
        for dd in arms():
            ckpt.setdefault(tag_of(kind, dt, dd), {})["compiled"] = desc
        save_ckpt(ckpt)
        for n, th in enumerate(THETAS):                         # paired: phase n of every arm before phase n+1
            for dd in arms():
                entry = ckpt[tag_of(kind, dt, dd)]
                if str(n) in entry: continue
                t0 = time.time()
                entry[str(n)] = run_phase(backend, tq, th, post, dd)
                entry.setdefault("_timestamps", {})[str(n)] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_ckpt(ckpt)
                print(f"  {kind} dt={dt} dd={dd} theta[{n:2d}]={th:.3f} measured + checkpointed ({time.time() - t0:.0f} s)", flush=True)
    analyse(ckpt)

def amplitude_scale(pcs, dt, kind):
    """least-squares factor between the measured A=<sx>+i<sy> and the ideal exp(M_ideal dt), averaged over phases"""
    s = []
    for th, pc in zip(THETAS, pcs):
        A = np.zeros((N, N), complex)
        for k in range(N):
            for i in range(N):
                A[i, k] = _sigma_cond(pc[f"{k}{i}X"], i, NQ) + 1j * _sigma_cond(pc[f"{k}{i}Y"], i, NQ)
        B = expm(ideal_drift(th, kind) * dt)
        s.append(float(np.real(np.vdot(B, A)) / np.real(np.vdot(B, B))))
    return float(np.mean(s))

def analyse(ckpt):
    rng = np.random.default_rng(SEED)
    want = {"target": "3-cycle", "control": "identity"}
    chance = {"3-cycle": 2 / 6, "identity": 1 / 6}
    results = {}
    for kind, dt in CONFIGS:
        for dd in arms():
            tag = tag_of(kind, dt, dd); entry = ckpt.get(tag, {})
            if not all(str(n) in entry for n in range(NTHETA)):
                print(f"{tag}: incomplete, skipped"); continue
            pcs = [entry[str(n)] for n in range(NTHETA)]
            traj, perm = track_braid([reconstruct_M(pc, NQ, dt) for pc in pcs])
            boot = bootstrap(pcs, NQ, dt, rng); null = bootstrap(pcs, NQ, dt, rng, shuffle=True)
            w = want[kind]; lo, hi = wilson(boot[w], NBOOT)
            sc = amplitude_scale(pcs, dt, kind)
            results[tag] = dict(perm=perm, type=cycle_type(perm), boot=boot, null_shuffled_theta=null, ci=(lo, hi), amplitude_scale=sc,
                                significant_vs_chance=lo > chance[w], significant_vs_shuffle=lo > null[w], traj=traj)
            print(f"\n{tag}: point {perm} = {cycle_type(perm)} (want {w}); amplitude scale s = {sc:.3f}")
            print("   bootstrap: " + ", ".join(f"{k} {v:.3f}" for k, v in boot.items()))
            print("   null (shuffled theta): " + ", ".join(f"{k} {v:.3f}" for k, v in null.items()))
            print(f"   P({w}) = {boot[w]:.3f}, 95% [{lo:.3f}, {hi:.3f}] vs chance {chance[w]:.3f}, vs shuffled {null[w]:.3f}")
    ckpt["_analysis"] = {t: {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items() if k != "traj"}
                         for t, r in results.items()}
    save_ckpt(ckpt)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        COL = ["#D55E00", "#0072B2", "#009E73"]; LS = ["-", "--", ":"]; MK = ["o", "s", "^"]
        fig, axs = plt.subplots(1, max(1, len(results)), figsize=(3.4 * max(1, len(results)), 3.0), sharey=True)
        for ax, (tag, r) in zip(np.atleast_1d(axs), results.items()):
            for k in range(N):
                ax.plot(np.array(THETAS) / np.pi, -r["traj"][:, k].imag, color=COL[k], ls=LS[k], marker=MK[k], ms=3)
            ax.set_title(f"{tag}\n{r['type']}, P={r['boot'][want[tag.split(':')[0]]]:.2f}, s={r['amplitude_scale']:.2f}", fontsize=7)
            ax.set_xlabel(r"$\theta/\pi$")
        np.atleast_1d(axs)[0].set_ylabel(r"$-\mathrm{Im}\,\lambda_k$")
        fig.tight_layout(); fig.savefig("spark_v6_result.png", dpi=150); print("\nsaved spark_v6_result.png")
    except Exception as e:
        print("(plot skipped:", e, ")")

if __name__ == "__main__":
    main()
