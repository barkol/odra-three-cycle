#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full qiskit circuit (with explicit mid-circuit reset()) for the analog non-Hermitian ring
monodromy on IQM Spark.  Realizes the cascaded Lindblad by Trotterization:
  each step = a coherent excitation-conserving unitary on the 3 ring qubits
            + for each bond, a collision unitary onto a fresh ancilla, then RESET(ancilla).
The feedback phase theta is a circuit parameter (a pump phase); sweeping it over an orbit gives
the EP_N monodromy.  All primitives (unitaries -> {PRX, CZ}, reset) are native on IQM Spark.
"""
import numpy as np
from scipy.linalg import expm
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate

N = 3
SM = np.array([[0, 1], [0, 0]], complex); SP = SM.T.conj()           # qubit lowering / raising

def _emb(g2, k, nq):
    """Embed a 1-qubit operator on qubit k (little-endian) in an nq-qubit space."""
    return np.kron(np.eye(2**(nq-1-k)), np.kron(g2, np.eye(2**k)))

def _bonds(theta, cmag=1.0):
    return [(1, 0, 1.0, np.pi), (2, 1, 1.0, np.pi), (0, 2, cmag, -(theta + np.pi))]

def coherent_bond_unitary(g, phi, dt):
    """2-qubit hopping exp(-i h dt), h = -(i/2) g (e^{-i phi} sp_1 sm_0 - h.c.) on qubits (i,j)."""
    term = np.exp(-1j*phi) * _emb(SP, 1, 2) @ _emb(SM, 0, 2)
    h = -0.5j * g * (term - term.conj().T)
    return expm(-1j * h * dt)                                         # 4x4, number-conserving

def collision_unitary(g, phi, dt):
    """3-qubit collision gate on [q_i, q_j, ancilla]: exp(-i theta_c (L sp_a + L^dag sm_a)),
    L = sqrt(g)(sm_i + e^{i phi} sm_j).  theta_c = sqrt(dt)."""
    L = np.sqrt(g) * (_emb(SM, 0, 3) + np.exp(1j*phi) * _emb(SM, 1, 3))   # qubits 0,1 = ring i,j
    spA, smA = _emb(SP, 2, 3), _emb(SM, 2, 3)                              # qubit 2 = ancilla
    G = L @ spA + L.conj().T @ smA
    return expm(-1j * np.sqrt(dt) * G)

def build_circuit(theta, nsteps=1, dt=0.05, cmag=1.0, measure=True):
    """Ring qubits 0,1,2 + collision ancilla 3.  Per step: per-bond 2-qubit coherent hopping
    (exploits excitation conservation -> shallow) + 3-qubit collision + explicit reset()."""
    qc = QuantumCircuit(N + 1, N if measure else 0)
    bonds = _bonds(theta, cmag)
    Ucoh = {(i, j): UnitaryGate(coherent_bond_unitary(g, phi, dt), label=f"h{i}{j}")
            for i, j, g, phi in bonds}
    Ucol = {(i, j): UnitaryGate(collision_unitary(g, phi, dt), label=f"c{i}{j}")
            for i, j, g, phi in bonds}
    for _ in range(nsteps):
        for i, j, g, phi in bonds:
            qc.append(Ucoh[(i, j)], [i, j])                     # coherent hopping (2-qubit)
        for i, j, g, phi in bonds:
            qc.append(Ucol[(i, j)], [i, j, N])                  # collision to ancilla (3-qubit)
            qc.reset(N)                                         # <-- native mid-circuit RESET
    if measure:
        qc.measure([0, 1, 2], [0, 1, 2])
    return qc

if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    from qiskit_aer import AerSimulator
    from qiskit.quantum_info import DensityMatrix
    sim = AerSimulator(method="density_matrix")

    qc = build_circuit(theta=0.7, nsteps=1)
    print("=== reset-based ring circuit (theta=0.7, one Trotter step) ===")
    print(f"qubits: {qc.num_qubits} (3 ring + 1 collision ancilla)")
    print(f"logical ops: {dict(qc.count_ops())}  (reset = one per bond per step)")

    # verify: the circuit dynamics (VALID state |1_0>) matches the qutip reset model
    try:
        import qutip as qt
        from iqm_spark_reservoir import reset_step, _ops
        nsteps, dt = 5, 0.05
        c = build_circuit(0.7, nsteps, dt, measure=False)
        c2 = QuantumCircuit(N + 1); c2.x(0); c2.compose(c, inplace=True); c2.save_density_matrix()
        rho = np.asarray(sim.run(c2).result().data(0)["density_matrix"])
        a_sm = [_emb(SM, k, N + 1) for k in range(N)]
        pop_c = np.array([np.trace(a_sm[k].conj().T @ a_sm[k] @ rho).real for k in range(N)])
        # qutip reference
        a, _ = _ops(); vac = qt.tensor([qt.basis(2, 0) for _ in range(N + 1)])
        rq = (a[0].dag()*vac)*(a[0].dag()*vac).dag()
        for _ in range(nsteps):
            rq = reset_step(rq, 0.7, dt)
        pop_q = np.array([qt.expect(a[k].dag()*a[k], rq).real for k in range(N)])
        print(f"\ncircuit vs qutip after {nsteps} steps (seed |1_0>): ring populations")
        print(f"  qiskit reset circuit: {np.round(pop_c, 4)}")
        print(f"  qutip reset model   : {np.round(pop_q, 4)}   ||diff||={np.linalg.norm(pop_c-pop_q):.1e}")
    except Exception as e:
        print("(dynamics verification skipped:", type(e).__name__, str(e)[:70], ")")

    # transpile to IQM Spark (Adonis star, native {r, cz}) -- spectral readout = ONE step
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    from iqm_spark_backend import ADONIS_COUPLING
    print("\n=== transpiled to IQM Spark (Adonis star, native {PRX, CZ}, ancilla=center) ===")
    for ns in [1, 2, 4]:
        tq = transpile(build_circuit(0.7, nsteps=ns), basis_gates=["r", "cz", "reset", "measure"],
                       coupling_map=CouplingMap(ADONIS_COUPLING), optimization_level=3,
                       initial_layout=[0, 1, 3, 2])                  # ring->spokes, ancilla->center
        ops = dict(tq.count_ops())
        print(f"  {ns} step(s): CZ={ops.get('cz',0):3d}, reset={ops.get('reset',0):2d}, "
              f"PRX={ops.get('r',0):3d}, depth={tq.depth():3d}")
    print("\n=> spectral MONODROMY readout needs ONE Trotter step per theta (reconstruct M(theta)")
    print("   by process tomography); full collapse dynamics needs more steps (deeper).")
    print("   Ready to run on IQM Spark via Pulla (iqm_spark_pulla.run_on_spark).")
