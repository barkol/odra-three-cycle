#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IQM Spark (5-qubit Adonis chip) backend model for the monodromy experiment.

The real fake backend `iqm.qiskit_iqm.fake_backends.IQMFakeAdonis` is blocked by the obsolete
qiskit-iqm package (needs `iqm-client[qiskit]` or `qiskit-iqm<18`), so we replicate it faithfully
with qiskit-aer using published IQM Spark specs:
  * 5 qubits, STAR topology (central qubit 2 coupled to spokes 0,1,3,4; spokes not inter-coupled),
  * native gate set {PRX (= qiskit `r`) , CZ},
  * T1~35 us, T2~15 us, 1q fidelity ~99.9%, CZ fidelity ~98.5%, readout ~98%.
Two regimes: `spark` (stock calibration) and `pulla` (pulse-level optimized -- shorter DRAG PRX
and calibrated Slepian CZ, from the qutip pulse simulation in monodromy_qutip.py).
"""
import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, thermal_relaxation_error,
                              depolarizing_error, ReadoutError)

# Adonis star: central qubit 2, spokes 0,1,3,4
ADONIS_COUPLING = [(0, 2), (2, 0), (1, 2), (2, 1), (2, 3), (3, 2), (2, 4), (4, 2)]
N_QUBITS = 5
CENTER = 2

SPARK_SPECS = dict(t1=35e-6, t2=15e-6, ro=0.02,
                   stock=dict(prx_dur=32e-9, cz_dur=100e-9, prx_infid=1e-3, cz_infid=0.015),
                   pulla=dict(prx_dur=12e-9, cz_dur=70e-9,  prx_infid=3e-4, cz_infid=0.006))

# Vendor-calibrated avg gate errors extracted from the official IQMFakeAdonis noise model
# (env `iqm`, qiskit-iqm 17.8): r=0.0017, cz=0.0279, readout=0.0278. This is the DEFAULT
# calibration -- noisier than the hand-built `stock`; Pulla pulse optimization is what brings
# it toward `pulla`. Applied all-qubit (pure depolarizing; avg gate error already folds in thermal).
REAL_VENDOR = dict(prx_infid=0.0017, cz_infid=0.0279, ro=0.0278)

def spark_noise_model(regime="stock"):
    """IQM-Spark noise model on native {r, cz}. regime='real' = vendor IQMFakeAdonis level."""
    if regime == "real":
        g = REAL_VENDOR; nm = NoiseModel(basis_gates=["r", "cz"])
        nm.add_all_qubit_quantum_error(depolarizing_error(g["prx_infid"], 1), ["r"])
        nm.add_all_qubit_quantum_error(depolarizing_error(g["cz_infid"], 2), ["cz"])
        nm.add_all_qubit_readout_error(
            ReadoutError([[1 - g["ro"], g["ro"]], [g["ro"], 1 - g["ro"]]]))
        return nm
    sp = SPARK_SPECS; g = sp[regime]; t1, t2 = sp["t1"], sp["t2"]
    nm = NoiseModel(basis_gates=["r", "cz"])
    e_r = thermal_relaxation_error(t1, t2, g["prx_dur"]).compose(depolarizing_error(g["prx_infid"], 1))
    e1 = thermal_relaxation_error(t1, t2, g["cz_dur"])
    e_cz = e1.tensor(e1).compose(depolarizing_error(g["cz_infid"], 2))
    nm.add_all_qubit_quantum_error(e_r, ["r"])
    nm.add_all_qubit_quantum_error(e_cz, ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - sp["ro"], sp["ro"]], [sp["ro"], 1 - sp["ro"]]]))
    return nm

def spark_backend(regime="spark", method="density_matrix"):
    """AerSimulator configured as IQM Spark (star coupling, native basis, regime noise)."""
    nm = spark_noise_model(regime)
    return AerSimulator(method=method, noise_model=nm), ADONIS_COUPLING, ["r", "cz"]

# 3-qubit dilation -> a connected LINE on the star: spoke-center-spoke = physical [0, 2, 1]
DILATION_LAYOUT = [0, 2, 1]        # logical (q0,q1,q2) -> physical (0=spoke, 2=center, 1=spoke)

if __name__ == "__main__":
    for r in ["stock", "pulla"]:
        nm = spark_noise_model(r)
        g = SPARK_SPECS[r]
        print(f"IQM Spark [{r:5s}]: PRX {g['prx_dur']*1e9:.0f} ns / infid {g['prx_infid']:.0e}, "
              f"CZ {g['cz_dur']*1e9:.0f} ns / infid {g['cz_infid']:.3f}, "
              f"T1={SPARK_SPECS['t1']*1e6:.0f}us T2={SPARK_SPECS['t2']*1e6:.0f}us")
    print(f"star coupling (center={CENTER}):", [(a, b) for a, b in ADONIS_COUPLING if a < b])
    print(f"dilation layout (3 qubits on the star line): logical->physical {DILATION_LAYOUT}")
