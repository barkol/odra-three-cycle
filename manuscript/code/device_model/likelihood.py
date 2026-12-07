"""Log-likelihood of the v6 counts for the parameters (zeta[4] kHz, delta[5] kHz, kappa). Templates are built once per kappa."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..', '..'))
_OUT = _os.path.join(_ROOT, 'manuscript', 'figures', 'data', 'device_model'); _os.makedirs(_OUT, exist_ok=True)
import json, pickle, time, numpy as np, odra_model as M
from qiskit_aer import AerSimulator
from run_spark_v6 import ALPHA, THETAS
D = json.load(open(f'{M.DATA}/spark_v6_ckpt.json'))
# circuits of run v6 as executed: compiled with qiskit 2.1.2 (the version of the run), stored as QPY
from qiskit import qpy as _qpy
_QD = _os.path.join(_ROOT, 'manuscript', 'data', 'v6_circuits_qiskit212')
TQ = {k: dict(zip(open(_os.path.join(_QD, f'v6_{k}.keys')).read().split('\n'), _qpy.load(open(_os.path.join(_QD, f'v6_{k}.qpy'), 'rb'))))
      for k in ('target', 'control')}
SIM = AerSimulator(method='density_matrix', max_parallel_experiments=0, max_parallel_threads=24)
CONF = [('target', 'on'), ('target', 'off'), ('control', 'on'), ('control', 'off')]
_tpl = {}
def templates(kappa):
    k = round(float(kappa), 4)
    if k not in _tpl:
        _tpl.clear(); _tpl[k] = {}
        for kind, dd in CONF:
            for key, qc in TQ[kind].items():
                _tpl[k][(kind, dd, key)] = M.noisy(qc, k, dd == 'on')
    return _tpl[k]
def qubits_of(qc):
    return [qc.find_bit(q).index for q in qc.data[-1].qubits]
def probs(zeta, delta, kappa, conf=CONF):
    T = templates(kappa); circs, binds, idx = [], [], []
    val = {'a': [-th for th in THETAS], **{f'z{i}': [zeta[i]] * len(THETAS) for i in range(4)},
           **{f'd{i}': [delta[i]] * len(THETAS) for i in range(5)}}
    for kind, dd in conf:
        for key in TQ[kind]:
            c = T[(kind, dd, key)]; circs.append(c); binds.append({p: val[p.name] for p in c.parameters})
            idx.append((kind, dd, key, qubits_of(c)))
    res = SIM.run(circs, shots=1, parameter_binds=binds).result(); out = {}; n = 0
    for kind, dd, key, qs in idx:
        for th_i in range(len(THETAS)):
            out[(kind, dd, th_i, key)] = M.apply_ro(np.asarray(res.data(n)['probabilities'], float), qs); n += 1
    return out
def loglik(zeta, delta, kappa, conf=CONF):
    P = probs(zeta, delta, kappa, conf); L = 0.0; n = 0
    for (kind, dd, th_i, key), p in P.items():
        cnt = D[f'{kind}:dt=0.5:dd={dd}'][str(th_i)][key]
        for s, c in cnt.items(): L += c * np.log(max(p[int(s, 2)], 1e-12)); n += c
    return L, n
if __name__ == '__main__':
    t = time.time(); templates(0.5); print('templates', round(time.time() - t, 1), 's')
    t = time.time(); L0, n = loglik([0] * 4, [0] * 5, 0.5); print('logL(0)', round(L0, 1), 'n', n, round(time.time() - t, 1), 's')
    t = time.time(); L1, _ = loglik([20] * 4, [0] * 5, 0.5); print('logL(zeta=20 kHz)', round(L1, 1), round(time.time() - t, 1), 's')
