"""Odra model with leakage (4.12.2026): ancilla (reset) qubits as qutrits, the rest as qubits, PyTorch on a GPU.
Physics as in fast_sim.py (agreement at p_L = 0 is checked by test_zgodnosci) plus:
- CZ: leakage channel |11> -> |2,0> of the qutrit (probability p_L per gate when the pair contains a qutrit),
- reset (measurement + conditional X in the 0/1 subspace): |0>,|1> -> |0>, while |2> stays |2> (a leaked qubit is not reset),
- relaxation: amplitude damping 1->0 (T1) and 2->1 (T1/2), dephasing with the factor (n_x - n_y)^2,
- ZZ and detunings through z = 1 - 2n, so |2> rotates the neighbour twice as strongly as |1>,
- readout: level 2 is read as 1 (followed by the qubit confusion matrix).
Plan steps from fast_sim.plan(); qubit gates embedded in the full space (identity on |2>)."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..', '..'))
_OUT = _os.path.join(_ROOT, 'manuscript', 'figures', 'data', 'device_model'); _os.makedirs(_OUT, exist_ok=True)
import numpy as np, torch, itertools
import odra_model as M, fast_sim as S
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CT = torch.complex64
NQ = 5

class Uklad:
    def __init__(self, qutrits):
        self.dims = [3 if q in qutrits else 2 for q in range(NQ)]
        self.lv = np.array(list(itertools.product(*[range(d) for d in reversed(self.dims)])))[:, ::-1]  # lv[x, q], q=0 least significant
        # order of x: mixed radix with qubit 0 least significant
        mult = np.cumprod([1] + self.dims[:-1]); self.D = int(np.prod(self.dims))
        idx = (self.lv * mult).sum(1); order = np.argsort(idx); self.lv = self.lv[order]
        self.z = 1 - 2 * self.lv                                    # (D, NQ)
        self.bit = np.minimum(self.lv, 1)                           # readout: 2 -> 1
        self._emb = {}
    def embed(self, U, qs):
        """U: (Bu, 2^k, 2^k) (qiskit: local 0 = qs[0] least significant) -> (Bu, D, D)."""
        key = tuple(qs)
        if key not in self._emb:
            ins = np.all(self.lv[:, qs] < 2, axis=1)
            sub = sum(self.lv[:, q] << i for i, q in enumerate(qs))
            rest = self.lv.copy(); rest[:, qs] = 0; rkey = [tuple(r) for r in rest]
            pairs = [(x, y) for x in range(self.D) if ins[x] for y in range(self.D) if ins[y] and rkey[x] == rkey[y]]
            X = np.array([p[0] for p in pairs]); Y = np.array([p[1] for p in pairs])
            ident = np.where(~ins)[0]
            self._emb[key] = (X, Y, sub[X], sub[Y], ident)
        X, Y, sx, sy, ident = self._emb[key]
        out = np.zeros((U.shape[0], self.D, self.D), complex)
        out[:, X, Y] = U[:, sx, sy]; out[:, ident, ident] = 1.0
        return out
    def op1(self, A, q):
        """single-qudit operator A (d x d) -> D x D (kron; qubit 0 least significant, so the order runs from NQ-1 to 0)."""
        out = np.ones((1, 1))
        for k in reversed(range(NQ)):
            out = np.kron(out, A if k == q else np.eye(self.dims[k]))
        return out

RESET_ERR = True
def reset_probs(q):
    """Odra reset = measurement + conditional X(0<->1). From the calibration of 8.11: assignment errors e01, e10 and non-QND state change in the measurement
    f0 = (1 - qnd0) - e01, f1 = (1 - qnd1) - e10 (assignment error of the second measurement subtracted). Returns P(0->0), P(1->0)."""
    Q = M.Q[q]; C = M.CAL
    e01 = C[f'ssro.measure_fidelity.constant.{Q}.error_0_to_1']; e10 = C[f'ssro.measure_fidelity.constant.{Q}.error_1_to_0']
    f0 = max(0.0, 1 - C[f'qndness.measure.constant.{Q}.qndness_0'] - e01); f1 = max(0.0, 1 - C[f'qndness.measure.constant.{Q}.qndness_1'] - e10)
    return (1 - e01) * (1 - f0), (1 - e10) * (1 - f1)
def kraus_reset(d, q=None):
    if not RESET_ERR or q is None:
        if d == 2: return [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]
        return [np.diag([1, 0, 0]).astype(float), np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], float), np.diag([0, 0, 1]).astype(float)]
    p00, p10 = reset_probs(q)
    def E(i, j, a):
        K = np.zeros((d, d)); K[i, j] = np.sqrt(a); return K
    Ks = [E(0, 0, p00), E(1, 0, 1 - p00), E(0, 1, p10), E(1, 1, 1 - p10)]
    if d == 3: Ks.append(E(2, 2, 1.0))
    return Ks

def kraus_ad(d, tau, T1):
    g1 = 1 - np.exp(-tau / T1)
    if d == 2:
        return [np.diag([1, np.sqrt(1 - g1)]), np.array([[0, np.sqrt(g1)], [0, 0]])]
    g2 = 1 - np.exp(-2 * tau / T1)
    K0 = np.diag([1, np.sqrt(1 - g1), np.sqrt(1 - g2)])
    K1 = np.zeros((3, 3)); K1[0, 1] = np.sqrt(g1)
    K2 = np.zeros((3, 3)); K2[1, 2] = np.sqrt(g2)
    return [K0, K1, K2]

_AD = {}
P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]

def plan3(U3, qc, kappa, dd, thetas, pL):
    """Steps on the GPU: ('G', U[B?,D,D]) | ('K', [K..]) channel | ('dep', [(p, [P..])]) | ('free', coef[9,D], deph[D,D], [Kraus AD per qudit])."""
    steps, qs_meas = S.plan(qc, kappa, dd, thetas)
    g2 = [1 / M.T2e[q] + kappa * (1 / M.T2s[q] - 1 / M.T2e[q]) for q in range(NQ)]
    T2eff = [min(1 / g, 2 * M.T1[q]) for q, g in enumerate(g2)]
    out = []
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=CT, device=DEV)
    for st in steps:
        if st[0] == 'U':
            qs = st[1]; Ue = t(U3.embed(st[2], qs))
            if out and out[-1][0] == 'G':
                A = out[-1][1]; out[-1] = ('G', Ue @ A)
            else: out.append(('G', Ue))
            if len(qs) == 2 and pL > 0 and any(U3.dims[q] == 3 for q in qs):     # CZ with leakage
                a, b = qs if U3.dims[qs[0]] == 3 else qs[::-1]
                K1 = np.zeros((U3.D, U3.D)); K0 = np.eye(U3.D)
                for x in range(U3.D):
                    if U3.lv[x, a] == 1 and U3.lv[x, b] == 1:
                        y = x; lv = U3.lv[x].copy(); lv[a] = 2; lv[b] = 0
                        y = int(np.where(np.all(U3.lv == lv, axis=1))[0][0])
                        K1[y, x] = np.sqrt(pL); K0[x, x] = np.sqrt(1 - pL)
                out.append(('K', [t(K0), t(K1)]))
        elif st[0] == 'dep':
            qs, p = st[1], st[2]
            if p <= 0: continue
            Ps = [U3.embed(np.array([np.kron(P[i], P[j]) if len(qs) == 2 else P[i]]), qs)[0]
                  for i in range(4) for j in (range(4) if len(qs) == 2 else [0])]
            out.append(('dep', p, [t(x) for x in Ps]))
        elif st[0] == 'reset':
            q = st[1]; out.append(('K', [t(U3.op1(K, q)) for K in kraus_reset(U3.dims[q], q)]))
        else:
            _, tau, coef2, rel = st
            coef = np.zeros((9, U3.D))
            for k, (c, s) in enumerate(M.EDGES):
                if np.any(coef2[k]): coef[k] = np.pi * 1e3 * tau / 2 * U3.z[:, c] * U3.z[:, s]
            for q in range(NQ): coef[4 + q] = np.pi * 1e3 * tau * U3.z[:, q]
            dn = U3.lv[:, None, :] - U3.lv[None, :, :]
            gphi = np.array([max(1 / T2eff[q] - 1 / (2 * M.T1[q]), 0.0) for q in range(NQ)])
            deph = np.exp(-tau * (dn ** 2 * gphi).sum(-1))
            key = round(tau * 1e12)
            if key not in _AD: _AD[key] = [[t(U3.op1(K, q)) for K in kraus_ad(U3.dims[q], tau, M.T1[q])] for q in range(NQ)]
            ad = _AD[key]
            out.append(('free', torch.as_tensor(coef, dtype=torch.float32, device=DEV), t(deph), ad))
    return out, qs_meas

def _ch(r, Ks):
    return sum(K @ r @ K.conj().transpose(-1, -2) for K in Ks)

@torch.no_grad()
def run3(steps, par, B, D):
    r = torch.zeros((B, D, D), dtype=CT, device=DEV); r[:, 0, 0] = 1
    par = torch.as_tensor(np.asarray(par, float), dtype=torch.float32, device=DEV)
    for st in steps:
        k = st[0]
        if k == 'G':
            U = st[1]; r = U @ r @ U.conj().transpose(-1, -2)
        elif k == 'K': r = _ch(r, st[1])
        elif k == 'dep':
            p, Ps = st[1], st[2]; r = (1 - p) * r + p / len(Ps) * _ch(r, Ps)
        else:
            _, coef, deph, ad = st
            ph = torch.exp(-1j * (par @ coef)).to(CT); r = r * (ph[:, None] * ph.conj()[None, :]) * deph
            for Ks in ad: r = _ch(r, Ks)
    return torch.diagonal(r, dim1=1, dim2=2).real.cpu().numpy()

def to_qubit_probs(U3, pr):
    """pr[..., D] -> [..., 32] over the readout bits (2 -> 1), index x2 = sum bit_q 2^q."""
    idx = (U3.bit * (1 << np.arange(NQ))).sum(1)
    out = np.zeros(pr.shape[:-1] + (32,)); np.add.at(out.T, idx, pr.T) if False else None
    for x in range(U3.D): out[..., idx[x]] += pr[..., x]
    return out

def probs3(U3, TQ, conf, kappa, par, pL, thetas):
    """probabilities (with readout) for all templates; batched over the phases."""
    out = {}; B = len(thetas)
    for kind, dd in conf:
        for key, qc in TQ[kind].items():
            st, qs = plan3(U3, qc, kappa, dd == 'on', thetas, pL)
            pr = to_qubit_probs(U3, run3(st, par, B, U3.D))
            P2 = S.to_clbits(pr, qs)
            for i in range(B): out[(kind, dd, i, key)] = M.apply_ro(P2[i], qs)
    return out

def test_zgodnosci():
    import time, likelihood as W
    from run_spark_v6 import THETAS
    U3 = Uklad(qutrits={4, 1})
    par = [30, -50, 10, 80, 5, -3, 7, 0, 2]
    for kind, dd, key in (('target', 'off', '00X'), ('control', 'on', '21Y')):
        t0 = time.time(); P3 = probs3(U3, {kind: {key: W.TQ[kind][key]}}, [(kind, dd)], 0.5, par, 0.0, THETAS)
        Pa = W.probs(par[:4], par[4:], 0.5, conf=[(kind, dd)])
        d = max(abs(P3[(kind, dd, i, key)] - Pa[(kind, dd, i, key)]).max() for i in range(len(THETAS)))
        print(kind, dd, key, f'max|diff| (pL=0) vs Aer {d:.2e}', f'{time.time()-t0:.1f}s')
    P3 = probs3(U3, {'target': {'00X': W.TQ['target']['00X']}}, [('target', 'off')], 0.5, par, 1e-2, THETAS)
    d = max(abs(P3[('target', 'off', i, '00X')] - Pa_ if False else 0).max() for i in range(1)) if False else None
    p0 = probs3(U3, {'target': {'00X': W.TQ['target']['00X']}}, [('target', 'off')], 0.5, par, 0.0, THETAS)
    print('effect of pL=1e-2 (max|dP|):', f"{max(abs(P3[k]-p0[k]).max() for k in P3):.3e}")
if __name__ == '__main__': test_zgodnosci()
