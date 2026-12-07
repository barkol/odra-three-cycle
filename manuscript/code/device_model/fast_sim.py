"""Fast simulator of the Odra model (numpy, 5-qubit density matrix, batched over the 19 phases theta).
Same physics as odra_model.noisy(): ALAP events, ZZ/detunings as a diagonal phase linear in the parameters,
T1/T2 relaxation (zero temperature, as thermal_relaxation_error), depolarization after gates, reset, DD as X.
Phase-dependent gates (ALPHA) are computed once for all theta. Validation against Aer: test_zgodnosci()."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..', '..'))
_OUT = _os.path.join(_ROOT, 'manuscript', 'figures', 'data', 'device_model'); _os.makedirs(_OUT, exist_ok=True)
import numpy as np, odra_model as M
from qiskit.quantum_info import Operator
from qiskit import QuantumCircuit
NQ = 5
BITS = np.array([[(x >> q) & 1 for q in range(NQ)] for x in range(32)])   # x: bit q = qubit q (little-endian qiskit)
Z = 1 - 2 * BITS                                                           # z = +1 for 0
def _gate_mats(ins, qs, thetas):
    op = ins.operation
    if op.is_parameterized():
        ms = []
        for th in thetas:
            q = QuantumCircuit(len(qs)); q.append(op, range(len(qs)))
            b = q.assign_parameters({p: (-th if p.name == 'a' else 0.0) for p in q.parameters}); ms.append(Operator(b).data)
        return np.array(ms)
    q = QuantumCircuit(len(qs)); q.append(op, range(len(qs))); return Operator(q).data[None]
def plan(qc, kappa, dd, thetas):
    """list of steps: ('U', qs, mats[B or 1,d,d]) | ('dep', qs, p) | ('reset', q) | ('free', tau, coefZ[9,32], T1/T2 tau)."""
    ev, _ = M.timeline(qc); meas = {}; ops = []
    for (t0, t1, nm, qs, ins) in ev:
        if nm == 'measure': meas[qc.find_bit(ins.clbits[0]).index] = qs[0]
        else: ops.append((t0, t1, nm, qs, ins))
    tend = max([o[1] for o in ops] + [0])
    if dd:
        busy = {q: sorted((a, b) for a, b, nm, qs, _ in ops if q in qs and nm != 'rz') for q in range(NQ)}
        for q in range(NQ):
            prev = None
            for a, b in busy[q]:
                if prev is not None and a - prev >= 120:
                    for f in (0.25, 0.75):
                        s = int(prev + f * (a - prev) - 10); ops.append((s, s + 20, 'x', [q], None))
                prev = b
    ops = [o for _, o in sorted(enumerate(ops), key=lambda io: (io[1][0], io[0]))]
    cuts = sorted({0, tend} | {o[0] for o in ops} | {o[1] for o in ops})
    g2 = [1 / M.T2e[q] + kappa * (1 / M.T2s[q] - 1 / M.T2e[q]) for q in range(NQ)]
    T2eff = [min(1 / g, 2 * M.T1[q]) for q, g in enumerate(g2)]
    X = np.array([[0, 1], [1, 0]], complex)[None]; steps = []; i = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        while i < len(ops) and ops[i][0] <= a:
            _, _, nm, qs, ins = ops[i]; i += 1
            if nm == 'x': steps += [('U', [qs[0]], X), ('dep', [qs[0]], M.P1[qs[0]])]
            elif nm == 'reset': steps.append(('reset', qs[0]))
            else:
                steps.append(('U', qs, _gate_mats(ins, qs, thetas)))
                if nm == 'r': steps.append(('dep', qs, M.P1[qs[0]]))
                if nm == 'cz': steps.append(('dep', qs, max(0.0, (1 - M.CZF[tuple(sorted(qs))]) * 4 / 3)))
        tau = (b - a) * 1e-9
        if tau <= 0: continue
        incz = {tuple(sorted(o[3])) for o in ops if o[2] == 'cz' and o[0] <= a < o[1]}
        coef = np.zeros((9, 32))                                   # Phi(x) = sum_j par_j * coef[j, x]  (par w kHz)
        for k, (c, s) in enumerate(M.EDGES):
            if tuple(sorted((c, s))) not in incz: coef[k] = np.pi * 1e3 * tau / 2 * Z[:, c] * Z[:, s]
        for q in range(NQ): coef[4 + q] = np.pi * 1e3 * tau * Z[:, q]
        steps.append(('free', tau, coef, [(np.exp(-tau / M.T1[q]), np.exp(-tau / T2eff[q])) for q in range(NQ)]))
    return steps, [meas[c] for c in sorted(meas)]
def _apply_U(r, qs, U):
    """r: (B,32,32) as (B, 2^5 row, 2^5 column) reshaped to a tensor (B,2,2,2,2,2,2,2,2,2,2); row axes: qubit q -> 1+(4-q)."""
    k = len(qs); B = r.shape[0]; t = r.reshape((B,) + (2,) * 10)
    U = U.reshape((U.shape[0],) + (2,) * (2 * k))                  # (Bu, out..., in...), qubits in the order qs from the most significant bit
    rax = [1 + (4 - q) for q in reversed(qs)]; cax = [6 + (4 - q) for q in reversed(qs)]
    Uc = U.conj()
    t = np.moveaxis(t, rax + cax, list(range(1, 1 + k)) + list(range(1 + k, 1 + 2 * k)))
    sh = t.shape; t = t.reshape(B, 2 ** k, 2 ** k, -1)
    Um = U.reshape(U.shape[0], 2 ** k, 2 ** k); Ucm = Uc.reshape(U.shape[0], 2 ** k, 2 ** k)
    t = np.einsum('bij,bjkr->bikr', np.broadcast_to(Um, (B,) + Um.shape[1:]), t)
    t = np.einsum('bkl,bjlr->bjkr', np.broadcast_to(Ucm, (B,) + Ucm.shape[1:]), t)
    t = t.reshape(sh); t = np.moveaxis(t, list(range(1, 1 + k)) + list(range(1 + k, 1 + 2 * k)), rax + cax)
    return t.reshape(B, 32, 32)
_P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
_P2 = [np.kron(x, y) for x in _P for y in _P]
_K = [np.array([[1, 0], [0, 0]], complex), np.array([[0, 1], [0, 0]], complex)]
def _channel(r, qs, kraus):
    return sum(_apply_U(r, qs, K[None]) for K in kraus)
def _dep(r, qs, p):
    if p <= 0: return r
    Ps = _P if len(qs) == 1 else _P2
    return (1 - p) * r + p / len(Ps) * _channel(r, qs, Ps)
def to_clbits(pr, qs):
    """pr[..., x] over physical qubits -> index y in which bit i = qubit qs[i]."""
    y = sum(BITS[:, q] << i for i, q in enumerate(qs))
    out = np.zeros_like(pr); np.add.at(out.T, y, pr.T) if False else None
    out[..., y] = pr
    return out
def run(steps, par, B):
    r = np.zeros((B, 32, 32), complex); r[:, 0, 0] = 1
    par = np.asarray(par, float)
    for st in steps:
        if st[0] == 'U': r = _apply_U(r, st[1], st[2])
        elif st[0] == 'dep': r = _dep(r, st[1], st[2])
        elif st[0] == 'reset': r = _channel(r, [st[1]], _K)
        else:
            _, tau, coef, rel = st; ph = np.exp(-1j * (par @ coef)); r = r * (ph[:, None] * ph.conj()[None, :])
            for q, (a1, a2) in enumerate(rel):
                b = BITS[:, q]; t = r
                coh = np.where(b[:, None] != b[None, :], a2, 1.0)
                pop1 = (b[:, None] == 1) & (b[None, :] == 1)
                # flow 1->0 with fraction (1-a1): rho[x0,y0] += (1-a1) rho[x1,y1] for pairs with b=1 on both
                src = np.where(pop1)
                add = np.zeros_like(r); add[:, src[0] - (1 << q), src[1] - (1 << q)] = (1 - a1) * r[:, src[0], src[1]]
                r = r * coh * np.where(pop1, a1, 1.0) + add
    return np.real(np.diagonal(r, axis1=1, axis2=2))

def test_zgodnosci():
    import time, likelihood as W
    from run_spark_v6 import THETAS
    par = [30, -50, 10, 80, 5, -3, 7, 0, 2]
    for kind, dd, key in (('target', 'off', '00X'), ('control', 'on', '21Y'), ('target', 'on', '12X')):
        qc = W.TQ[kind][key]; t = time.time(); st, qs = plan(qc, 0.5, dd == 'on', THETAS); t1 = time.time()
        pr = run(st, par, len(THETAS)); t2 = time.time()
        Pa = W.probs(par[:4], par[4:], 0.5, conf=[(kind, dd)])
        d = max(abs(M.apply_ro(to_clbits(pr[i], qs), qs) - Pa[(kind, dd, i, key)]).max() for i in range(len(THETAS)))
        print(kind, dd, key, 'max|diff| vs Aer', f'{d:.2e}', f'plan {t1-t:.2f}s run {t2-t1:.3f}s')
if __name__ == '__main__': test_zgodnosci()

# ---------------- fast version: 32x32 gate blocks, channels on views ----------------
def embed(U, qs):
    """U: (Bu, 2^k, 2^k) on qubits qs (qiskit: local 0 = least significant) -> (Bu, 32, 32) on 5 qubits."""
    k = len(qs); Bu = U.shape[0]; I = np.broadcast_to(np.eye(32, dtype=complex), (Bu, 32, 32)).copy()
    t = I.reshape((Bu,) + (2,) * 5 + (32,)); ax = [1 + (4 - q) for q in reversed(qs)]
    t = np.moveaxis(t, ax, list(range(1, 1 + k))); sh = t.shape
    t = np.einsum('bij,bjr->bir', U, t.reshape(Bu, 2 ** k, -1)).reshape(sh)
    return np.moveaxis(t, list(range(1, 1 + k)), ax).reshape(Bu, 32, 32)
def _view(r, q):
    B = r.shape[0]; a, c = 2 ** (4 - q), 2 ** q
    return r.reshape(B, a, 2, c, a, 2, c)
def _replace(r, q, p, reset=False):
    v = _view(r, q); tr = v[:, :, 0, :, :, 0, :] + v[:, :, 1, :, :, 1, :]
    if reset:
        out = np.zeros_like(v); out[:, :, 0, :, :, 0, :] = tr; return out.reshape(r.shape)
    out = (1 - p) * v; out[:, :, 0, :, :, 0, :] += p / 2 * tr; out[:, :, 1, :, :, 1, :] += p / 2 * tr
    return out.reshape(r.shape)
def _dep2(r, qs, p):
    if p <= 0: return r
    if len(qs) == 1: return _replace(r, qs[0], p)
    full = _replace(_replace(r, qs[0], 1.0), qs[1], 1.0); return (1 - p) * r + p * full
def _relax(r, q, a1, a2):
    v = _view(r, q).copy()
    v[:, :, 0, :, :, 0, :] += (1 - a1) * v[:, :, 1, :, :, 1, :]; v[:, :, 1, :, :, 1, :] *= a1
    v[:, :, 0, :, :, 1, :] *= a2; v[:, :, 1, :, :, 0, :] *= a2
    return v.reshape(r.shape)
def plan2(qc, kappa, dd, thetas):
    """steps: ('G', U[Bu,32,32]) | ('dep', qs, p) | ('reset', q) | ('free', coef[9,32], rel)."""
    steps, qs = plan(qc, kappa, dd, thetas); out = []; blk = None
    def flush():
        nonlocal blk
        if blk is not None: out.append(('G', blk)); blk = None
    deps = []
    for st in steps:
        if st[0] == 'U':
            U = embed(st[2], st[1]); blk = U if blk is None else np.einsum('bij,bjk->bik', U, blk) if U.shape[0] == blk.shape[0] else (U @ blk)
        elif st[0] == 'dep': deps.append(st)
        else:
            flush(); out += deps; deps = []
            out.append(st if st[0] == 'reset' else ('free', st[2], st[3]))
    flush(); out += deps
    return out, qs
def run2(steps, par, B):
    r = np.zeros((B, 32, 32), complex); r[:, 0, 0] = 1; par = np.asarray(par, float)
    for st in steps:
        k = st[0]
        if k == 'G':
            U = st[1]; nk = U.shape[0]; rr = r.reshape(nk, -1, 32, 32)
            r = (U @ rr @ np.conj(np.swapaxes(U, -1, -2))).reshape(r.shape)
        elif k == 'dep': r = _dep2(r, st[1], st[2])
        elif k == 'reset': r = _replace(r, st[1], 1.0, reset=True)
        else:
            ph = np.exp(-1j * (par @ st[1])); r = r * (ph[:, None] * ph.conj()[None, :])
            for q, (a1, a2) in enumerate(st[2]): r = _relax(r, q, a1, a2)
    return np.real(np.diagonal(r, axis1=1, axis2=2))
def test2():
    import time, likelihood as W
    from run_spark_v6 import THETAS
    par = [30, -50, 10, 80, 5, -3, 7, 0, 2]
    for kind, dd, key in (('target', 'off', '00X'), ('control', 'on', '21Y'), ('target', 'on', '12X')):
        qc = W.TQ[kind][key]; t = time.time(); st, qs = plan2(qc, 0.5, dd == 'on', THETAS); t1 = time.time()
        pr = run2(st, par, len(THETAS)); t2 = time.time()
        Pa = W.probs(par[:4], par[4:], 0.5, conf=[(kind, dd)])
        d = max(abs(M.apply_ro(to_clbits(pr[i], qs), qs) - Pa[(kind, dd, i, key)]).max() for i in range(len(THETAS)))
        print(kind, dd, key, 'max|diff|', f'{d:.2e}', f'plan {t1-t:.2f}s run {(t2-t1)*1e3:.0f} ms, steps {len(st)}')

# ---------------- batches: all templates with the same step structure are computed together ----------------
def _sig(st):
    return tuple((x[0], tuple(x[1]) if x[0] == 'dep' else (x[1] if x[0] == 'reset' else
                  (np.round(x[1], 12).tobytes() if x[0] == 'free' else None))) for x in st)
def grupy(TQ, kappa, conf, thetas):
    """{sig: dict(keys=[(kind,dd,key,qs)], steps=[...with G stacked over the batch])}"""
    G = {}; B = len(thetas)
    for kind, dd in conf:
        for key, qc in TQ[kind].items():
            st, qs = plan2(qc, kappa, dd == 'on', thetas); s = (_sig(st), dd)
            g = G.setdefault(s, dict(keys=[], parts=[]))
            g['keys'].append((kind, dd, key, qs)); g['parts'].append(st)
    for g in G.values():
        steps = []
        for i, st0 in enumerate(g['parts'][0]):
            if st0[0] == 'G':
                bu = max(p[i][1].shape[0] for p in g['parts'])          # 1 (no phase) or B
                steps.append(('G', np.stack([np.broadcast_to(p[i][1], (bu, 32, 32)) for p in g['parts']])))  # (nkeys, bu, 32, 32)
            else: steps.append(st0)
        g['steps'] = steps; del g['parts']
    return G
def probs_fast(G, par, B):
    out = {}
    for g in G.values():
        pr = run2(g['steps'], par, B * len(g['keys']))
        for j, (kind, dd, key, qs) in enumerate(g['keys']):
            P = to_clbits(pr[j * B:(j + 1) * B], qs)
            for i in range(B): out[(kind, dd, i, key)] = M.apply_ro(P[i], qs)
    return out
