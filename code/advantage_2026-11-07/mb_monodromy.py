#!/usr/bin/env python3
"""Monodromy of a many-body spectrum: N qubits (hard-core bosons) in a one-way ring with feedback link c=e^{i theta},
sector of k excitations, no-jump evolution (block |psi_k><vac| for the state vac+psi_k, no post-selection): G_k = sum_ij M_ij s+_i s-_j - i U sum_j n_j n_{j+1}.
M: cascade i -> i-1 (amplitude 1), link 0 -> N-1 (c), no diagonal damping (a uniform shift does not change the class).
Output: cycle type of the permutation of the D=C(N,k) eigenvalues after the loop theta 0->2pi; comparison with the free prediction (U=0, fermions with
the boundary twisted by (-1)^{k-1}). Compute-if-missing: data/mb_<N>_<k>_<U>.json; run times in the file. Check: U=0 must give the free prediction."""
import sys, os, json, time, itertools, numpy as np, scipy.linalg as sla
def eigv(A):
    try: return np.linalg.eigvals(A)
    except np.linalg.LinAlgError: return sla.eigvals(A, check_finite=False)
from scipy.optimize import linear_sum_assignment as lsa
TU = os.path.dirname(os.path.abspath(__file__))
def baza(N, k): return [s for s in itertools.combinations(range(N), k)]
ALFA = {}   # random detunings (imaginary, i.e. frequencies), fixed seed: break translation invariance and integrability
def alfa(N, w):
    if (N, w) not in ALFA: ALFA[(N, w)] = 1j * w * np.random.default_rng(20261107 + N).uniform(-1, 1, N)
    return ALFA[(N, w)]
W = float(os.environ.get('MB_W', '0'))
def G(N, k, U, theta, B, idx, sgn=1.0):
    M = np.zeros((N, N), complex); M += np.diag(alfa(N, W))
    for i in range(1, N): M[i - 1, i] = 1.0          # cascade a_i -> a_{i-1}
    M[N - 1, 0] = sgn * np.exp(1j * theta)           # feedback link a_0 -> a_{N-1}
    D = len(B); H = np.zeros((D, D), complex)
    for c, s in enumerate(B):
        S = set(s)
        H[c, c] = -1j * U * sum(1 for j in range(N) if j in S and (j + 1) % N in S) + sum(M[j, j] for j in s)   # interaction + detunings
        for j in s:                                   # s+_i s-_j: hop j -> i
            for i in range(N):
                if i != j and M[i, j] != 0 and i not in S:
                    t = tuple(sorted((S - {j}) | {i})); H[idx[t], c] += M[i, j]
    return H
def typ(p):
    seen, cyc = set(), []
    for s in range(len(p)):
        if s in seen: continue
        n, q = 0, s
        while q not in seen: seen.add(q); q = p[q]; n += 1
        cyc.append(n)
    return sorted(cyc, reverse=True)
def monodromia(N, k, U, n0=400, maxn=51200):
    B = baza(N, k); idx = {s: i for i, s in enumerate(B)}; n = n0
    while True:
        th = np.linspace(0, 2 * np.pi, n + 1); L = eigv(G(N, k, U, th[0], B, idx)); L0 = L.copy(); gapmin = np.inf
        for t in th[1:]:
            r = eigv(G(N, k, U, t, B, idx)); C = np.abs(L[:, None] - r[None, :]); i, j = lsa(C); L = r[j[np.argsort(i)]]
            step = C[i, j].max(); d = np.abs(L[:, None] - L[None, :]) + np.eye(len(L)) * 1e9; gapmin = min(gapmin, d.min())
            if step > 0.3 * gapmin: break             # step too large relative to the gap: refine the grid
        else:
            C = np.abs(L[:, None] - L0[None, :]); i, j = lsa(C)
            if C[i, j].max() < 0.3 * gapmin: return typ(j[np.argsort(i)]), n, gapmin, len(B)
        n *= 2
        if n > maxn: return None, n, gapmin, len(B)
def swobodne(N, k):
    """U=0: fermions (Jordan-Wigner) with boundary sign (-1)^{k-1}: single-particle permutation from the loop of the matrix M (with detunings),
    induced on k-subsets. Computed numerically, so it also covers the case with detunings."""
    B1 = baza(N, 1); ix1 = {s: i for i, s in enumerate(B1)}; sg = (-1.0) ** (k - 1)
    th = np.linspace(0, 2 * np.pi, 4001); L = eigv(G(N, 1, 0.0, 0, B1, ix1, sg)); L0 = L.copy()
    for t in th[1:]:
        r = eigv(G(N, 1, 0.0, t, B1, ix1, sg)); i, j = lsa(np.abs(L[:, None] - r[None, :])); L = r[j[np.argsort(i)]]
    i, j = lsa(np.abs(L[:, None] - L0[None, :])); p1 = j[np.argsort(i)]
    B = baza(N, k); ix = {s: i for i, s in enumerate(B)}
    return typ([ix[tuple(sorted(p1[q] for q in s))] for s in B])

if __name__ == "__main__":
    out = []
    for N, k in [(int(a.split(',')[0]), int(a.split(',')[1])) for a in sys.argv[1].split(';')]:
        for U in [float(u) for u in sys.argv[2].split(',')]:
            f = f"{TU}/data/mb_{N}_{k}_{U:g}_w{W:g}.json"
            if os.path.exists(f): r = json.load(open(f))
            else:
                t0 = time.time(); ty, n, g, D = monodromia(N, k, U); r = dict(N=N, k=k, U=U, D=D, type=ty, n_theta=n, gap_min=float(g), t_s=round(time.time() - t0, 2), free=swobodne(N, k), W=W)
                json.dump(r, open(f, "w"))
            print(r, flush=True); out.append(r)
