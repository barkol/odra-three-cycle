"""(version 2: reset with the errors from the calibration, profile and reoptimization also of ZZ) Fit of the leakage p_L (on CZ gates involving an ancilla qubit; qutrits: physical 4 and 1) to v6 without DD (target, control).
Start: qubit fit 'no_DD' (data_processed/device_model_start.json). Stage A: profile logL(p_L) at fixed zeta, delta, kappa.
Stage B: at the best p_L, local Powell over (kappa, delta[5], p_L). Resumable: fit_evaluations.jsonl."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..', '..'))
_OUT = _os.path.join(_ROOT, 'manuscript', 'figures', 'data', 'device_model'); _os.makedirs(_OUT, exist_ok=True)
import json, os, time, numpy as np, torch
from scipy.optimize import minimize
import odra_model as M, fast_sim as S, fast_sim_qutrit as S3, likelihood as W
from run_spark_v6 import THETAS
B = len(THETAS); CONF = [('target', 'off'), ('control', 'off')]
U3 = S3.Uklad(qutrits={4, 1}); F = _os.path.join(_OUT, 'fit_evaluations.jsonl'); LOG = open(_os.path.join(_OUT, 'fit.log'), 'a')
def log(*a): print(time.strftime('%H:%M:%S'), *a, file=LOG, flush=True)
CNT = {}
for kind, dd in CONF:
    for th in range(B):
        for key in W.TQ[kind]:
            c = np.zeros(32)
            for s, v in W.D[f'{kind}:dt=0.5:dd={dd}'][str(th)][key].items(): c[int(s, 2)] = v
            CNT[(kind, dd, th, key)] = c
cache = {}
if os.path.exists(F):
    for l in open(F): r = json.loads(l); cache[tuple(np.round(r['p'], 6))] = r['logL']
_PL = {}
def plans(kappa, pL):
    k = (round(kappa, 3), float(pL))
    if k not in _PL:
        _PL.clear(); S3._AD.clear(); torch.cuda.empty_cache()
        _PL[k] = {(kind, dd, key): S3.plan3(U3, qc, kappa, dd == 'on', THETAS, pL) for kind, dd in CONF for key, qc in W.TQ[kind].items()}
    return _PL[k]
def loglik(p):
    """p = [zeta4, delta5, kappa, log10 pL] (log10 pL <= -6 -> pL = 0)."""
    p = np.asarray(p, float); key = tuple(np.round(p, 6))
    if key in cache: return cache[key]
    t = time.time(); pL = 0.0 if p[10] <= -6 else 10 ** p[10]
    PL = plans(p[9], pL); L = 0.0
    for (kind, dd, k2), (st, qs) in PL.items():
        pr = S3.to_qubit_probs(U3, S3.run3(st, p[:9], B, U3.D)); P2 = S.to_clbits(pr, qs)
        for i in range(B): L += float(CNT[(kind, dd, i, k2)] @ np.log(np.maximum(M.apply_ro(P2[i], qs), 1e-12)))
    cache[key] = L; open(F, 'a').write(json.dumps({'p': p.tolist(), 'pL': pL, 'logL': L}) + '\n')
    log(f'pL={pL:.2e} kappa={p[9]:.3f} logL={L:.1f} ({time.time()-t:.0f}s)'); return L
if __name__ == '__main__':
    f = json.load(open(_os.path.join(_ROOT, 'manuscript', 'data_processed', 'device_model_start.json')))['no_DD']
    x0 = list(f['zeta_kHz'].values()) + f['delta_kHz'] + [f['kappa']]
    A = {}
    for lp in (-7, -3.5, -3.0, -2.5, -2.0, -1.5):
        A[lp] = loglik(x0 + [lp])
    L0 = A[-7]; log('PROFILE A (dlogL relative to pL=0):', {f'{10**k:.1e}' if k > -6 else '0': round(v - L0, 1) for k, v in A.items()})
    lb = max(A, key=A.get)
    if lb > -6:
        idx = list(range(11))
        def f(y):
            p = np.array(x0 + [lb]); p[idx] = y; return -loglik(p)
        r = minimize(f, np.array(x0 + [lb])[idx], method='Powell', options=dict(maxfev=150, xtol=0.05, ftol=0.5,
                     direc=np.diag([20] * 4 + [10] * 5 + [0.1, 0.25])))
        pb = np.array(x0 + [lb]); pb[idx] = r.x
        # fair comparison: reoptimization of the same parameters at pL = 0
        def f0(y):
            p = np.array(x0 + [-7.0]); p[idx[:-1]] = y; return -loglik(p)
        r0 = minimize(f0, np.array(x0)[idx[:-1]], method='Powell', options=dict(maxfev=150, xtol=0.05, ftol=0.5,
                      direc=np.diag([20] * 4 + [10] * 5 + [0.1])))
        out = dict(profile_A={str(k): v for k, v in A.items()}, best_logL=-r.fun, best_p=pb.tolist(), best_pL=10 ** pb[10],
                   logL_pL0_reopt=-r0.fun, dlogL=-r.fun + r0.fun)
    else:
        out = dict(profile_A={str(k): v for k, v in A.items()}, best_pL=0.0, note='the data do not favour leakage')
    json.dump(out, open(_os.path.join(_OUT, 'fit_leakage.json'), 'w'), indent=1); log('DONE', json.dumps(out))
