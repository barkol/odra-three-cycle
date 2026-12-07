"""Refit of ZZ, detunings and kappa on the model with the reset errors from the calibration (p_L = 0; the data do not favour leakage, see fit_leakage.py).
v6 without DD (target, control). Resumable through the fit_leakage cache (same evaluation file). Output: fit_zz_reset.json."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..', '..'))
_OUT = _os.path.join(_ROOT, 'manuscript', 'figures', 'data', 'device_model'); _os.makedirs(_OUT, exist_ok=True)
import json, numpy as np
from scipy.optimize import minimize
import fit_leakage as DW
f = json.load(open(_os.path.join(_ROOT, 'manuscript', 'data_processed', 'device_model_start.json')))['no_DD']
x0 = np.array(list(f['zeta_kHz'].values()) + f['delta_kHz'] + [f['kappa']])
best = [-np.inf, None]
def fun(x):
    L = DW.loglik(list(x) + [-7.0])
    if L > best[0]: best[0] = L; best[1] = np.array(x); DW.log('ZZ-RESET best', round(L, 1), np.round(x, 1).tolist())
    return -L
r = minimize(fun, x0, method='Powell', bounds=[(-500, 500)] * 9 + [(0, 1.5)],
             options=dict(maxfev=250, xtol=0.5, ftol=1.0, direc=np.diag([20] * 4 + [10] * 5 + [0.1])))
r2 = minimize(fun, r.x, method='Powell', bounds=[(-500, 500)] * 9 + [(0, 1.5)],
              options=dict(maxfev=150, xtol=0.5, ftol=1.0, direc=np.diag([10] * 4 + [5] * 5 + [0.05])))
x = r2.x; names = ['QB3-QB1', 'QB3-QB2', 'QB3-QB4', 'QB3-QB5']
out = dict(zeta_kHz=dict(zip(names, np.round(x[:4], 1).tolist())), delta_kHz=np.round(x[4:9], 1).tolist(), kappa=float(x[9]),
           logL=-r2.fun, logL_start=DW.loglik(list(x0) + [-7.0]), nfev=int(r.nfev + r2.nfev))
json.dump(out, open(_os.path.join(_OUT, 'fit_zz_reset.json'), 'w'), indent=1); DW.log('ZZ-RESET DONE', json.dumps(out))
