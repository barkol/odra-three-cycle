"""Static ZZ of the central qubit QB3 to its neighbours and failed-reset rate on Odra (7 Dec 2026).

Reads zz_reset_odra_counts.json (produced by zz_reset_odra.run on the device) and writes zz_result.json.
For each neighbour, the Ramsey signal p1(tau) with QB3 in |0> and in |1> is fitted by
a + b exp(-tau/T2*) cos(2 pi f tau + phi) (weighted least squares, best of several starting phases);
ZZ = f(QB3=|1>) - f(QB3=|0>). The reset entry is the fraction of 1 after reset, corrected for readout.
"""
import json, os, numpy as np
from scipy.optimize import curve_fit
import zz_reset_odra as Z

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "zz_reset_odra_counts.json")))
T = Z.TAUS_US
model = lambda t, a, b, f, ph, g: a + b * np.exp(-t / g) * np.cos(2 * np.pi * f * t + ph)

def fit(p, shots=1000):
    s = np.sqrt(np.clip(p * (1 - p), 1e-3, 1) / shots); f0 = Z._freq(T, p); best = None
    for ph in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        try:
            po, pc = curve_fit(model, T, p, p0=[.5, .5, f0, ph, 3], sigma=s,
                               bounds=([0, 0, .2, -10, .2], [1, 1, 3, 20, 100]), maxfev=20000)
        except RuntimeError:
            continue
        chi2 = float(np.sum(((model(T, *po) - p) / s) ** 2))
        if best is None or chi2 < best[0]: best = (chi2, po, np.sqrt(np.diag(pc)))
    chi2, po, pe = best
    return dict(f_MHz=po[2], f_err_MHz=pe[2], T2star_us=po[4], chi2_per_dof=chi2 / (len(T) - 5))

out = {}
for n in Z.NEIGH:
    r = [fit(np.array([Z._p1(d[f"zz_c{c}_t{t}"], n) for t in T])) for c in (0, 1)]
    out[f"QB{n+1}"] = dict(QB3_0=r[0], QB3_1=r[1], ZZ_kHz=1e3 * (r[1]["f_MHz"] - r[0]["f_MHz"]),
                           ZZ_err_kHz=1e3 * float(np.hypot(r[0]["f_err_MHz"], r[1]["f_err_MHz"])))
    print(f"QB{n+1}: ZZ = {out[f'QB{n+1}']['ZZ_kHz']:+.1f} +- {out[f'QB{n+1}']['ZZ_err_kHz']:.1f} kHz")
out["reset"] = Z.analyse(d)["reset"]
print("failed reset (readout-corrected):", round(out["reset"]["failed_reset_corrected"], 4))
json.dump(out, open(os.path.join(HERE, "zz_result.json"), "w"), indent=1, default=float)
