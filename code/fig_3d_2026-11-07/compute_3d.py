#!/usr/bin/env python3
"""3D figures of the paper (three-cycle and braiding), 07.11.2026. Compute-if-missing -> data/compute_3d.npz (+ data/compute_3d.json).
Only reads: manuscript/data_processed/results.{npz,json}, code/run_artifacts/hardware_IBM_aachen_2026-10-0{3,4}/,
code/aachen_2026-10-03/aachen_cal.json. --force recomputes.
Contents:
  ring_<kind>      ideal braids of the N=3 ring (cascaded drift as run_spark_v5.ideal_drift, common shift removed), 721 phases
  meas_<tag>       measured lambda_k(theta_n) (19 phases, common shift removed), columns as in results.npz (colours BRANCH[k])
  v7_b<b>          braids of the continuous model of the v7 network (b=0.2: 3-cycle, b=1.4: transposition), 721 phases
  chip_*           coordinates of the 156 qubits of ibm_aachen (heavy-hex from the calibration edges), copy assignment in runs 1 and 2 with results
  app_*            application: ideal braids of rings N=2,3,4 (lambda^N=c) for the schematic of a permutation sigma in S_N"""
import os, sys, json, numpy as np
from scipy.optimize import linear_sum_assignment as lsa
TU = os.path.dirname(os.path.abspath(__file__)); OUT = f"{TU}/data/compute_3d.npz"; OUTJ = f"{TU}/data/compute_3d.json"
ROOT = os.path.abspath(f"{TU}/../.."); RES = f"{ROOT}/manuscript/data_processed/results"
if os.path.exists(OUT) and os.path.exists(OUTJ) and "--force" not in sys.argv: print("exists", OUT); sys.exit(0)
NT = 721; TH = np.linspace(0, 2 * np.pi, NT)
D_CTRL = 2.0   # run_spark_v5: detunings (-D_CTRL, 0, D_CTRL)

def cascaded_drift(theta, cmag=1.0):   # copy of run_spark_v5.cascaded_drift (without importing qiskit)
    M = np.zeros((3, 3), complex)
    for i, j, g, phi in ((1, 0, 1.0, np.pi), (2, 1, 1.0, np.pi), (0, 2, cmag, -(theta + np.pi))):
        M[j, i] += -g * np.exp(-1j * phi); M[i, i] += -g / 2; M[j, j] += -g / 2
    return M
def ideal_drift(theta, kind):
    det = np.array([-D_CTRL, 0, D_CTRL]) if kind == "control" else np.zeros(3)
    return cascaded_drift(theta) + np.diag(-1j * det)
def v7_drift(b, theta):                # copy of run_spark_v7.links/drift
    Z = [(2, 0, b), (2, 1, 1.0), (1, 0, 1.0), (0, 2, np.exp(1j * theta))]
    M = np.zeros((3, 3), complex)
    for i, j, a in Z:
        g, p = abs(a), -np.angle(-a); M[j, i] += -g * np.exp(-1j * p); M[i, i] += -g / 2; M[j, j] += -g / 2
    return M
def sledz(f, th, start=None):
    e0 = np.linalg.eigvals(f(th[0])); e0 = e0 - e0.mean()
    if start is not None:   # column order as in the measured data at theta=0
        i, j = lsa(np.abs(start[:, None] - e0[None, :])); e0 = e0[j[np.argsort(i)]]
    L = np.zeros((len(th), len(e0)), complex); L[0] = e0
    for n in range(1, len(th)):
        r = np.linalg.eigvals(f(th[n])); r = r - r.mean(); i, j = lsa(np.abs(L[n - 1][:, None] - r[None, :])); L[n, i] = r[j]
    return L
def perm_zamkniecia(L, tol=1e-6):
    C = np.abs(L[-1][:, None] - L[0][None, :]); i, j = lsa(C)
    if tol: assert C[i, j].max() < tol, C[i, j].max()
    return j
def typ(p):
    seen, cyc = set(), []
    for s in range(len(p)):
        if s in seen: continue
        n, k = 0, s
        while k not in seen: seen.add(k); k = p[k]; n += 1
        cyc.append(n)
    return tuple(sorted(cyc, reverse=True))

z = np.load(RES + ".npz"); rj = json.load(open(RES + ".json")); out = {"theta": TH}; meta = {}
thn = np.array(rj["meta"]["thetas"]); assert len(thn) == 19 and abs(thn[1] - 2 * np.pi / 19) < 1e-9; out["theta19"] = thn
TAGS = {"odra_t05": ("odra_v5/target:dt=0.5", "target"), "odra_c05": ("odra_v5/control:dt=0.5", "control"),
        "odra_t015": ("odra_v5/target:dt=0.15", "target"), "aachen_t05": ("aachen/T05", "target"), "aachen_c05": ("aachen/C05", "control")}
for nm, (tag, kind) in TAGS.items():
    lm = z[tag + "/traj_re"] + 1j * z[tag + "/traj_im"]; lm = lm - lm.mean(axis=1, keepdims=True); out["meas_" + nm] = lm
    # ideal braid in the column order of the data; checked against the stored ideal_im (after removing the mean)
    L = sledz(lambda t: ideal_drift(t, kind), TH, start=None)
    st = z[tag + "/ideal_im"]; st = st - st.mean(axis=1, keepdims=True)
    Lg = sledz(lambda t: ideal_drift(t, kind), thn)
    i, j = lsa(np.abs(st[0][:, None] - Lg[0].imag[None, :])); order = j[np.argsort(i)]
    assert np.abs(Lg[:, order].imag - st).max() < 2e-3, (nm, np.abs(Lg[:, order].imag - st).max())
    L = L[:, order]; out["ideal_" + nm] = L
    pm = perm_zamkniecia(L); pz = perm_zamkniecia(lm, tol=None); pr = rj[tag]["perm"]
    meta[nm] = dict(tag=tag, kind=kind, perm_ideal=pm.tolist(), perm_meas_closure=pz.tolist(), perm_reported=pr, P_want=rj[tag]["P_want"],
                    type=rj[tag]["type"], scale=rj[tag]["scale"])
    print(nm, "ideal", pm, typ(pm), "| meas closure", pz, "| reported", pr, rj[tag]["type"], "P", rj[tag]["P_want"])
    assert list(pz) == list(pr), (nm, pz, pr)
# ideal types: target 3-cycle, control identity
for nm in TAGS:
    want = (3,) if TAGS[nm][1] == "target" else (1, 1, 1); assert typ(meta[nm]["perm_ideal"]) == want, nm
# v7: continuous model
for b, want in ((0.2, (3,)), (1.4, (2, 1))):
    L = sledz(lambda t: v7_drift(b, t), TH); p = perm_zamkniecia(L); print("v7 b", b, p, typ(p)); assert typ(p) == want
    assert typ(perm_zamkniecia(sledz(lambda t: v7_drift(b, t), np.linspace(0, 2 * np.pi, 2 * NT)))) == want
    out[f"v7_b{b}"] = L; meta[f"v7_b{b}"] = dict(perm=p.tolist(), type=list(typ(p)))
# ibm_aachen chip: heavy-hex, rows of 16 qubits, 4 bridge qubits (block of 20); coordinates from adjacency
cal = json.load(open(f"{ROOT}/code/aachen_2026-10-03/aachen_cal.json")); E = sorted(set(tuple(sorted(e)) for e in cal["edges"]))
assert cal["num_qubits"] == 156 and len(E) == 176
xy = np.zeros((156, 2))
for q in range(156):
    blk, r = divmod(q, 20)
    if r < 16: xy[q] = (r, -2 * blk)
adj = {q: set() for q in range(156)}
for a, b in E: adj[a].add(b); adj[b].add(a)
for q in range(156):
    blk, r = divmod(q, 20)
    if r >= 16:
        nb = sorted(adj[q]); assert len(nb) == 2 and all(divmod(n, 20)[1] < 16 for n in nb), (q, nb)
        xs = {xy[n][0] for n in nb}; assert len(xs) == 1, (q, nb)   # vertical bridge
        xy[q] = (xs.pop(), -2 * blk - 1)
for a, b in E: assert abs(xy[a] - xy[b]).sum() == 1, (a, b)
out["chip_xy"] = xy; out["chip_edges"] = np.array(E)
m1 = json.load(open(f"{ROOT}/code/run_artifacts/hardware_IBM_aachen_2026-10-03/meta.json"))
m2 = json.load(open(f"{ROOT}/code/run_artifacts/hardware_IBM_aachen_2026-10-04/meta.json"))
r2 = json.load(open(f"{ROOT}/code/run_artifacts/hardware_IBM_aachen_2026-10-04/run2.json"))
PUNKT = json.load(open(f"{TU}/data/copies_pointwise.json"))   # from copies_pointwise.py (requires qiskit)
WANT = {"target": "3-cycle", "control": "identity"}
def run1_rows():
    rows = []; singles = {}
    for cfg in ("T05", "C05", "T015", "T030"):
        for s in rj[f"aachen/{cfg}"].get("singles", []): singles[tuple(s["qubits"])] = s
    a1 = json.load(open(f"{ROOT}/code/run_artifacts/hardware_IBM_aachen_2026-10-03/analysis.json"))
    for k, (cfg, kind, dt, rep, qs) in enumerate(m1["asg"]):
        s = singles.get(tuple(qs))
        if s is None:   # T015/T030 without 'singles' in results.json: analysis.json (patch, type, perm, P)
            hit = [x for x in a1[cfg]["single"] if x[0] == k]; assert len(hit) == 1, (cfg, k); s = dict(type=hit[0][1], P=hit[0][3], perm=hit[0][2])
        rows.append(dict(cfg=cfg, kind=kind, dt=dt, qubits=qs, type=s["type"], P=s["P"], ok=s["type"] == WANT[kind], faulty=bool({41, 127} & set(qs))))
    return rows
def run2_rows():
    rows = []
    for k, (cfg, kind, dt, rep, qs) in enumerate(m2["asg"]):
        hit = [x for x in r2["run2"] if x["qubits"] == qs]; assert len(hit) == 1; s = hit[0]
        # class of a copy: point estimator (as in run 1), not the bootstrap mode; P = bootstrap frequency
        pt = [x for x in PUNKT["run2"] if x["qubits"] == qs]; assert len(pt) == 1
        rows.append(dict(cfg=cfg, kind=kind, dt=dt, qubits=qs, type=pt[0]["type"], P=s["P"], ok=pt[0]["type"] == WANT[kind], faulty=s["anc4"] > 0.5, anc4=s["anc4"], boot_mode=s["top"]))
    return rows
R1, R2 = run1_rows(), run2_rows(); meta["run1"] = R1; meta["run2"] = R2
assert len(R1) == 14 and len(R2) == 13 and sum(r["faulty"] for r in R1) == 2 and sum(r["faulty"] for r in R2) == 0
# numbers from the paper: run 1, control 4 of 8 individually; run 2, 7 of 10
assert sum(r["ok"] for r in R1 if r["cfg"] == "C05") == 4 and sum(r["ok"] for r in R2 if r["cfg"] == "C05") == 7
# how many run-2 copies lie on run-1 patches (text: "fresh qubits")
same = sum(tuple(r["qubits"]) in {tuple(x["qubits"]) for x in R1} for r in R2); meta["run2_reused_patches"] = same
print("run2: copies on run-1 patches:", same, "of", len(R2))
# application: ideal rings N=2,3,4 (lambda^N = e^{i theta}), radius 1
for Nn in (2, 3, 4):
    k = np.arange(Nn); out[f"app_N{Nn}"] = np.exp(1j * (TH[:, None] + 2 * np.pi * k[None, :]) / Nn)
np.savez(OUT, **out); json.dump(meta, open(OUTJ, "w"), indent=1); print("saved", OUT, OUTJ)
