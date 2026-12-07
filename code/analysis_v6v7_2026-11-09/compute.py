#!/usr/bin/env python3
"""Independent analysis of the v6 and v7 data from Odra (K. Swiecicki, 08.11.2026). Requires qiskit (see README).
Reads: code/run_artifacts/hardware_IQM_odra_2026-11-08/spark_v{6,7}_ckpt.json (counts), calibration 2026-11-08T04_35_57*.json.
Writes: data/compute.json (scalars, classes, bootstraps) and data/compute.npz (trajectories, generators). Compute-if-missing; --force recomputes.
Bootstraps have a resumable per-block cache (data/boot_<tag>.json).

Parts:
 A. reconstruction: point class and amplitude scale s from the raw counts (compared with _analysis in the checkpoint);
 B. decomposition of the measured generator M = log(A)/dt against the generator of the ideal circuit M_ref = log(T)/dt:
    common diagonal shift (complex), mode-dependent shifts Re (damping) and Im (frequency), off-diagonal couplings;
 C. post hoc (NOT registered): does the DD-on/DD-off class return after a diagonal correction (damping, frequency) estimated
    from the same block or from the control block of the same arm;
 D. smallest gap between the eigenvalues along the loop compared with the bootstrap spread.
"""
import os, sys, json, zlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'   # LAPACK independent of the number of cores
import numpy as np
from scipy.linalg import logm, expm
TU = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f"{TU}/../..")
DANE = f"{ROOT}/code/run_artifacts/hardware_IQM_odra_2026-11-08"; OUT = f"{TU}/data"; os.makedirs(OUT, exist_ok=True)
SILA = "--force" in sys.argv
if __name__ == "__main__" and os.path.exists(f"{OUT}/compute.json") and not SILA:
    print("exists", f"{OUT}/compute.json"); sys.exit(0)

def modul(nazwa, sciezka):
    sys.path.insert(0, os.path.dirname(sciezka))
    spec = importlib.util.spec_from_file_location(nazwa, sciezka); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.path.pop(0); return m
V6 = modul("rs6", f"{ROOT}/odra_run_packages/qec4qea_spark_monodromy_v6/run_spark_v6.py")
for k in [k for k in sys.modules if k.startswith("iqm_spark_circuit")]: del sys.modules[k]
V7 = modul("rs7", f"{ROOT}/odra_run_packages/qec4qea_spark_monodromy_v7/run_spark_v7.py")
N, DT, TH = 3, 0.5, V7.THETAS
assert np.allclose(V6.THETAS, V7.THETAS)
NBOOT = 500

# ---------- ideal v6 circuit (v5 ring) as a one-step map in the single-excitation block ----------
def step_map_v6(kind, theta, dt=DT):
    from iqm_spark_circuit import coherent_bond_unitary as cbu
    def blk(U, a, c):
        O = np.eye(N, dtype=complex); v = U[0, 0]
        O[np.ix_([a, c], [a, c])] = np.array([[U[1, 1], U[1, 2]], [U[2, 1], U[2, 2]]]) / v; return O
    T = np.diag(np.exp(-1j * V6.detunings(kind) * dt)).astype(complex)       # rz(-d dt) on the excitation relative to the vacuum
    B = V6._bonds(theta)
    for i, j, g, p in B: T = blk(cbu(g, p, dt), i, j) @ T
    for i, j, g, p in B:
        G, W = V6.u1_collision(g, p, dt); s = np.arccos(min(1.0, abs(W[1, 1]))); K = np.eye(N, dtype=complex); K[i, i] = np.cos(s)
        T = blk(G.conj().T, i, j) @ K @ blk(G, i, j) @ T
    return T

# consistency check: ideal v6 map vs continuous model (class) and vs v7 map (same block functions)
for kind, want in (("target", "3-cycle"), ("control", "identity")):
    c = V6.cycle_type(V6.track_braid([logm(step_map_v6(kind, t)) / DT for t in TH])[1])
    assert c == want, (kind, c)

BLOKI = []   # (tag, package, kind/b, dd, reference function theta->T, intended class)
c6 = json.load(open(f"{DANE}/spark_v6_ckpt.json")); c7 = json.load(open(f"{DANE}/spark_v7_ckpt.json"))
for kind in ("target", "control"):
    for dd in ("on", "off"):
        BLOKI.append(dict(tag=f"v6:{kind}:dd={dd}", ck=c6, key=f"{kind}:dt=0.5:dd={dd}", ref=lambda t, k=kind: step_map_v6(k, t),
                          want={"target": "3-cycle", "control": "identity"}[kind], package="v6", kind=kind, dd=dd))
for b in (1.4, 0.2):
    for dd in ("on", "off"):
        BLOKI.append(dict(tag=f"v7:b={b}:dd={dd}", ck=c7, key=f"net:b={b}:dt=0.5:dd={dd}", ref=lambda t, bb=b: V7.step_map(bb, t, DT),
                          want=V7.want_of(b), package="v7", kind=f"b={b}", dd=dd))

def faz(bl): return [bl["ck"][bl["key"]][str(n)] for n in range(len(TH))]
def Ms_of(pcs): return [logm(V7.measured_A(pc)) / DT for pc in pcs]

wynik, tablice = {}, {}
for bl in BLOKI:
    pcs = faz(bl); A = [V7.measured_A(pc) for pc in pcs]; Ms = [logm(a) / DT for a in A]
    Tref = [bl["ref"](t) for t in TH]; Mr = [logm(t) / DT for t in Tref]
    traj, perm = V7.track_braid(Ms)
    s = float(np.mean([np.real(np.vdot(B, a)) / np.real(np.vdot(B, B)) for B, a in zip(Tref, A)]))
    an = bl["ck"].get("_analysis", {}).get(bl["key"], {})
    # B. generator decomposition
    D = np.array([np.diag(m) - np.diag(r) for m, r in zip(Ms, Mr)])              # (19,3) complex
    wsp = D.mean(axis=1)                                                         # common shift per phase
    mod = D - wsp[:, None]                                                       # mode-dependent part
    off_m = np.array([[m[i, j] for i in range(N) for j in range(N) if i != j] for m in Ms])
    off_r = np.array([[r[i, j] for i in range(N) for j in range(N) if i != j] for r in Mr])
    # couplings: modulus and phase relative to the ideal, only where the ideal has |.|>0.05
    mask = np.abs(off_r) > 0.05
    rat = np.abs(off_m[mask]) / np.abs(off_r[mask]); dph = np.angle(off_m[mask] / off_r[mask])
    # D. gap
    gaps = [min(abs(e[i] - e[j]) for i in range(N) for j in range(i + 1, N)) for e in traj]
    wynik[bl["tag"]] = dict(package=bl["package"], kind=bl["kind"], dd=bl["dd"], want=bl["want"], perm=list(perm),
        cycle_class=V7.cycle_type(perm), s=s, s_checkpoint=an.get("amplitude_scale"), cycle_class_checkpoint=an.get("type"),
        boot_checkpoint=an.get("boot"),
        common_Re=float(np.mean(wsp.real)), common_Im=float(np.mean(wsp.imag)),
        mod_Re=np.mean(mod.real, axis=0).tolist(), mod_Im=np.mean(mod.imag, axis=0).tolist(),
        mod_Im_spread_over_phases=np.std(mod.imag, axis=0).tolist(),
        coupling_abs_median=float(np.median(rat)), coupling_phase_median=float(np.median(np.abs(dph))),
        gap_min=float(min(gaps)), gap_min_phase=int(np.argmin(gaps)))
    tablice[bl["tag"].replace(":", "_").replace("=", "")] = traj
    tablice["ref_" + bl["tag"].replace(":", "_").replace("=", "")] = V7.track_braid(Mr)[0]
    print(f"{bl['tag']:22s} class {wynik[bl['tag']]['cycle_class']:13s} (ckpt {an.get('type')}), s={s:.3f} (ckpt {an.get('amplitude_scale', float('nan')):.3f}), "
          f"common Re {wynik[bl['tag']]['common_Re']:+.3f} Im {wynik[bl['tag']]['common_Im']:+.3f}, mode Re {np.round(wynik[bl['tag']]['mod_Re'],3)}, "
          f"mode Im {np.round(wynik[bl['tag']]['mod_Im'],3)}, coupling |r| {wynik[bl['tag']]['coupling_abs_median']:.2f} phase {wynik[bl['tag']]['coupling_phase_median']:.2f}, gap {min(gaps):.3f}")

# ---------- C. post hoc corrections ----------
def korekta(Ms, Mr, czesc):
    D = np.mean([np.diag(r) - np.diag(m) for r, m in zip(Mr, Ms)], axis=0)
    if czesc == "Re": d = np.real(D) - np.real(D).mean()
    elif czesc == "Im": d = 1j * (np.imag(D) - np.imag(D).mean())
    else: d = D - D.mean()
    return d

def klasa_po(Ms, d): return V7.cycle_type(V7.track_braid([m + np.diag(d) for m in Ms])[1])

def boot_kor(bl, ref_bl, czesc, rng):
    """bootstrap of the class after a diagonal correction (part Re/Im/both) from ref_bl (None = no correction); resumable cache"""
    nazwa = f"{OUT}/boot_{bl['tag']}_{ref_bl['tag'] if ref_bl else 'none'}_{czesc}.json".replace(":", "_").replace("=", "")
    if os.path.exists(nazwa) and not SILA: return json.load(open(nazwa))
    rng = np.random.default_rng([20261109, zlib.crc32(os.path.basename(nazwa).encode())])   # own random stream per block: resuming from the cache does not change other blocks
    pre = V7._prep(faz(bl)); preR = V7._prep(faz(ref_bl)) if ref_bl else None
    MrR = [logm(ref_bl["ref"](t)) / DT for t in TH] if ref_bl else None
    tal = {"identity": 0, "transposition": 0, "3-cycle": 0, "failed": 0}
    for _ in range(NBOOT):
        try:
            Ms = [logm(V7.measured_A(c)) / DT for c in V7._resample(pre, rng, range(len(pre)))]
            if ref_bl:
                MR = [logm(V7.measured_A(c)) / DT for c in V7._resample(preR, rng, range(len(preR)))]
                Ms = [m + np.diag(korekta(MR, MrR, czesc)) for m in Ms]
            tal[V7.cycle_type(V7.track_braid(Ms)[1])] += 1
        except Exception:
            tal["failed"] += 1
    r = {k: v / NBOOT for k, v in tal.items()}; json.dump(r, open(nazwa, "w")); return r

rng = np.random.default_rng(20261109)
byt = {bl["tag"]: bl for bl in BLOKI}
post = {}
PLAN = []
for dd in ("on", "off"):
    t, c = byt[f"v6:target:dd={dd}"], byt[f"v6:control:dd={dd}"]
    PLAN += [(t, None, "-"), (t, t, "Re"), (t, t, "Im"), (t, t, "both"), (t, c, "Re"), (t, c, "Im"), (t, c, "both"), (c, None, "-")]
    b2, b14 = byt[f"v7:b=0.2:dd={dd}"], byt[f"v7:b=1.4:dd={dd}"]
    PLAN += [(b2, None, "-"), (b2, b14, "Re"), (b2, b14, "both"), (b14, None, "-"), (b14, b14, "Re"), (b14, b14, "Im"), (b14, b14, "both"), (b14, b2, "Re")]
for bl, ref, cz in PLAN:
    Ms = Ms_of(faz(bl))
    pkt = klasa_po(Ms, korekta(Ms_of(faz(ref)), [logm(ref["ref"](t)) / DT for t in TH], cz)) if ref else V7.cycle_type(V7.track_braid(Ms)[1])
    bo = boot_kor(bl, ref, cz, rng)
    k = f"{bl['tag']} | correction {cz} from {ref['tag'] if ref else '-'}"
    post[k] = dict(point=pkt, boot=bo, intended=bl["want"], P_intended=bo[bl["want"]])
    print(f"C {k:55s} point {pkt:13s} P({bl['want']})={bo[bl['want']]:.3f}  {bo}")

# ---------- calibration of 08.11 ----------
kal = json.load(open([f"{DANE}/{f}" for f in os.listdir(DANE) if f.startswith("2026-11-08T")][0]))
K = {o["dut_field"].replace("metrics.", ""): o["value"] for o in kal["observations"]}
qb = {}
for q in range(1, 6):
    t1 = K[f"characterization.model.QB{q}.t1_time"]; t2 = K[f"characterization.model.QB{q}.t2_time"]; te = K[f"characterization.model.QB{q}.t2_echo_time"]
    qb[f"QB{q}"] = dict(T1_us=t1 * 1e6, T2_us=t2 * 1e6, T2e_us=te * 1e6, rho=te / t2)
lay6 = c6[f"target:dt=0.5:dd=on"]["compiled"]["layouts"][0]; lay7 = c7["net:b=1.4:dt=0.5:dd=on"]["compiled"]["layouts"][0]
json.dump(dict(blocks=wynik, post_hoc=post, calibration_2026_11_08=qb, layout_v6=lay6, layout_v7=lay7,
               note="C (post hoc) is NOT a registered analysis; registered: v6 raw, v7 Re correction from b=1.4 of the same arm"),
          open(f"{OUT}/compute.json", "w"), indent=1)
np.savez(f"{OUT}/compute.npz", theta=np.array(TH), **tablice)
print("saved", f"{OUT}/compute.json")
