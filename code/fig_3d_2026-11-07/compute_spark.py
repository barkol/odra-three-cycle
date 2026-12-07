#!/usr/bin/env python3
"""IQM Spark (Odra) architecture for the figure: reproduction of the v5 compilation (star, same seed) -> data/compute_spark.json.
Requires qiskit (see README): SPARK_BACKEND=clean python compute_spark.py. Compute-if-missing (--force recomputes).
Writes: initial and final layout (logical -> physical), number of CZ on every coupler, resets, qubit occupancy (idle time, ALAP).
Check: the CZ count (32) and the final layout [2,3,0,4,1] must agree with the checkpoint of the hardware run of 29.09."""
import os, sys, json, collections
os.environ.setdefault("SPARK_BACKEND", "clean")
TU = os.path.dirname(os.path.abspath(__file__)); OUT = f"{TU}/data/compute_spark.json"
if os.path.exists(OUT) and "--force" not in sys.argv: print("exists", OUT); sys.exit(0)
sys.path.insert(0, os.path.abspath(f"{TU}/.."))
import run_spark_v5 as R
CK = json.load(open(os.path.abspath(f"{TU}/../run_artifacts/hardware_PWR_2026-09-29_v5/spark_v5_ckpt.json")))
sim, kw, post = R.get_backend()
out = {"star_center_physical": 2, "star_edges": [[0, 2], [1, 2], [2, 3], [2, 4]], "note": "physical 0..4 = QB1..QB5, centre QB3"}
for kind, dt in (("target", 0.5), ("control", 0.5), ("target", 0.15)):
    tag = f"{kind}:dt={dt}"; tq = R.compile_config(kind, dt, kw); d = R.describe(tq)
    hw = CK[tag]["compiled"]; assert d["cz_mean"] == hw["cz_mean"], (tag, d["cz_mean"], hw["cz_mean"]); assert d["layouts"] == hw["layouts"], (tag, d["layouts"], hw["layouts"])
    c = next(iter(tq.values())); L = c.layout
    ini = L.initial_index_layout(filter_ancillas=True); fin = L.final_index_layout()
    cz = collections.Counter(); rs = collections.Counter(); busy = collections.Counter()
    for ins in c.data:
        q = [c.find_bit(x).index for x in ins.qubits]; n = ins.operation.name
        if n == "cz": cz[tuple(sorted(q))] += 1
        if n == "reset": rs[q[0]] += 1
    # occupancy from the ALAP schedule (duration of operations other than delay / total duration)
    dur = c.duration or 0; idle = collections.Counter()
    if getattr(c, "op_start_times", None) is not None and dur:
        for ins in c.data:
            if ins.operation.name == "delay":
                for x in ins.qubits: idle[c.find_bit(x).index] += ins.operation.duration
    out[tag] = dict(cz_total=sum(cz.values()), cz_edges={f"{a}-{b}": v for (a, b), v in sorted(cz.items())}, resets={str(k): v for k, v in rs.items()},
                    initial_layout=list(ini), final_layout=list(fin), duration_dt=dur, idle_frac={str(k): round(v / dur, 3) for k, v in idle.items()} if dur else {})
    print(tag, out[tag])
json.dump(out, open(OUT, "w"), indent=1); print("saved", OUT)
