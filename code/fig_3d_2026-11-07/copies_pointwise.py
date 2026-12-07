#!/usr/bin/env python3
"""Class of every Aachen copy from the point estimator (reconstruction + tracking on the measured counts, no bootstrap),
the same measure in both runs (text: 4 of 8 controls in run 1, 7 of 10 in run 2). Output -> data/copies_pointwise.json.
Requires qiskit (see README)."""
import os, sys, json
os.environ['SPARK_BACKEND'] = 'clean'
TU = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f"{TU}/../..")
sys.path.insert(0, f"{ROOT}/manuscript/code")
import run_spark_v5 as R
B = f"{ROOT}/code/run_artifacts/"; KEYS = list(R.tomo_circuits('target', 0.5).keys()); out = {}
for run, d in (("run1", "hardware_IBM_aachen_2026-10-03"), ("run2", "hardware_IBM_aachen_2026-10-04")):
    meta = json.load(open(B + d + '/meta.json')); cnt = {}
    for j in (0, 1):
        for pi, kd in json.load(open(B + d + f'/counts_job{j}.json')).items(): cnt.setdefault(pi, {}).update(kd)
    rows = []
    for pi, (name, kind, dt, r, S) in enumerate(meta['asg']):
        pcs = [{k: cnt[str(pi)][k][n] for k in KEYS} for n in range(19)]
        pm = R.track_braid([R.reconstruct_M(x, 5, dt) for x in pcs])[1]
        rows.append(dict(patch=pi, cfg=name, qubits=S, perm=[int(x) for x in pm], type=R.cycle_type(pm)))
    out[run] = rows
n1 = sum(r['type'] == 'identity' for r in out['run1'] if r['cfg'] == 'C05'); n2 = sum(r['type'] == 'identity' for r in out['run2'] if r['cfg'] == 'C05')
assert (n1, n2) == (4, 7), (n1, n2)
json.dump(out, open(f"{TU}/data/copies_pointwise.json", "w"), indent=1); print("saved; controls with identity:", n1, "/8,", n2, "/10")
