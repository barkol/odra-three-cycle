"""Snapshot of the ibm_aachen target (read-only, no QPU) + usage."""
import json, time
from qiskit_ibm_runtime import QiskitRuntimeService as S
s = S(name="eu-de-aachen-156"); b = s.backend("ibm_aachen"); t = b.target; pr = b.properties(); u = s.usage()
def P(f,i):
    try: return f(i)*1e6
    except Exception: return 0.0
q = {}
for i in range(b.num_qubits):
    m = t["measure"].get((i,)); r = t["reset"].get((i,)) if "reset" in t else None
    q[i] = dict(ro=m.error if m else None, t1=P(pr.t1,i), t2=P(pr.t2,i), reset_err=r.error if r else None, reset_ns=(r.duration * 1e9 if r and r.duration else None), sx=t["sx"][(i,)].error, ro_ns=m.duration * 1e9 if m else None)
cz = {}
for (a, c), v in t["cz"].items():
    k = f"{min(a,c)}-{max(a,c)}"
    if v is not None and v.error is not None: cz[k] = min(v.error, cz.get(k, 1.0))
json.dump(dict(taken=time.strftime("%F %T"), last_update=str(pr.last_update_date), usage={k: u.get(k) for k in ("usage_consumed_seconds", "usage_limit_seconds", "usage_remaining_seconds")}, rep_delay=b.configuration().default_rep_delay if hasattr(b.configuration(), "default_rep_delay") else None, q=q, cz=cz), open("dane/kal.json", "w"), indent=0)
print("kal", pr.last_update_date, u.get("usage_remaining_seconds"), len(q), len(cz))
