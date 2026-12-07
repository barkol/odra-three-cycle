"""Shared helpers: ibm_aachen calibration snapshot, probe, selection of 6-qubit copies (disjoint, no coupler between copies). No QPU submissions."""
import json, pathlib, numpy as np, networkx as nx
HERE = pathlib.Path(__file__).parent; DANE = HERE / "dane"
PROBE_MAX, QFLIP = 0.012, 0.2
def cal_load(p=DANE / "kal.json"): return json.load(open(p))
def graf(cal, probe=None, wyklucz=(), cz_max=0.02, ro_max=0.05, t1_min=80., t2_min=50.):
    """Graph of healthy qubits and couplers; with the probe: drop couplers with error > PROBE_MAX and qubits with flip probability > QFLIP; coupler cost = max(calibration, probe/3.5)."""
    G = nx.Graph(); Q = {int(k): v for k, v in cal["q"].items()}
    for q, v in Q.items():
        if q in wyklucz or v["ro"] is None or v["ro"] > ro_max or v["t1"] < t1_min or v["t2"] < t2_min: continue
        if probe and probe["qubit"].get(str(q), 0) > QFLIP: continue
        G.add_node(q, ro=v["ro"], t2=v["t2"])
    for k, e in cal["cz"].items():
        a, b = map(int, k.split("-"))
        if a not in G or b not in G or e is None or e > cz_max: continue
        c = e
        if probe:
            pr = probe["coupler"].get(f"{min(a,b)}-{max(a,b)}")
            if pr is None or pr["err_per_cz"] > PROBE_MAX: continue
            c = max(e, pr["err_per_cz"] / 3.5)
        G.add_edge(a, b, err=c)
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    return G
def kopie(G, cal_all_edges, m=6, n_max=30):
    """Greedy, as aachen_mux.select_patches, but copies are separated on the full graph: no two copies are adjacent through ANY coupler of the chip."""
    H = nx.Graph(); H.add_edges_from(cal_all_edges)
    def rosnij(s):
        S = [s]
        while len(S) < m:
            c = {n for x in S for n in G[x]} - set(S)
            if not c: return None
            S.append(min(c, key=lambda n: G.nodes[n]["ro"] + np.mean([G[n][x]["err"] for x in S if G.has_edge(n, x)])))
        return S
    cand = []
    for s in G:
        S = rosnij(s)
        if S:
            sub = G.subgraph(S); cand.append((np.mean([d["err"] for *_, d in sub.edges(data=True)]) + np.mean([G.nodes[i]["ro"] for i in S]) + np.mean([1 / G.nodes[i]["t2"] for i in S]), S))
    cand.sort(key=lambda x: x[0]); out = []; used = set()
    for sc, S in cand:
        if set(S) & used or any(n in used for x in S for n in H[x]): continue
        out.append(S); used |= set(S)
        if len(out) >= n_max: break
    return out
