"""Blender 4.5 headless, 3D figures of the paper. Input: data/compute_3d.npz, data/compute_3d.json (read only).
Usage: blender -b -P blender_3d.py -- <panel> <name> <az> <el> <W> <H> <samples> [panel options]
panels: koncept (concept) | warkocz (braid) <key> <R> [ideal_only] | chip <1|2> | zastosowanie (application) | siec_v7 (v7 network) | spark [chip|warstwy (layers)]
Output: render/<name>.png (RGBA) + render/<name>_anchors.json (2D positions of the label anchors, pixels)."""
import bpy, json, math, sys, os
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
TU = os.path.dirname(os.path.abspath(sys.argv[sys.argv.index("-P") + 1])); args = sys.argv[sys.argv.index("--") + 1:]
panel, nazwa, az, el, W, H, SAMPLES = args[0], args[1], float(args[2]), float(args[3]), int(args[4]), int(args[5]), int(args[6]); opt = args[7:]
D = np.load(os.path.join(TU, "data", "compute_3d.npz")); MJ = json.load(open(os.path.join(TU, "data", "compute_3d.json")))
os.makedirs(os.path.join(TU, "render"), exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
def hexc(h): return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
def lin(c): return [(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c]
# Wong palette, roles as in fig_style.py: branches k=0,1,2 = verm/blue/green, 4th = sky, loop/feedback link = purple
WONG = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}
BR = ["verm", "blue", "green", "sky", "purple"]
def mat(name, rgb, rough=0.45, alpha=1.0, metal=0.0, coat=0.0, emit=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pb.inputs["Base Color"].default_value = (*lin(rgb), 1); pb.inputs["Roughness"].default_value = rough; pb.inputs["Metallic"].default_value = metal
    pb.inputs["Coat Weight"].default_value = coat
    if emit: pb.inputs["Emission Color"].default_value = (*lin(rgb), 1); pb.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader"); mx.inputs[0].default_value = alpha
        nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(pb.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0])
    else: nt.links.new(pb.outputs[0], out.inputs[0])
    return m
MW = {k: mat(k, hexc(v), 0.35, coat=0.3) for k, v in WONG.items()}
M_INK = mat("ink", (0.12, 0.12, 0.12), 0.6); M_GR = mat("grid", (0.72, 0.72, 0.72), 0.7); M_FL = mat("floor", (0.90, 0.91, 0.93), 0.9)
M_GR2 = mat("ghost_ring", (0.45, 0.45, 0.45), 0.5); M_GHOST = mat("ghost", (0.50, 0.50, 0.50), 0.6, alpha=0.6)
M_CHIP = mat("chip", (0.80, 0.82, 0.86), 0.55, coat=0.2); M_QB = mat("qubit", (0.60, 0.61, 0.64), 0.4, coat=0.3); M_CPL = mat("coupler", (0.68, 0.69, 0.72), 0.5)
M_GOLD = mat("gold", (0.83, 0.69, 0.22), 0.3, metal=0.9)
def tube(pts, r, m, name="t", closed=False):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r; cu.bevel_resolution = 6; cu.use_fill_caps = True
    sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts): sp.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1)
    sp.use_cyclic_u = closed; ob = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(ob); ob.data.materials.append(m); return ob
def sph(c, r, m, name="s"):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=c, segments=48, ring_count=24); ob = bpy.context.active_object; ob.data.materials.append(m); ob.name = name
    bpy.ops.object.shade_smooth(); return ob
def cone(tip, direction, r, L, m):
    d = Vector(direction).normalized(); base = Vector(tip) - d * L
    bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=0, depth=L, location=(base + Vector(tip)) / 2, vertices=32)
    ob = bpy.context.active_object; ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); ob.data.materials.append(m); bpy.ops.object.shade_smooth(); return ob
def cyl(a, b, r, m, verts=24):
    a, b = Vector(a), Vector(b); d = b - a
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, location=(a + b) / 2, vertices=verts)
    ob = bpy.context.active_object; ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); ob.data.materials.append(m); return ob
def box(c, s, m, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=c); ob = bpy.context.active_object; ob.scale = s; ob.data.materials.append(m)
    if bevel:
        bv = ob.modifiers.new("bv", "BEVEL"); bv.width = bevel; bv.segments = 4
    return ob
def ring(c, R, r, m, axis=(0, 0, 1), n=96):
    a = Vector(axis).normalized(); u = a.orthogonal().normalized(); v = a.cross(u)
    pts = [Vector(c) + R * (math.cos(t) * u + math.sin(t) * v) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    return tube(pts, r, m, "ring", closed=True)
def arrow(a, b, m, r=0.07, head=(0.17, 0.42), shrink=(0.0, 0.0), bend=None, dashed=False, n=40):
    """arrow a->b (optionally bent by the vector bend * sin(pi t)); returns the midpoint"""
    a, b = Vector(a), Vector(b); d = (b - a).normalized(); s, e = a + d * shrink[0], b - d * shrink[1]
    pts = [s + (e - s) * t + (Vector(bend) * math.sin(math.pi * t) if bend is not None else Vector()) for t in np.linspace(0, 1, n)]
    body = pts[:-6]
    if dashed:
        seg = 4
        for q in range(0, len(body) - seg, 2 * seg - 2): tube(body[q:q + seg], r * 0.8, m)
    else: tube(body, r, m)
    cone(pts[-1], pts[-1] - pts[-4], head[0], head[1], m); return pts[len(pts) // 2], pts
anch = {}; TARGET = Vector((0, 0, 0))

# ------------------------------------------------------------------ concept (Fig. 1a)
if panel == "koncept":
    # processor tile, three ring modes, cascade a2->a1->a0, feedback link c: a0->a2 (bridge over the tile with a theta phase dial)
    box((0, 0, -0.62), (7.4, 5.6, 0.22), M_CHIP, bevel=0.06)
    for x in np.linspace(-3.4, 3.4, 9): cyl((x, -2.65, -0.505), (x, 2.65, -0.505), 0.008, M_CPL, 8)
    for y in np.linspace(-2.5, 2.5, 7): cyl((-3.55, y, -0.505), (3.55, y, -0.505), 0.008, M_CPL, 8)
    R0 = 1.75; ang = [math.radians(a) for a in (90, 210, 330)]
    P = [Vector((R0 * math.cos(t), R0 * math.sin(t), 0)) for t in ang]; RN = 0.40
    for k, p in enumerate(P):
        sph(p, RN, MW["blue"], f"a{k}"); cyl(p + Vector((0, 0, -0.5)), p + Vector((0, 0, -RN + 0.05)), 0.06, M_GOLD)
        anch[f"a{k}"] = tuple(p)
    def outward(i, j, s=1.0):
        mid = (P[i] + P[j]) / 2; return mid.normalized() * s
    # cascade (one-way): 2->1, 1->0, bent slightly outwards
    m21, _ = arrow(P[2], P[1], M_INK, 0.07, shrink=(RN + 0.08, RN + 0.10), bend=outward(2, 1, 0.25))
    m10, _ = arrow(P[1], P[0], M_INK, 0.07, shrink=(RN + 0.08, RN + 0.10), bend=outward(1, 0, 0.25))
    anch["e21"] = tuple(m21); anch["e10"] = tuple(m10)
    # feedback link 0 -> 2: arc over the tile
    a, b = P[0], P[2]; pts = []
    for t in np.linspace(0, 1, 120):
        q = a + (b - a) * t + outward(0, 2, 0.35) * math.sin(math.pi * t); pts.append(Vector((q.x, q.y, 1.7 * math.sin(math.pi * t))))
    tube(pts[7:-15], 0.085, MW["purple"], "c"); cone(pts[-8], pts[-8] - pts[-13], 0.19, 0.45, MW["purple"])
    top = pts[60]; ring(top, 0.42, 0.035, M_INK, axis=(0, 0, 1)); sph(top + Vector((0.30, -0.30, 0)), 0.085, M_INK)
    cone(top + Vector((-0.30, -0.30, 0)), Vector((1, -1, 0)), 0.07, 0.2, M_INK)
    anch["c"] = tuple(top); anch["dial"] = tuple(top + Vector((0, 0, 0.45)))
    # collisions: an ancilla at every bond (vermillion), dashed collision line and reset (arrow down to the "drain")
    for (i, j), nm in (((2, 1), "anc21"), ((1, 0), "anc10"), ((0, 2), "anc02")):
        mid = (P[i] + P[j]) / 2; o = mid.normalized(); q = mid + o * 1.05 + Vector((0, 0, -0.05))
        sph(q, 0.25, MW["verm"], nm)
        for pp in (P[i], P[j]):
            d = (q - pp); L = d.length; d = d.normalized()
            for s0 in np.arange(RN + 0.05, L - 0.27, 0.22): tube([pp + d * s0, pp + d * min(s0 + 0.11, L - 0.27)], 0.028, MW["verm"])
        # reset: arrow down, into the tile
        cone(q + Vector((0, 0, -0.62)), Vector((0, 0, -1)), 0.11, 0.24, MW["verm"]); cyl(q + Vector((0, 0, -0.27)), q + Vector((0, 0, -0.45)), 0.035, MW["verm"])
        ring(q + Vector((0, 0, -0.505)), 0.22, 0.025, MW["verm"])
        anch[nm] = tuple(q); anch[nm + "_reset"] = tuple(q + Vector((0, 0, -0.5)))
    anch["box"] = [(-3.7, -2.8, -0.73), (3.7, 2.8, -0.73), (-3.7, 2.8, -0.73), (3.7, -2.8, -0.73), (0, 0, 2.9), (-2.5, 1.5, 2.0)]
    TARGET = Vector((0, 0, 0.2))

# ------------------------------------------------------------------ braid (column: vertical axis theta, horizontal Re, Im lambda)
elif panel == "warkocz":
    key = opt[0]; Rb = float(opt[1]); ideal_only = len(opt) > 2 and opt[2] == "ideal"; HZ = 4.2; x0 = 0.0
    for zq in (0.0, HZ): ring((x0, 0, zq), Rb, 0.012, M_GR)
    tube([(x0, 0, -0.02), (x0, 0, HZ + 0.02)], 0.012, M_GR)
    for zz in np.linspace(0, HZ, 5)[1:-1]: ring((x0, 0, zz), Rb, 0.006, M_GR)
    bpy.ops.mesh.primitive_cylinder_add(radius=Rb * 1.05, depth=0.06, location=(x0, 0, -0.06), vertices=128); bpy.context.active_object.data.materials.append(M_FL)
    # Re (x) and Im (y) axes on the floor
    for dvec, nm in (((1, 0, 0), "re"), ((0, 1, 0), "im")):
        e = Vector(dvec) * Rb * 0.95; tube([-e + Vector((0, 0, 0.005)), e + Vector((0, 0, 0.005))], 0.008, M_GR2); anch[f"ax_{nm}"] = tuple(e * 1.08)
    th = D["theta"]; zf = th / (2 * np.pi) * HZ
    def odsun(p, s=0.40):
        dx = p[0] - x0; ux = (1.0 if dx >= 0 else -1.0) if abs(dx) > 0.15 else 1.0; return (p[0] + s * ux, p[1], p[2])
    def duch(p): ring((p[0], p[1], HZ), 0.19, 0.026, M_GR2)
    if key.startswith("v7_") or key.startswith("app_"):
        L = D[key]; perm = MJ[key]["perm"] if key in MJ else list(range(L.shape[1]))
        for k in range(L.shape[1]):
            pts = [(x0 + L[n, k].real, L[n, k].imag, zf[n]) for n in range(0, len(th), 2)]; pts[-1] = (x0 + L[-1, k].real, L[-1, k].imag, HZ)
            tube(pts, 0.05, MW[BR[k]], f"s{k}"); sph(pts[0], 0.11, MW[BR[k]]); sph(pts[-1], 0.11, MW[BR[k]]); duch(pts[0])
            anch[f"b{k}"] = pts[0]; anch[f"t{k}"] = pts[-1]; anch[f"bl{k}"] = odsun(pts[0]); anch[f"tl{k}"] = odsun(pts[-1])
    else:
        idl = D["ideal_" + key]; lm = D["meas_" + key]; thn = D["theta19"]; po = MJ[key]["perm_reported"]
        for k in range(3):
            pid = [(x0 + idl[n, k].real, idl[n, k].imag, zf[n]) for n in range(len(th))]
            if ideal_only:
                tube(pid[::2] + [pid[-1]], 0.05, MW[BR[k]], f"i{k}"); sph(pid[0], 0.11, MW[BR[k]]); sph(pid[-1], 0.11, MW[BR[k]]); duch(pid[0])
                anch[f"b{k}"] = pid[0]; anch[f"t{k}"] = pid[-1]; anch[f"bl{k}"] = odsun(pid[0]); anch[f"tl{k}"] = odsun(pid[-1]); continue
            tube(pid, 0.018, M_GHOST, f"ideal{k}")
            pts = [(x0 + lm[n, k].real, lm[n, k].imag, thn[n] / (2 * np.pi) * HZ) for n in range(19)]
            end = (x0 + lm[0, po[k]].real, lm[0, po[k]].imag, HZ); tube(pts + [end], 0.03, MW[BR[k]], f"m{k}")
            for q in pts: sph(q, 0.075, MW[BR[k]])
            sph(end, 0.11, MW[BR[k]]); duch(pts[0])
            anch[f"b{k}"] = pts[0]; anch[f"t{k}"] = end; anch[f"bl{k}"] = odsun(pts[0]); anch[f"tl{k}"] = odsun(end)
    anch["box"] = [(-Rb - 0.05, -Rb, 0), (Rb + 0.05, Rb, 0), (-Rb, -Rb, HZ), (Rb, Rb, HZ), (-Rb, Rb, HZ), (Rb, -Rb, 0)]
    anch["z0"] = (x0 - Rb, 0, 0); anch["z1"] = (x0 - Rb, 0, HZ); anch["top"] = (x0, 0, HZ); anch["bot"] = (x0, -Rb, 0)
    TARGET = Vector((0, 0, HZ / 2))

# ------------------------------------------------------------------ chip (Fig. 3a,b): 156 qubits of ibm_aachen, copies of run 1 or 2
elif panel in ("chip", "zastosowanie"):
    xy = D["chip_xy"]; E = D["chip_edges"]; S = 0.55
    def pos(q, z=0.0): return Vector((S * (xy[q][0] - 7.5), S * (xy[q][1] + 7.5), z))
    if panel == "chip":
        rows = MJ["run1" if opt[0] == "1" else "run2"]; qsel = None
    else:   # application: part of the chip, three patches
        qsel = set(q for q in range(156) if -2 * 1 - 0.1 < xy[q][1] <= 0 + 0.1)   # top 2 rows + bridges
        rows = []
    cx = [pos(q).x for q in range(156) if qsel is None or q in qsel]; cy = [pos(q).y for q in range(156) if qsel is None or q in qsel]
    x0, x1, y0, y1 = min(cx) - 0.5, max(cx) + 0.5, min(cy) - 0.5, max(cy) + 0.5
    box(((x0 + x1) / 2, (y0 + y1) / 2, -0.16), (x1 - x0, y1 - y0, 0.14), M_CHIP, bevel=0.04)
    CFG = {"T05": "blue", "C05": "orange", "T015": "green", "T030": "purple"}
    used = {}
    for r in rows:
        for q in r["qubits"]: used[q] = r
    for a, b in E:
        if qsel is not None and not (a in qsel and b in qsel): continue
        both = a in used and b in used and used[a] is used[b]
        cyl(pos(a, 0.0), pos(b, 0.0), 0.06 if both else 0.035, MW[CFG[used[a]["cfg"]]] if both else M_CPL, 12)
    for q in range(156):
        if qsel is not None and q not in qsel: continue
        if q in used:
            r = used[q]; sph(pos(q, 0.0), 0.17, MW[CFG[r["cfg"]]], f"q{q}")
        else: sph(pos(q, 0.0), 0.10, M_QB, f"q{q}")
    for k, r in enumerate(rows):
        c = sum((pos(q) for q in r["qubits"]), Vector()) / len(r["qubits"]); anch[f"p{k}"] = tuple(c + Vector((0, 0, 0.25)))
        if r["faulty"]:
            for q in r["qubits"]:
                if q in (41, 127): ring(pos(q, 0.0), 0.27, 0.035, M_INK); anch[f"f{k}"] = tuple(pos(q, 0.3))
    if panel == "zastosowanie":
        # three rings (cycles of the permutation sigma) on disjoint patches, a small braid N=3, 2, 4 above each
        plyt = [("N3", [0, 1, 2, 3, 4, 16], 3, 0.0), ("N2", [6, 7, 8, 17], 2, 0.0), ("N4", [10, 11, 12, 13, 14, 15, 18, 19], 4, 0.0)]
        for nm, qs, Nn, _ in plyt:
            for a, b in E:
                if a in qs and b in qs: cyl(pos(a, 0.0), pos(b, 0.0), 0.06, MW["purple"], 12)
            for q in qs: sph(pos(q, 0.0), 0.17, MW["purple"])
            c = sum((pos(q) for q in qs), Vector()) / len(qs); HZb, Rr = 1.9, 0.62
            base = c + Vector((0, 0, 0.55)); ring(base, Rr * 1.05, 0.012, M_GR); ring(base + Vector((0, 0, HZb)), Rr * 1.05, 0.012, M_GR)
            tube([c + Vector((0, 0, 0.12)), base], 0.015, M_GR2)
            L = D[f"app_N{Nn}"]; zf = D["theta"] / (2 * np.pi) * HZb
            for k in range(Nn):
                pts = [base + Vector((Rr * L[n, k].real, Rr * L[n, k].imag, zf[n])) for n in range(0, len(zf), 3)]
                pts[-1] = base + Vector((Rr * L[-1, k].real, Rr * L[-1, k].imag, HZb))
                tube(pts, 0.04, MW[BR[k]]); sph(pts[0], 0.08, MW[BR[k]]); sph(pts[-1], 0.08, MW[BR[k]]); ring((pts[0].x, pts[0].y, base.z + HZb), 0.13, 0.02, M_GR2)
            anch[f"{nm}_top"] = tuple(base + Vector((0, 0, HZb + 0.25))); anch[f"{nm}_chip"] = tuple(c); anch[f"{nm}_side"] = tuple(base + Vector((Rr + 0.15, 0, HZb / 2)))
        anch["box"] = [(x0, y0, -0.23), (x1, y1, -0.23), (x0, y1, -0.23), (x1, y0, -0.23), (x0 + 1, y1, 3.0), (x1 - 1, y1, 3.0), (x0 + 1, y0, 3.0), (x1 - 1, y0, 3.0)]
    else:
        anch["box"] = [(x0, y0, -0.23), (x1, y1, -0.23), (x0, y1, -0.23), (x1, y0, -0.23), (x0, y0, 0.3), (x1, y1, 0.3)]
    TARGET = Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0.0))

# ------------------------------------------------------------------ v7 network (Fig. 5a): three modes, b: 2->0, cascade 2->1->0, c: 0->2
elif panel == "siec_v7":
    box((0, 0, -0.55), (6.0, 4.6, 0.2), M_CHIP, bevel=0.06)
    P = {0: Vector((-1.9, -0.9, 0)), 1: Vector((0, 1.35, 0)), 2: Vector((1.9, -0.9, 0))}; RN = 0.40
    for k, p in P.items(): sph(p, RN, MW["blue"], f"a{k}"); anch[f"a{k}"] = tuple(p)
    m21, _ = arrow(P[2], P[1], M_INK, 0.07, shrink=(RN + 0.08, RN + 0.10), bend=(0.25, 0.2, 0))
    m10, _ = arrow(P[1], P[0], M_INK, 0.07, shrink=(RN + 0.08, RN + 0.10), bend=(-0.25, 0.2, 0))
    m20, _ = arrow(P[2], P[0], MW["sky"], 0.08, shrink=(RN + 0.08, RN + 0.10), bend=(0, -0.35, 0))
    anch["e21"] = tuple(m21); anch["e10"] = tuple(m10); anch["e20"] = tuple(m20)
    a, b = P[0], P[2]; pts = []
    for t in np.linspace(0, 1, 120):
        q = a + (b - a) * t; pts.append(Vector((q.x, q.y, 2.1 * math.sin(math.pi * t))))
    tube(pts[7:-15], 0.085, MW["purple"], "c"); cone(pts[-8], pts[-8] - pts[-13], 0.19, 0.45, MW["purple"])
    top = pts[60]; ring(top, 0.42, 0.035, M_INK, axis=(1, 0, 0)); sph(top + Vector((0, 0.42, 0)), 0.085, M_INK)
    anch["c"] = tuple(top); anch["dial"] = tuple(top + Vector((0, 0, 0.45)))
    anch["box"] = [(-3.0, -2.3, -0.65), (3.0, 2.3, -0.65), (-3.0, 2.3, -0.65), (3.0, -2.3, -0.65), (0, 0, 2.2)]
    TARGET = Vector((0, 0, 0.3))

# ------------------------------------------------------------------ spark (IQM Spark "Odra"): star of 5 qubits; option: chip | warstwy (layers)
elif panel == "spark":
    tryb = opt[0]
    # physical 0..4 = QB1..QB5, centre QB3 (index 2), centre-leaf couplers (run_spark_v5.STAR / iqm_spark_backend.ADONIS_COUPLING)
    PQ = {2: Vector((0, 0, 0)), 0: Vector((-2.2, 2.2, 0)), 1: Vector((2.2, 2.2, 0)), 3: Vector((-2.2, -2.2, 0)), 4: Vector((2.2, -2.2, 0))}
    LAY = [2, 3, 0, 4, 1]      # final layout (logical -> physical) from the checkpoint of the run of 29.09 (spark_v5_ckpt.json)
    ROLE = {LAY[0]: ("blue", "a0"), LAY[1]: ("blue", "a1"), LAY[2]: ("blue", "a2"), LAY[3]: ("verm", "anc3"), LAY[4]: ("verm", "anc4")}
    box((0, 0, -0.32), (7.6, 7.6, 0.3), M_CHIP, bevel=0.08)
    for i in range(12):   # contact pads on the edge
        t = -3.3 + i * 0.6
        for (x, y) in ((t, 3.55), (t, -3.55), (3.55, t), (-3.55, t)): box((x, y, -0.15), (0.32, 0.32, 0.04), M_GOLD)
    def krzyz(c, m, L=0.55, w=0.16):
        box((c.x, c.y, c.z + 0.02), (2 * L, w, 0.1), m); box((c.x, c.y, c.z + 0.02), (w, 2 * L, 0.1), m)
    for q, c in PQ.items():
        m = MW[ROLE[q][0]] if tryb == "warstwy" else M_GOLD
        krzyz(c, m); anch[f"Q{q}"] = tuple(c + Vector((0, 0, 0.1)))
        if q != 2:
            a = c + (PQ[2] - c).normalized() * 0.75; b = PQ[2] + (c - PQ[2]).normalized() * 0.75
            cyl(a + Vector((0, 0, 0.0)), b + Vector((0, 0, 0.0)), 0.07, M_CPL, 16)
            mid = (a + b) / 2; box((mid.x, mid.y, 0.0), (0.28, 0.28, 0.12), M_INK); anch[f"C{q}"] = tuple(mid)
            # readout resonator: meander next to the qubit, outwards
            o = (c - PQ[2]).normalized(); u = Vector((-o.y, o.x, 0)); st = c + u * 0.75; pts = []
            for k in range(6): pts += [st + u * (0.11 * k) + o * (0.22 if k % 2 else -0.22)]
            tube(pts, 0.03, M_GR2); anch[f"R{q}"] = tuple(pts[-1])
    if tryb == "warstwy":
        # logical layer above the chip: ring a0,a1,a2 (cascade 2->1->0, link 0->2) + ancillas, projection lines to the positions at readout
        Z = 3.0; LP = {}
        for lq, ph in enumerate(LAY): LP[lq] = PQ[ph] * 0.85 + Vector((0, 0, Z))
        bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, Z - 0.35)); pl = bpy.context.active_object; pl.scale = (6.6, 6.6, 1); pl.data.materials.append(mat("plane", (0.85, 0.88, 0.95), 0.8, alpha=0.35))
        for lq, p in LP.items():
            sph(p, 0.34 if lq < 3 else 0.26, MW["blue"] if lq < 3 else MW["verm"]); anch[f"L{lq}"] = tuple(p)
            ph = PQ[LAY[lq]]; n = 14
            for k in range(n):
                if k % 2 == 0: tube([p + (ph + Vector((0, 0, 0.2)) - p) * (k / n), p + (ph + Vector((0, 0, 0.2)) - p) * ((k + 1) / n)], 0.02, M_GR2)
        for i, j, m in ((2, 1, M_INK), (1, 0, M_INK), (0, 2, MW["purple"])):
            arrow(LP[i], LP[j], m, 0.06, head=(0.14, 0.34), shrink=(0.42, 0.44))
        for (i, j), an in (((1, 0), 3), ((2, 1), 4), ((0, 2), 3)):
            mid = (LP[i] + LP[j]) / 2
            for s0 in np.linspace(0, 1, 9)[:-1:2]: tube([mid + (LP[an] - mid) * s0, mid + (LP[an] - mid) * (s0 + 0.12)], 0.025, MW["verm"])
        anch["plane"] = (-3.3, 3.3, Z - 0.35)
        anch["box"] = [(-3.8, -3.8, -0.47), (3.8, 3.8, -0.47), (-3.8, 3.8, -0.47), (3.8, -3.8, -0.47), (-3.3, -3.3, Z), (3.3, 3.3, Z), (-3.3, 3.3, Z), (3.3, -3.3, Z)]
        TARGET = Vector((0, 0, 1.3))
    else:
        anch["box"] = [(-3.8, -3.8, -0.47), (3.8, 3.8, -0.47), (-3.8, 3.8, -0.47), (3.8, -3.8, -0.47), (0, 0, 0.3)]
        TARGET = Vector((0, 0, 0))
else:
    raise SystemExit("unknown panel " + panel)

sc = bpy.context.scene
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 0.55
bpy.ops.object.light_add(type="SUN", location=(-6, -8, 14)); su = bpy.context.active_object; su.data.energy = 3.0; su.data.angle = math.radians(14); su.rotation_euler = (math.radians(40), math.radians(10), math.radians(-30))
bpy.ops.object.light_add(type="AREA", location=(6, -4, 6)); ar = bpy.context.active_object; ar.data.energy = 120; ar.data.size = 6; ar.rotation_euler = (math.radians(55), 0, math.radians(55))
bpy.ops.object.camera_add(); cam = bpy.context.active_object; sc.camera = cam; cam.data.type = "ORTHO"; cam.data.sensor_fit = "HORIZONTAL"
d = 60.0; azr, elr = math.radians(az), math.radians(el)
cam.location = TARGET + Vector((d * math.cos(elr) * math.sin(azr), -d * math.cos(elr) * math.cos(azr), d * math.sin(elr)))
cam.rotation_euler = (TARGET - cam.location).to_track_quat("-Z", "Y").to_euler(); cam.data.clip_end = 200
sc.render.resolution_x, sc.render.resolution_y = W, H; bpy.context.view_layer.update()
inv = cam.matrix_world.inverted(); pts = [inv @ Vector(c) for c in anch["box"]]
xs, ys = [q.x for q in pts], [q.y for q in pts]; asp = H / W
sc_w = max((max(xs) - min(xs)) * 1.08, (max(ys) - min(ys)) * 1.10 / asp)
if os.environ.get("ORTHO"): sc_w = float(os.environ["ORTHO"])   # common column scale within one figure
cam.data.ortho_scale = sc_w
cam.data.shift_x = ((max(xs) + min(xs)) / 2) / sc_w; cam.data.shift_y = ((max(ys) + min(ys)) / 2) / sc_w; bpy.context.view_layer.update()
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 6
sc.render.film_transparent = True; sc.view_settings.view_transform = "Standard"; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
sc.render.threads_mode = "FIXED"; sc.render.threads = 24
def proj(v): q = world_to_camera_view(sc, cam, Vector(v)); return [float(q.x * W), float((1 - q.y) * H)]
def conv(o):
    if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, Vector)) and len(o) == 3 and not isinstance(o[0], (list, tuple, Vector)): return proj(o)
    if isinstance(o, list): return [conv(t) for t in o]
    return o
out = os.path.join(TU, "render", nazwa)
json.dump({"W": W, "H": H, "az": az, "el": el, "ortho": sc_w, "pix": conv(anch)}, open(out + "_anchors.json", "w"))
sc.render.filepath = out + ".png"; bpy.ops.render.render(write_still=True); print("RENDER OK", out, "ortho", round(sc_w, 3))
