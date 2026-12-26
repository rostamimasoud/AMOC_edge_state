"""Blender scene for panel a of the geometry figure: trajectories that leave the edge state at sigma0 = 0.9, with time as height,
above the final-state map of the coupled model; rendered with Cycles, labels added later in vector.
Usage: blender -b --factory-startup -t 4 --python geometry_scene.py -- DATA_DIR OUT_DIR RES_PERCENT SAMPLES
DATA_DIR holds tree.csv, attractor_on.csv, attractor_off.csv, edge_track.csv and map_wide_rows*.csv with map_wide_axes.txt.
Writes OUT_DIR/geometry_a.png and OUT_DIR/geometry_a_anchors.json (label anchors, origin bottom left, in units of width and height).
"""
import sys, json, math, os, glob
import numpy as np
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:]
DD, OUT, RES, SPP = argv[0], argv[1], int(argv[2]), int(argv[3])
os.makedirs(OUT, exist_ok=True)
PANELS = "g"

C_ON, C_OFF, C_EDGE, C_GOLD = "#1b4f93", "#e5706a", "#2b2b2b", "#e8a33d"


def rgb(h, a=1.0):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return (*lin, a)


def new_scene(panel="a"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = SPP; sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"; sc.render.threads = 4
    sc.render.resolution_x, sc.render.resolution_y = (2600, 1000) if panel == "c" else (1700, 1050)
    sc.render.resolution_percentage = RES
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
    w = bpy.data.worlds.new("w"); w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.55
    sc.world = w
    return sc


def material(name, color, rough=0.45, coat=0.15, emit=0.0, alpha=1.0, metal=0.0, vcol=False, transmission=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgb(color) if isinstance(color, str) else color
    b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    if emit > 0:
        b.inputs["Emission Color"].default_value = rgb(color); b.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    if transmission > 0:
        b.inputs["Transmission Weight"].default_value = transmission
    if vcol:
        n = m.node_tree.nodes.new("ShaderNodeVertexColor"); n.layer_name = "Col"
        m.node_tree.links.new(n.outputs["Color"], b.inputs["Base Color"])
    return m


def unlit(name, vcol=True, color="#ffffff"):
    """emission only: the colour in the image equals the colour of the mesh (Standard view transform), no gloss, no shading;
    invisible to diffuse and glossy rays, so it lights nothing else"""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.0
    em.inputs["Color"].default_value = rgb(color)
    if vcol:
        n = nt.nodes.new("ShaderNodeVertexColor"); n.layer_name = "Col"; nt.links.new(n.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
    return m


def unlit_object(ob):
    for k in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_shadow"):
        if hasattr(ob, k):
            setattr(ob, k, False)


def mesh_object(name, verts, faces, mat, colors=None, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces]); me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if colors is not None:
        at = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        at.data.foreach_set("color", np.asarray(colors, dtype=float).ravel().tolist())
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    if mat is not None:
        me.materials.append(mat)
    return ob


def grid_faces(nx, ny, keep=None):
    f = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            if keep is None or (keep[a] and keep[b] and keep[c] and keep[d]):
                f.append((a, b, c, d))
    return f


def tubes(name, polylines, radius, mat):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 4
    cu.use_fill_caps = True
    for pl in polylines:
        sp = cu.splines.new("POLY"); sp.points.add(len(pl) - 1)
        for i, p in enumerate(pl):
            sp.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    ob = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(ob); cu.materials.append(mat)
    return ob


def sphere(name, loc, r, mat, seg=48):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=seg, ring_count=seg // 2)
    ob = bpy.context.active_object; ob.name = name; ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob


def points(name, xyz, r, mat):
    """small spheres instanced on the vertices of a point mesh"""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in xyz], [], []); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    bpy.ops.mesh.primitive_ico_sphere_add(radius=r, subdivisions=2, location=(0, 0, 0))
    s = bpy.context.active_object; s.name = name + "_inst"; s.data.materials.append(mat); bpy.ops.object.shade_smooth()
    s.parent = ob; ob.instance_type = "VERTS"
    return ob


def arrow(name, pl, radius, mat, head=0.16):
    pl = [Vector(p) for p in pl]
    total = sum((pl[i + 1] - pl[i]).length for i in range(len(pl) - 1))
    acc, cut = 0.0, [pl[0]]
    for i in range(len(pl) - 1):
        seg = (pl[i + 1] - pl[i]).length
        if acc + seg >= total - head:
            cut.append(pl[i] + (pl[i + 1] - pl[i]) * ((total - head - acc) / seg)); break
        acc += seg; cut.append(pl[i + 1])
    tubes(name + "_shaft", [cut], radius, mat)
    tip, base = pl[-1], cut[-1]
    bpy.ops.mesh.primitive_cone_add(radius1=radius * 2.8, radius2=0.0, depth=head, location=(base + tip) / 2, vertices=32)
    c = bpy.context.active_object; c.name = name + "_head"; c.data.materials.append(mat)
    c.rotation_euler = (tip - base).to_track_quat("Z", "Y").to_euler()


def camera(loc, target, lens=50.0):
    cd = bpy.data.cameras.new("cam"); cd.lens = lens
    cam = bpy.data.objects.new("cam", cd); bpy.context.scene.collection.objects.link(cam)
    cam.location = loc; cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    bpy.context.view_layer.update()
    return cam


def lights(key=(-4.0, -5.0, 7.0), target=(0, 0, -1), energy=1400, rim=True):
    def area(loc, e, size):
        ld = bpy.data.lights.new("l", "AREA"); ld.energy = e; ld.size = size
        if hasattr(ld, "cycles") and hasattr(ld.cycles, "cast_shadow"):
            ld.cycles.cast_shadow = False                      # no cast shadows: they carry no information
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = False
        ob = bpy.data.objects.new("l", ld); bpy.context.scene.collection.objects.link(ob); ob.location = loc
        ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    area(key, energy, 6.0)
    area((6.0, -3.0, 4.0), energy * 0.35, 5.0)
    if rim:
        area((0.0, 7.0, 5.0), energy * 0.45, 6.0)


def catcher(z, size=30):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    p = bpy.context.active_object; p.is_shadow_catcher = True


def anchors(name, pts):
    bpy.context.view_layer.update()
    sc = bpy.context.scene; cam = sc.camera; out = {}
    for k, p in pts.items():
        v = world_to_camera_view(sc, cam, Vector(p)); out[k] = [v.x, v.y]
    json.dump(out, open(os.path.join(OUT, "%s_anchors.json" % name), "w"), indent=1)


def render(name):
    bpy.context.scene.render.filepath = os.path.join(OUT, "panel_%s.png" % name)
    bpy.ops.render.render(write_still=True)



def new_scene(panel="g"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = SPP; sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"; sc.render.threads = 4
    sc.render.resolution_x, sc.render.resolution_y = 1800, 1600
    sc.render.resolution_percentage = RES
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
    w = bpy.data.worlds.new("w"); w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    sc.world = w
    return sc


ld = lambda n: np.loadtxt(os.path.join(DD, n), delimiter=",")
on, off, E = ld("attractor_on.csv"), ld("attractor_off.csv"), ld("edge_track.csv")
ax_ = open(os.path.join(DD, "map_wide_axes.txt")).read().split()
T0, T1, Sa, Sb = float(ax_[1]), float(ax_[2]), float(ax_[4]), float(ax_[5])
M = np.vstack([np.atleast_2d(np.loadtxt(f, delimiter=",")) for f in sorted(glob.glob(os.path.join(DD, "map_wide_rows*.csv")))])
tree = np.genfromtxt(os.path.join(DD, "tree.csv"), delimiter=",", names=True)
TOP, HZ = 4.0, 0.95
X = lambda T: 4.0 * (np.asarray(T) - 0.5 * (T0 + T1)) / (T1 - T0)
Y = lambda S: 4.0 * (np.asarray(S) - 0.5 * (Sa + Sb)) / (Sb - Sa)
Z = lambda t: HZ * np.asarray(t)
C_BON, C_BOFF = "#5d86c2", "#f6c9cf"                       # basins: on darker, off lighter (grey 129 against 215)


def floor():
    nS, nT = M.shape
    xs, ys = X(np.linspace(T0, T1, nT + 1)), Y(np.linspace(Sa, Sb, nS + 1))
    verts = [(x, y, 0.0) for y in ys for x in xs]
    faces, cols = [], []
    cb, cr = rgb(C_BON), rgb(C_BOFF)
    for j in range(nS):
        for i in range(nT):
            a = j * (nT + 1) + i
            faces.append((a, a + 1, a + nT + 2, a + nT + 1))
            cols.append(cb if M[j, i] == 1 else cr)
    me = bpy.data.meshes.new("floor"); me.from_pydata(verts, [], faces); me.update()
    at = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
    at.data.foreach_set("color", np.repeat(np.array(cols), 4, axis=0).ravel().tolist())
    ob = bpy.data.objects.new("floor", me); bpy.context.scene.collection.objects.link(ob)
    me.materials.append(unlit("floorm")); unlit_object(ob)      # unlit: the floor shows the same tints as the map of panel b
    fr = [(X(T0), Y(Sa), 0.003), (X(T1), Y(Sa), 0.003), (X(T1), Y(Sb), 0.003), (X(T0), Y(Sb), 0.003), (X(T0), Y(Sa), 0.003)]
    tubes("floor_frame", [fr], 0.012, material("ffm", "#9a9a9a", rough=0.6))


def trajectories():
    dark = np.array(rgb("#3a3a3a"))
    levels = np.linspace(0, 1.6, 7)                          # colour moves from dark to the destination over about one lifetime
    groups = {}
    m_on, m_off = on[:, 3:5].mean(0), off[:, 3:5].mean(0)
    keys = sorted(set(zip(tree["id"].astype(int), tree["sign"].astype(int))))
    for n_, (i, sgn) in enumerate(keys):
        m = (tree["id"] == i) & (tree["sign"] == sgn)
        lab = int(tree["label"][m][-1]); tt = tree["t"][m]
        P = np.column_stack([tree["T"][m], tree["S"][m]])
        if lab == 0:
            lab = 1 if np.linalg.norm(P[-1] - m_on) < np.linalg.norm(P[-1] - m_off) else 2
        keep = tt <= TOP
        tt, P = tt[keep][::2], P[keep][::2]
        hl = (n_ % 4 == 0)
        lev = np.clip(np.searchsorted(levels, tt, side="right") - 1, 0, len(levels) - 1)
        for L_ in np.unique(lev):
            idx = np.where(lev == L_)[0]
            idx = np.r_[idx, idx[-1] + 1] if idx[-1] + 1 < len(tt) else idx
            if len(idx) < 2:
                continue
            pts = np.column_stack([X(P[idx, 0]), Y(P[idx, 1]), Z(tt[idx])])
            groups.setdefault((lab, int(L_), hl), []).append(pts)
    for (lab, L_, hl), pls in groups.items():
        w = L_ / (len(levels) - 1)
        dest = np.array(rgb(C_ON if lab == 1 else C_OFF))
        c = tuple((1 - w) * dark[:3] + w * dest[:3]) + (1.0,)
        mat = material("tr%d_%d_%d" % (lab, L_, hl), c, rough=0.45, coat=0.2, alpha=1.0 if hl else 0.22)
        tubes("tr%d_%d_%d" % (lab, L_, hl), pls, 0.013 if hl else 0.0035, mat)


def scene_g():
    new_scene()
    floor()
    points("edge_pts", np.column_stack([X(E[::25, 3]), Y(E[::25, 4]), np.full(len(E[::25]), 0.012)]), 0.012, material("edm", "#1b1b1b", rough=0.4))
    for A, c, nm in ((on, C_ON, "on"), (off, C_OFF, "off")):
        sub = A[::12]
        points(nm + "_pts", np.column_stack([X(sub[:, 3]), Y(sub[:, 4]), np.full(len(sub), 0.012)]), 0.012, material(nm + "pm", c, rough=0.4, emit=0.2))
        mT, mS = A[:, 3].mean(), A[:, 4].mean()
        tubes(nm + "_col", [[(float(X(mT)), float(Y(mS)), 0.0), (float(X(mT)), float(Y(mS)), float(Z(TOP)))]], 0.022, material(nm + "cm", c, rough=0.3, emit=0.6))
    trajectories()
    axm = material("axm", "#5a5a5a", rough=0.6)
    x0, x1, y0, y1 = float(X(T0)), float(X(T1)), float(Y(Sa)), float(Y(Sb))
    tubes("t_axis", [[(x0, y0, 0.0), (x0, y0, float(Z(TOP)))]], 0.012, axm)
    anc = {}
    for t_ in (0, 1, 2, 3, 4):
        z = float(Z(t_)); tubes("tt%d" % t_, [[(x0, y0, z), (x0 - 0.12, y0, z)]], 0.008, axm); anc["t%d" % t_] = (x0 - 0.14, y0, z)
    for T_ in (0.55, 0.65, 0.75):
        x = float(X(T_)); tubes("tT%.2f" % T_, [[(x, y0, 0.0), (x, y0 - 0.12, 0.0)]], 0.008, axm); anc["T%.2f" % T_] = (x, y0 - 0.16, 0.0)
    for S_ in (0.4, 0.6, 0.8):
        y = float(Y(S_)); tubes("tS%.1f" % S_, [[(x1, y, 0.0), (x1 + 0.12, y, 0.0)]], 0.008, axm); anc["S%.1f" % S_] = (x1 + 0.16, y, 0.0)
    anc["T_label"] = (0.5 * (x0 + x1), y0 - 0.55, 0.0); anc["S_label"] = (x1 + 0.6, 0.5 * (y0 + y1), 0.0)
    anc["t_label"] = (x0, y0, float(Z(TOP)) + 0.25)
    for A, nm in ((on, "on"), (off, "off")):
        anc[nm + "_top"] = (float(X(A[:, 3].mean())), float(Y(A[:, 4].mean())), float(Z(TOP)) + 0.12)
    anc["edge"] = (float(X(E[:, 3].mean())), float(Y(E[:, 4].mean())), 0.0)
    lights(key=(-5.0, -6.5, 8.0), target=(0, 0, 1.2), energy=1200)
    camera((7.0, -8.4, 6.6), (0.1, 0.2, 1.05), lens=44)
    anchors("geometry_a", anc)
    bpy.context.scene.render.filepath = os.path.join(OUT, "geometry_a.png")
    bpy.ops.render.render(write_still=True)


scene_g()
print("geometry panel done")
