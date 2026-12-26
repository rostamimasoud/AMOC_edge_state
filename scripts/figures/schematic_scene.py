"""Blender scene for the schematic of the hypothesis (Figure 1): three panels rendered with Cycles, labels added later in vector.
Usage: blender -b --factory-startup -t 4 --python schematic_scene.py -- DATA_JSON OUT_DIR RES_PERCENT SAMPLES PANELS
PANELS is a string of panel letters, for example abc. Writes OUT_DIR/panel_<x>.png (transparent background) and
OUT_DIR/panel_<x>_anchors.json (positions of label anchors in the image, origin bottom left, in units of width and height).
m  the model in axisymmetric form: the high-latitude box as the core cylinder around the pole, the low-latitude box as the ring
   around it, cut open to show the overturning cell; the westerly jet with eddies above; heat and freshwater arrows (a drawing)
a  ocean with the mean atmosphere at sigma0 = 0.90: block diagram whose front face is the potential along the unstable manifold of the
   saddle, osculating circles of radius set by u at the on state and the saddle, axes of overturning and potential
b  coupled model at the same forcing on the same block: attractors, edge track, trajectories leaving the edge state
c  near the fold: floor of the local rate lambda_+ over T and Psi with axes, branches of the mean-atmosphere ocean, coupled states
"""
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:]
DATA, OUT, RES, SPP, PANELS = argv[0], argv[1], int(argv[2]), int(argv[3]), argv[4]
os.makedirs(OUT, exist_ok=True)
D = json.load(open(DATA))

C_ON, C_OFF, C_EDGE, C_GOLD = "#1b4f93", "#e5706a", "#2b2b2b", "#e8a33d"     # on and off differ by 75 grey levels
# ramp of the local rate on the floor of panel c (recovery, zero, escape); the colour bar is drawn from floor_ramp.json
RAMP_REC, RAMP_MID, RAMP_ESC, RAMP_LIM, RAMP_GAMMA = "#5fa3df", "#e6e6e6", "#333333", 1.4, 0.6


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
    sc.render.resolution_x, sc.render.resolution_y = {"c": (2000, 1500), "m": (1400, 1150)}.get(panel, (1700, 1050))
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


def ramp_lin(v):
    """linear-light colour of the local rate v (per century): mix of the centre with the recovery or escape end"""
    lo, hi, mid = np.array(rgb(RAMP_REC)), np.array(rgb(RAMP_ESC)), np.array(rgb(RAMP_MID))
    v = np.asarray(v, dtype=float); t = (np.clip(np.abs(v) / RAMP_LIM, 0, 1) ** RAMP_GAMMA)[:, None]
    return np.where((v < 0)[:, None], mid * (1 - t) + lo * t, mid * (1 - t) + hi * t)[:, :3]


def to_srgb(c):
    c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def matte(name, color):
    """opaque diffuse surface without gloss or coat: no glare bands"""
    m = material(name, color, rough=1.0, coat=0.0)
    b = m.node_tree.nodes["Principled BSDF"]
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = 0.0
    return m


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
    json.dump(out, open(os.path.join(OUT, "panel_%s_anchors.json" % name), "w"), indent=1)


def render(name):
    bpy.context.scene.render.filepath = os.path.join(OUT, "panel_%s.png" % name)
    bpy.ops.render.render(write_still=True)


# ---------- block diagram of the averaged ocean (panels a and b) ----------
P = D["profile"]
s_arr, V_arr, k_arr = np.array(P["s"]), np.array(P["V"]), np.array(P["k"])
u, s_on, s_off, lam_off = P["u"], P["s_on"], P["s_off"], P["lam_off"]
SX, SY, SZ = 10.0, 40.0, 150.0
S_LO, S_HI, N_W = s_on - 0.10, s_off + 0.055, 0.03


def V_of(s):
    s = np.asarray(s, dtype=float)
    v = np.interp(s, s_arr, V_arr)
    v = np.where(s < s_on, P["V_on"] + 0.5 * u * (s - s_on) ** 2, v)
    return np.where(s > s_off, P["V_off"] + 0.5 * lam_off * (s - s_off) ** 2, v)


def k_of(s):
    return np.interp(s, s_arr, k_arr)


def z_of(s, n):
    return SZ * (V_of(s) + 0.5 * k_of(s) * np.asarray(n) ** 2)


def xyz(s, n, dz=0.0):
    return np.column_stack([SX * np.asarray(s, dtype=float), SY * np.asarray(n, dtype=float), z_of(s, n) + dz])


Z_BASE = SZ * P["V_off"] - 0.38


def block():
    """top surface over 0 <= n <= N_W, cut face at n = 0 showing the profile, closed below"""
    nx, ny = 420, 60
    ss, nn = np.linspace(S_LO, S_HI, nx), np.linspace(0.0, N_W, ny)
    SSg, NNg = np.meshgrid(ss, nn, indexing="ij")
    top = xyz(SSg.ravel(), NNg.ravel())
    cb, cg, cr = np.array(rgb("#5d86c2")), np.array(rgb("#e4e4e4")), np.array(rgb("#f6c9cf"))
    w = SSg.ravel(); t_on = np.clip(w / s_on, 0, 1); t_off = np.clip(w / s_off, 0, 1)
    col = np.where((w < 0)[:, None], cg * (1 - t_on[:, None] ** 1.2) + cb * t_on[:, None] ** 1.2,
                   cg * (1 - t_off[:, None] ** 1.2) + cr * t_off[:, None] ** 1.2)
    mesh_object("top", top, grid_faces(nx, ny), material("topm", "#ffffff", rough=0.7, coat=0.0, vcol=True), colors=col)
    face = material("face", "#f7f6f2", rough=0.9, coat=0.0, emit=0.55)
    zf = z_of(ss, 0.0)
    fv = [(SX * s, 0.0, z) for s, z in zip(ss, zf)] + [(SX * s, 0.0, Z_BASE) for s in ss]
    ff = [(i, i + 1, nx + i + 1, nx + i) for i in range(nx - 1)]
    mesh_object("front", fv, ff, face, smooth=False)
    zb = z_of(ss, N_W)
    bv = [(SX * s, SY * N_W, z) for s, z in zip(ss, zb)] + [(SX * s, SY * N_W, Z_BASE) for s in ss]
    mesh_object("back", bv, ff, face, smooth=False)
    for nm, sv in (("left", S_LO), ("right", S_HI)):
        zz = z_of(np.full(ny, sv), nn)
        sv_ = [(SX * sv, SY * n, z) for n, z in zip(nn, zz)] + [(SX * sv, SY * n, Z_BASE) for n in nn]
        mesh_object(nm, sv_, [(i, i + 1, ny + i + 1, ny + i) for i in range(ny - 1)], face, smooth=False)
    gl = material("grid", "#7d7d7d", rough=0.6)
    lines = [xyz(ss, np.full(nx, nv), 0.006) for nv in (N_W / 3, 2 * N_W / 3)]
    lines += [xyz(np.full(ny, sv), nn, 0.006) for sv in np.arange(-0.30, 0.27, 0.05)]
    tubes("grid", lines, 0.0045, gl)
    tubes("edge_line", [np.column_stack([SX * ss, np.full(nx, -0.004), zf + 0.004])], 0.016, material("profm", "#262626", rough=0.45))
    axm = material("axism", "#4a4a4a", rough=0.6)
    ya, za = -0.35, Z_BASE + 0.03
    tubes("xaxis", [[(SX * S_LO, ya, za), (SX * S_HI, ya, za)]], 0.012, axm)
    for nm, sv in (("on", s_on), ("sa", 0.0), ("off", s_off)):
        tubes("xt_" + nm, [[(SX * sv, ya, za), (SX * sv, ya - 0.2, za)]], 0.011, axm)
    xv = SX * S_LO - 0.3
    arrow("vaxis", [(xv, ya, za), (xv, ya, 1.05)], 0.013, axm, head=0.2)
    return ss


def axis_anchors():
    ya, za = -0.35, Z_BASE + 0.03
    return {"xt_on": (SX * s_on, ya - 0.3, za), "xt_sa": (0.0, ya - 0.3, za), "xt_off": (SX * s_off, ya - 0.3, za),
            "x_title": (0.5 * SX * (S_LO + S_HI), ya - 0.3, za), "v_top": (SX * S_LO - 0.3, ya, 1.1),
            "v_mid": (SX * S_LO - 0.3, ya, 0.5 * (za + 1.05))}


def place_on_top(s, n_vis, dz):
    return xyz(s, n_vis, dz)


R_BALL = 0.12
YB = 0.16                                          # balls sit just behind the cut edge


def panel_a():
    new_scene("a")
    block()
    rho = SX ** 2 / (u * SZ)                       # osculating radius of z = SZ V(x / SX) where |V''| = u (identity)
    th = np.linspace(0, 2 * np.pi, 241)
    gm_on = material("c_on", C_ON, rough=0.35, coat=0.3); gm_sa = material("c_sa", C_EDGE, rough=0.35, coat=0.3)
    c_on = (SX * s_on, SZ * P["V_on"] + rho); c_sa = (0.0, -rho)
    for nm, (xc, zc), gm in (("on", c_on, gm_on), ("sa", c_sa, gm_sa)):
        tubes("circ_" + nm, [np.column_stack([xc + rho * np.cos(th), np.full(241, -0.03), zc + rho * np.sin(th)])], 0.014, gm)
        tubes("rad_" + nm, [[(xc, -0.03, zc), (xc, -0.03, zc + (-rho if nm == "on" else rho) * 0.999)]], 0.007, gm)
    sphere("on", tuple(place_on_top([s_on], [YB / SY], R_BALL)[0]), R_BALL, material("onm", C_ON, rough=0.25, coat=0.6))
    sphere("sa", tuple(place_on_top([0.0], [YB / SY], R_BALL)[0]), R_BALL, material("sam", C_EDGE, rough=0.25, coat=0.6))
    sphere("off", tuple(place_on_top([s_off], [YB / SY], R_BALL)[0]), R_BALL, material("offm", C_OFF, rough=0.25, coat=0.6))
    am = material("arrow_esc", C_EDGE, rough=0.4); ab = material("arrow_rec", C_ON, rough=0.4)
    for sg in (1, -1):
        sv = np.linspace(sg * 0.024, sg * 0.09, 40); arrow("esc%d" % sg, place_on_top(sv, np.full(40, YB / SY), 0.06), 0.024, am)
        sv = np.linspace(s_on + sg * 0.095, s_on + sg * 0.026, 40); arrow("rec%d" % sg, place_on_top(sv, np.full(40, YB / SY), 0.06), 0.024, ab)
    lights(key=(-5.0, -7.0, 6.0), target=(0, 0, -1.2), energy=1500)
    camera(CAM_AB[0], CAM_AB[1], lens=CAM_AB[2])
    anchors("a", {"on": tuple(place_on_top([s_on], [YB / SY], 2.4 * R_BALL)[0]), "saddle": tuple(place_on_top([0.0], [YB / SY], 2.4 * R_BALL)[0]),
                  "off": tuple(place_on_top([s_off], [YB / SY], 2.4 * R_BALL)[0]),
                  "circ_on_c": (c_on[0], -0.03, c_on[1]), "circ_sa_c": (c_sa[0], -0.03, c_sa[1]),
                  "circ_on_top": (c_on[0], -0.03, c_on[1] + rho), "circ_sa_bot": (c_sa[0], -0.03, c_sa[1] - rho),
                  "esc_r": tuple(place_on_top([0.09], [YB / SY], 0.06)[0]), "esc_l": tuple(place_on_top([-0.09], [YB / SY], 0.06)[0]),
                  "rec": tuple(place_on_top([s_on + 0.095], [YB / SY], 0.06)[0]),
                  "face_bl": (SX * S_LO, 0.0, Z_BASE), "face_br": (SX * S_HI, 0.0, Z_BASE), "face_mid": (0.0, 0.0, Z_BASE), **axis_anchors()})
    render("a")


def panel_b():
    new_scene("b")
    block()
    Cp = D["coupled"]
    def lift(sn, dz, n0):
        a = np.array(sn); nv = np.clip(n0 + (a[:, 1] - np.median(a[:, 1])) * 0.8, 0.002, N_W - 0.002)
        return place_on_top(a[:, 0], nv, dz)
    points("on_cloud", lift(Cp["on"], 0.03, YB / SY), 0.02, material("onc", C_ON, rough=0.35, emit=0.3))
    points("off_cloud", lift(Cp["off"], 0.03, YB / SY), 0.02, material("offc", C_OFF, rough=0.35, emit=0.3))
    points("edge_cloud", lift(Cp["edge"], 0.035, YB / SY), 0.022, material("edc", "#1b1b1b", rough=0.4))
    sphere("edge_mean", tuple(place_on_top([Cp["edge_mean_sn"][0]], [YB / SY], 0.09)[0]), 0.075, material("edmean", "#1b1b1b", rough=0.35, coat=0.3))
    thr = {1: [], 2: []}
    def smooth(x, w=10):
        if len(x) <= w:
            return x
        k = np.ones(w) / w; xp = np.r_[np.full(w // 2, x[0]), x, np.full(w - w // 2 - 1, x[-1])]
        return np.convolve(xp, k, mode="valid")
    for i, tr in enumerate(Cp["threads"][::3]):
        a = np.array(tr["sn"]); n0 = 0.25 * N_W + 0.5 * N_W * ((i * 0.618) % 1.0)
        sm, nm_ = smooth(a[:, 0]), smooth(a[:, 1] - a[0, 1])
        thr[tr["label"]].append(place_on_top(sm, np.clip(n0 + 0.6 * nm_, 0.002, N_W - 0.002), 0.06))
    tubes("thr_on", thr[1], 0.0095, material("thb", C_ON, rough=0.4, emit=0.4))
    tubes("thr_off", thr[2], 0.0095, material("thr", C_OFF, rough=0.4, emit=0.4))
    lights(key=(-5.0, -7.0, 6.0), target=(0, 0, -1.2), energy=1500)
    camera(CAM_AB[0], CAM_AB[1], lens=CAM_AB[2])
    om, em = Cp["on_mean_sn"], Cp["edge_mean_sn"]
    anchors("b", {"on": tuple(place_on_top([om[0]], [YB / SY], 0.3)[0]), "edge": tuple(place_on_top([em[0]], [YB / SY], 0.3)[0]),
                  "off": tuple(place_on_top([s_off], [YB / SY], 0.3)[0]), "thr_on": tuple(place_on_top([-0.10], [YB / SY], 0.05)[0]),
                  "thr_off": tuple(place_on_top([0.12], [YB / SY], 0.05)[0]), "saddle_edge": (0.0, -0.004, 0.0), **axis_anchors()})
    render("b")


CAM_AB = ((0.9, -10.6, 2.4), (-0.1, 0.5, -1.45), 48.0)


def panel_m():
    """the model in axisymmetric form: the high-latitude box as the inner core cylinder around the pole, the low-latitude box as
    the surrounding ring, cut open to show the overturning cell; above them the westerly jet of Lorenz-84 (x) with its eddies (y, z)"""
    new_scene("m")
    H, RI, RO = 0.9, 0.62, 1.45
    TA, TB = math.radians(-45.0), math.radians(225.0)          # the wedge between -135 and -45 degrees is cut away
    def sector(name, r0, r1, z0, z1, ta, tb, col, alpha, n=120):
        th = np.linspace(ta, tb, n)
        V = []; F = []
        for a in th:
            c, s = math.cos(a), math.sin(a)
            V += [(r0 * c, r0 * s, z0), (r1 * c, r1 * s, z0), (r1 * c, r1 * s, z1), (r0 * c, r0 * s, z1)]
        for i in range(n - 1):
            a, b = 4 * i, 4 * (i + 1)
            F += [(a + 1, b + 1, b + 2, a + 2), (a + 2, b + 2, b + 3, a + 3), (a + 0, a + 1, b + 1, b + 0)]
            if r0 > 0:
                F.append((a + 3, b + 3, b + 0, a + 0))
        ob = mesh_object(name, V, F, matte(name + "m", col), smooth=True)
        return ob
    def cap(name, r0, r1, z0, z1, a, col, alpha):
        c, s = math.cos(a), math.sin(a)
        mesh_object(name, [(r0 * c, r0 * s, z0), (r1 * c, r1 * s, z0), (r1 * c, r1 * s, z1), (r0 * c, r0 * s, z1)], [(0, 1, 2, 3)],
                    matte(name + "m", col), smooth=False)
    # opaque matte mid tones (ring and core about 60 grey levels apart, both well below the page) with a thin dark outline
    C_RING, C_CORE = "#c28f3c", "#4f879b"
    sector("ring", RI, RO, 0.0, H, TA, TB, C_RING, 1.0)
    sector("core", 0.0, RI, 0.0, H, TA, TB, C_CORE, 1.0)
    for a in (TA, TB):
        cap("cap_ring%.0f" % a, RI, RO, 0.0, H, a, C_RING, 1.0)
        cap("cap_core%.0f" % a, 0.0, RI, 0.0, H, a, C_CORE, 1.0)
    om = material("outline", "#262626", rough=0.6)
    arc = lambda r, z: [(r * math.cos(t), r * math.sin(t), z) for t in np.linspace(TA, TB, 160)]
    edges = [arc(RO, 0.0), arc(RO, H), arc(RI, H)]
    for a in (TA, TB):
        c, s_ = math.cos(a), math.sin(a)
        edges += [[(0, 0, H), (RO * c, RO * s_, H)], [(0, 0, 0), (RO * c, RO * s_, 0)], [(RO * c, RO * s_, 0), (RO * c, RO * s_, H)],
                  [(RI * c, RI * s_, 0), (RI * c, RI * s_, H)]]
    edges.append([(0, 0, 0), (0, 0, H)])
    tubes("outline", edges, 0.007, om)
    # overturning cell drawn on the cut face at -135 degrees (facing the camera), slightly in front of it
    a = TB - 2 * math.pi + 0.0 if False else math.radians(-135.0)
    u = np.array([math.cos(a), math.sin(a), 0.0]); nrm = np.array([math.sin(-a), math.cos(a), 0.0]) * 0.0 + np.array([math.cos(a + math.pi / 2), math.sin(a + math.pi / 2), 0.0]) * 0.02
    P = lambda r, z: tuple(r * u + np.array([0.0, 0.0, z]) + nrm)
    fm = material("flow", "#1b1b1b", rough=0.4)
    arrow("ov_top", [P(1.22, 0.76), P(0.30, 0.76)], 0.026, fm, head=0.15)
    arrow("ov_down", [P(0.22, 0.72), P(0.22, 0.17)], 0.026, fm, head=0.15)
    arrow("ov_deep", [P(0.30, 0.12), P(1.22, 0.12)], 0.026, fm, head=0.15)
    arrow("ov_up", [P(1.32, 0.17), P(1.32, 0.72)], 0.026, fm, head=0.15)
    # (no surface arrows on the top: the cell on the cut face shows the overturning)
    # westerly jet of the atmosphere (x) with eddies (y, z): a wavy ring above the boundary of the boxes, eastward arrows
    ZJ = 1.85; phi = np.linspace(0, 2 * np.pi, 400)
    jet = lambda amp, ph: np.column_stack([(0.98 + amp * np.cos(5 * phi + ph)) * np.cos(phi), (0.98 + amp * np.cos(5 * phi + ph)) * np.sin(phi), np.full(len(phi), ZJ)])
    tubes("jet", [jet(0.16, 0.4)], 0.045, material("jetm", "#5d6b7b", rough=0.35, coat=0.4))
    J = jet(0.16, 0.4)
    # (no arrowheads on the jet: at the radius of the tube they read as knots; the legend names the westerly jet)
    # heat: into the low-latitude ring, out of the high-latitude core; freshwater: from the ring to the core through the atmosphere
    def curve(p0, p1, bend):
        p0, p1 = np.array(p0), np.array(p1); mid = 0.5 * (p0 + p1) + np.array(bend)
        s = np.linspace(0, 1, 40)[:, None]
        return (1 - s) ** 2 * p0 + 2 * (1 - s) * s * mid + s ** 2 * p1
    hm = material("heatm", "#c9812a", rough=0.4); wm = material("freshm", "#2a8c82", rough=0.4)
    d1 = np.array([math.cos(math.radians(160)), math.sin(math.radians(160)), 0.0])
    d3 = np.array([math.cos(math.radians(95)), math.sin(math.radians(95)), 0.0])
    heat_in = curve(1.05 * d1 + [0, 0, ZJ - 0.12], 1.2 * d1 + [0, 0, H + 0.06], [0.0, 0.0, 0.0])
    heat_out = curve(0.32 * d3 + [0, 0, H + 0.06], 0.72 * d3 + [0, 0, ZJ - 0.12], [0.0, 0.0, 0.0])
    arrow("heat_in", heat_in, 0.028, hm, head=0.14); arrow("heat_out", heat_out, 0.028, hm, head=0.14)
    d2 = np.array([math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0])
    fresh = curve(1.3 * d2 + [0, 0, H + 0.06], 0.32 * d2 + [0, 0, H + 0.06], [0.0, 0.0, 1.35])
    arrow("fresh", fresh, 0.028, wm, head=0.14)
    lights(key=(-4.0, -6.0, 7.0), target=(0, 0, 0.8), energy=1300)
    camera((2.2, -6.4, 4.3), (0.0, 0.25, 0.85), lens=44)
    anchors("m", {"low": P(1.4, -0.1), "high": P(0.28, -0.1), "flow": P(0.75, 0.82), "atm": tuple(J[110] + np.array([0, 0, 0.22])),
                  "heat": tuple(heat_in[20]), "heat2": tuple(heat_out[20]), "fresh": tuple(fresh[20]),
                  "ring_side": tuple(RO * np.array([math.cos(math.radians(-20)), math.sin(math.radians(-20)), 0.0]) + [0, 0, 0.45]),
                  "core_top": (0.0, 0.0, H + 0.05)})
    render("m")


# ---------- local rate field (panel c) ----------
def lam_plus(T, S):
    a = -1 / 0.34 - 1 - 7.5 * (2 * T - S); b = 7.5 * T; c = -7.5 * S; d = -1 - 7.5 * (T - 2 * S)
    tr, det = a + d, a * d - b * c
    return tr / 2 + np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))


def panel_c():
    """floor: local rate lambda_+ over the plane of T and Psi = T - S; height: forcing sigma0; branches and coupled states"""
    new_scene("c")
    Tr = D["tracks"]
    ao, asd = np.array(Tr["avg_on"]), np.array(Tr["avg_saddle"])
    co, ce = np.array(Tr["coupled_on"]), np.array(Tr["coupled_edge"])
    ao = ao[ao[:, 0] >= 0.878]; asd = asd[asd[:, 0] >= 0.878]; ksel = co[:, 0] >= 0.885; co = co[ksel]; ce = ce[ksel]
    TL, TH, PL, PH = 0.545, 0.700, 0.030, 0.200
    SC, SCP, SIG0, H = 16.0, 14.0, 0.875, 40.0
    X = lambda T: SC * (np.asarray(T) - 0.5 * (TL + TH)); Y = lambda Ps: SCP * (np.asarray(Ps) - 0.5 * (PL + PH))
    Z = lambda s: H * (np.asarray(s) - SIG0)
    psi = lambda arr: arr[:, 1] - arr[:, 2]
    nT, nP = 240, 240
    TT, PP = np.meshgrid(np.linspace(TL, TH, nT), np.linspace(PL, PH, nP), indexing="ij")
    L = lam_plus(TT, TT - PP)
    verts = np.column_stack([X(TT.ravel()), Y(PP.ravel()), np.zeros(TT.size)])
    col = np.column_stack([ramp_lin(L.ravel()), np.ones(L.size)])
    unlit_object(mesh_object("floor", verts, grid_faces(nT, nP), unlit("floorm"), colors=col))
    vb = np.linspace(-RAMP_LIM, RAMP_LIM, 257)
    json.dump({"lim": RAMP_LIM, "values": vb.tolist(), "srgb": to_srgb(ramp_lin(vb)).tolist()}, open(os.path.join(OUT, "floor_ramp.json"), "w"))
    probes = {}
    for k, (fi, fj) in enumerate(((0.2, 0.8), (0.5, 0.15), (0.85, 0.3), (0.3, 0.45), (0.7, 0.7), (0.1, 0.2))):
        i, j = int(fi * (nT - 1)), int(fj * (nP - 1))
        probes["probe%d" % k] = ((float(X(TT[i, j])), float(Y(PP[i, j])), 0.0), float(L[i, j]))
    fr = [(X(TL), Y(PL)), (X(TH), Y(PL)), (X(TH), Y(PH)), (X(TL), Y(PH)), (X(TL), Y(PL))]
    tubes("floor_frame", [[(float(a), float(b), 0.004) for a, b in fr]], 0.012, material("ff", "#8f8f8f", rough=0.6))
    # zero line and contours of the local rate
    def contour(level):
        pts = []
        for i in range(nT):
            row = L[i] - level
            j = np.where(np.sign(row[:-1]) != np.sign(row[1:]))[0]
            if len(j):
                j = j[0]; f_ = (-row[j]) / (row[j + 1] - row[j])
                pts.append((float(X(TT[i, 0])), float(Y(PP[i, j] + f_ * (PP[i, j + 1] - PP[i, j]))), 0.01))
        return pts
    zl = contour(0.0)
    tubes("zero", [zl], 0.02, material("zerom", "#2b2b2b", rough=0.4))
    # axes: T along the front edge (Psi = PL), Psi along the left edge (T = TL), forcing upward at the corner
    axm = material("axis", "#5a5a5a", rough=0.6)
    x0, y0 = float(X(TL)), float(Y(PL))
    anc = {}
    for T_ in (0.56, 0.60, 0.64, 0.68):
        x = float(X(T_)); tubes("tT%.2f" % T_, [[(x, y0, 0.0), (x, y0 - 0.14, 0.0)]], 0.009, axm); anc["T%.2f" % T_] = (x, y0 - 0.2, 0.0)
    for P_ in (0.05, 0.10, 0.15, 0.20):
        y = float(Y(P_)); tubes("tP%.2f" % P_, [[(x0, y, 0.0), (x0 - 0.14, y, 0.0)]], 0.009, axm); anc["P%.2f" % P_] = (x0 - 0.2, y, 0.0)
    anc["T_title"] = (float(X(0.5 * (TL + TH))), y0 - 0.55, 0.0); anc["P_title"] = (x0 - 0.6, float(Y(0.5 * (PL + PH))), 0.0)
    xs_, ys_ = x0, float(Y(PH))
    tubes("saxis", [[(xs_, ys_, 0.0), (xs_, ys_, float(Z(0.93)))]], 0.012, axm)
    for s_t in (0.88, 0.90, 0.92):
        tubes("ts%.2f" % s_t, [[(xs_, ys_, float(Z(s_t))), (xs_ - 0.1, ys_ + 0.1, float(Z(s_t)))]], 0.009, axm)
        anc["s%.2f" % s_t] = (xs_ - 0.16, ys_ + 0.16, float(Z(s_t)))
    anc["s_title"] = (xs_, ys_, float(Z(0.93)) + 0.15)
    # branches of the ocean with the mean atmosphere, joined at the fold
    br = np.vstack([ao, asd[::-1]])
    tubes("avg_branch", [np.column_stack([X(br[:, 1]), Y(psi(br)), Z(br[:, 0])])], 0.048, material("avgm", "#6f6f6f", rough=0.3, coat=0.5))
    tubes("avg_on", [np.column_stack([X(ao[:, 1]), Y(psi(ao)), Z(ao[:, 0])])], 0.05, material("aon", C_ON, rough=0.3, coat=0.5))
    tubes("avg_sa", [np.column_stack([X(asd[:, 1]), Y(psi(asd)), Z(asd[:, 0])])], 0.05, material("asa", C_EDGE, rough=0.3, coat=0.5))
    tubes("avg_shadow", [np.column_stack([X(br[:, 1]), Y(psi(br)), np.full(len(br), 0.015)])], 0.012, material("shad", "#5c5c5c", rough=0.6))
    for arr, colr, nm in ((co, C_ON, "con"), (ce, C_EDGE, "ced")):
        P3 = np.column_stack([X(arr[:, 1]), Y(psi(arr)), Z(arr[:, 0])])
        m = material(nm + "m", colr, rough=0.25, coat=0.6)
        for k, p_ in enumerate(P3):
            sphere("%s%d" % (nm, k), tuple(p_), 0.11, m)
        tubes(nm + "_link", [P3], 0.014, material(nm + "l", colr, rough=0.4))
        tubes(nm + "_shadow", [np.column_stack([P3[:, 0], P3[:, 1], np.full(len(P3), 0.016)])], 0.012, material(nm + "s", colr, rough=0.5))
        for k in (1, len(P3) - 1):
            tubes("%s_drop%d" % (nm, k), [[(P3[k, 0], P3[k, 1], 0.0), tuple(P3[k])]], 0.008, material(nm + "d%d" % k, "#8a8a8a", rough=0.6))
            sphere("%s_foot%d" % (nm, k), (P3[k, 0], P3[k, 1], 0.02), 0.045, m)
    fold = ao[-1]
    lights(key=(-6.0, -8.0, 9.0), target=(0, 0, 1.0), energy=1800)
    a0 = np.array([float(X(ao[0, 1])), float(Y(ao[0, 1] - ao[0, 2]))]); b0 = np.array([float(X(asd[0, 1])), float(Y(asd[0, 1] - asd[0, 2]))])
    d = (b0 - a0) / np.linalg.norm(b0 - a0); nv = np.array([-d[1], d[0]])
    ctr = 0.5 * (a0 + b0); zc = float(Z(0.905))
    cam_loc = (ctr[0] - 11.5 * nv[0], ctr[1] - 11.5 * nv[1], zc + 7.4)
    camera(cam_loc, (ctr[0] + 0.9 * nv[0], ctr[1] + 0.9 * nv[1], zc - 1.1), lens=50)
    pp = lambda arr, k: (float(X(arr[k, 1])), float(Y(arr[k, 1] - arr[k, 2])), float(Z(arr[k, 0])))
    anc.update({"fold": (float(X(fold[1])), float(Y(fold[1] - fold[2])), float(Z(fold[0]))),
                "avg_on0": pp(ao, 0), "avg_sa0": pp(asd, 0), "c_on926": pp(co, len(co) - 1), "c_e926": pp(ce, len(ce) - 1),
                "zero_a": zl[0], "zero_b": zl[-1]})
    anc.update({k: p for k, (p, _) in probes.items()})
    json.dump({k: lam for k, (_, lam) in probes.items()}, open(os.path.join(OUT, "floor_probes.json"), "w"))
    anchors("c", anc)
    render("c")


for p in PANELS:
    {"a": panel_a, "b": panel_b, "c": panel_c, "m": panel_m}[p]()
print("schematic panels done:", PANELS)
