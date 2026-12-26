"""Data for the schematic of the hypothesis (Figure 1), from the averaged ocean and stored runs of the coupled model.
Usage: python3 -I schematic_data.py PROJECT_ROOT OUT_JSON [TREE_CSV]
(TREE_CSV: trajectories leaving the edge state; default the tree of figure1_2026-11-26, which stops 0.05 from the attractors)
1  profile of the averaged ocean at sigma0 = 0.90 along the unstable manifold of the saddle: arc length s (s = 0 at the saddle,
   s < 0 toward the on state), flow speed g(s) along the path, potential V(s) = -int g ds, fast eigenvalue k(s) across the path;
   beyond the two attractors the profile continues as the quadratic of the linearisation
2  coupled model at sigma0 = 0.90: on and off attractors, edge track and the trajectories leaving the edge state, projected to (s, n)
3  local rate field: larger eigenvalue lambda_+(T, S) of the oceanic Jacobian (independent of the forcing) on the branch T > S,
   tracks of the averaged on state and saddle over the forcing, coupled on state and edge state at the ten forcing values
"""
import os, sys, json, math
import numpy as np
from scipy.integrate import solve_ivp

R, OUT = sys.argv[1], sys.argv[2]
TREE = sys.argv[3] if len(sys.argv) > 3 else None
EPS_A, MU, THETA0 = 0.34, 7.5, 1.0
TAGS = ["0800", "0830", "0850", "0870", "0890", "0900", "0910", "0920", "0923", "0926"]


def f(t, v, s0):
    T, S = v
    a = abs(T - S)
    return [THETA0 / EPS_A - T * (1 / EPS_A + 1 + MU * a), s0 - S * (1 + MU * a)]


def jac(T, S):
    s = np.sign(T - S)
    return np.array([[-1 / EPS_A - 1 - MU * s * (2 * T - S), MU * s * T], [-MU * s * S, -1 - MU * s * (T - 2 * S)]])


def lam_plus(T, S):
    """larger eigenvalue of the oceanic Jacobian, vectorised, branch T > S; returns value and discriminant"""
    Psi = T - S
    a = -1 / EPS_A - 1 - MU * (2 * T - S); b = MU * T; c = -MU * S; d = -1 - MU * (T - 2 * S)
    tr, det = a + d, a * d - b * c
    disc = tr ** 2 / 4 - det
    return tr / 2 + np.sqrt(np.maximum(disc, 0)), disc


def roots(s0):
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), THETA0 * MU / EPS_A - s0 * MU - (1 / EPS_A + 1), THETA0 / EPS_A - s0 * (1 / EPS_A + 1)]
    return sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-12 and v.real > 0)


def ts(q, s0):
    return np.array([(THETA0 / EPS_A) / (1 / EPS_A + 1 + MU * q), s0 / (1 + MU * q)])


out = {}
# 1 profile at sigma0 = 0.90
S0 = 0.90
r = roots(S0); q_sa, q_on = r[0], r[1]; u = MU * (q_on - q_sa)
sa, on = ts(q_sa, S0), ts(q_on, S0)
w, V = np.linalg.eig(jac(*sa)); vu = V[:, np.argmax(w.real)].real; vu /= np.linalg.norm(vu)
stop = lambda t, v, s0: np.hypot(*f(t, v, s0)) - 1e-7
stop.terminal = True
br = []
for sg in (1, -1):
    sol = solve_ivp(f, (0, 200), sa + sg * 1e-6 * vu, args=(S0,), rtol=1e-10, atol=1e-12, max_step=0.002, events=stop)
    br.append(sol.y.T)
b_on, b_off = (br[0], br[1]) if np.linalg.norm(br[0][-1] - on) < np.linalg.norm(br[1][-1] - on) else (br[1], br[0])
off = b_off[-1]
C = np.vstack([b_on[::-1], sa[None, :], b_off])
d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
keep = np.r_[True, np.diff(d) > 1e-12]; C, d = C[keep], d[keep]
i_sa = np.argmin(np.linalg.norm(C - sa, axis=1)); s = d - d[i_sa]
vel = np.array([f(0, c, S0) for c in C]); tang = np.gradient(C, s, axis=0); tang /= np.linalg.norm(tang, axis=1)[:, None]
g = np.sum(vel * tang, axis=1)
s_on, s_off = s[0], s[-1]
su = np.linspace(s_on, s_off, 1201)
gu = np.interp(su, s, g)
Vu = -np.concatenate([[0], np.cumsum(0.5 * (gu[1:] + gu[:-1]) * np.diff(su))]); Vu -= np.interp(0.0, su, Vu)
Cu = np.column_stack([np.interp(su, s, C[:, 0]), np.interp(su, s, C[:, 1])])
Tu = np.column_stack([np.interp(su, s, tang[:, 0]), np.interp(su, s, tang[:, 1])]); Tu /= np.linalg.norm(Tu, axis=1)[:, None]
Nu = np.column_stack([-Tu[:, 1], Tu[:, 0]])
ku = np.array([-np.min(np.linalg.eigvals(jac(*c)).real) for c in Cu])
wo, _ = np.linalg.eig(jac(*off)); lam_off = float(np.max(wo.real))
print("profile sigma0 = 0.90: u = %.4f, s_on %.4f, s_off %.4f, V(on) %.5f, V(off) %.5f, fast eigenvalue %.2f to %.2f, off slow eigenvalue %.3f" % (
    u, s_on, s_off, Vu[0], Vu[-1], ku.min(), ku.max(), lam_off))
out["profile"] = dict(sigma0=S0, u=u, s=su.tolist(), V=Vu.tolist(), k=ku.tolist(), T=Cu[:, 0].tolist(), S=Cu[:, 1].tolist(),
                      s_on=float(s_on), s_off=float(s_off), V_on=float(Vu[0]), V_off=float(Vu[-1]), lam_off=abs(lam_off),
                      on=on.tolist(), saddle=sa.tolist(), off=off.tolist())


def project(P):
    """(T, S) points to (s, n) along the profile path"""
    P = np.atleast_2d(P)
    k = np.argmin(((P[:, None, :] - Cu[None, :, :]) ** 2).sum(-1), axis=1)
    n = np.sum((P - Cu[k]) * Nu[k], axis=1)
    return np.column_stack([su[k], n])


# 2 coupled model at sigma0 = 0.90
F = os.path.join(R, "modern", "analysis", "figure1_2026-11-26")
rng = np.random.default_rng(20261127)
A_on = np.loadtxt(os.path.join(F, "attractor_on.csv"), delimiter=",")[:, 3:5]
A_off = np.loadtxt(os.path.join(F, "attractor_off.csv"), delimiter=",")[:, 3:5]
E_tr = np.loadtxt(os.path.join(F, "edge_track.csv"), delimiter=",")[:, 3:5]
sub = lambda A, n: A[np.sort(rng.choice(len(A), size=min(n, len(A)), replace=False))]
out["coupled"] = dict(on=project(sub(A_on, 5000)).tolist(), off=project(sub(A_off, 3000)).tolist(), edge=project(sub(E_tr, 5000)).tolist())
D = np.genfromtxt(TREE or os.path.join(F, "tree.csv"), delimiter=",", names=True)
on_m, off_m = A_on.mean(0), A_off.mean(0)
traj = {}
for row in D:
    traj.setdefault((int(row["id"]), int(row["sign"])), []).append((row["t"], row["T"], row["S"], int(row["label"])))
threads = []
for k in sorted(traj)[::2]:                                         # every other trajectory (100 of 200)
    a = np.array(sorted(traj[k]))
    lab = int(a[-1, 3])
    if lab == 0:
        lab = 1 if np.linalg.norm(a[-1, 1:3] - on_m) < np.linalg.norm(a[-1, 1:3] - off_m) else 2
    pts = a[::4, 1:3]
    threads.append(dict(label=lab, sn=project(pts).tolist(), t=a[::4, 0].tolist()))
out["coupled"]["threads"] = threads
pc_on, pc_e = project(A_on.mean(0))[0], project(E_tr.mean(0))[0]
print("coupled at 0.90: on mean at s = %+.4f n = %+.4f; edge mean at s = %+.4f n = %+.4f; %d threads" % (*pc_on, *pc_e, len(threads)))
out["coupled"]["on_mean_sn"] = pc_on.tolist(); out["coupled"]["edge_mean_sn"] = pc_e.tolist()

# 3 local rate field and tracks
Tg = np.linspace(0.50, 0.77, 221); Sg = np.linspace(0.27, 0.75, 241)
TT, SS = np.meshgrid(Tg, Sg)
L, disc = lam_plus(TT, SS)
mask = (TT - SS) > 0.004
print("rate field: discriminant min %.3f over the branch T > S (complex eigenvalues where negative: %d points); lambda_+ %.2f to %.2f" % (
    disc[mask].min(), int((disc[mask] < 0).sum()), L[mask].min(), L[mask].max()))
out["field"] = dict(T=Tg.tolist(), S=Sg.tolist(), lam=np.where(mask, L, np.nan).tolist())
sig = np.linspace(0.80, 0.92633, 160)
tr_on, tr_sa = [], []
for s0 in sig:
    rr = roots(s0)
    if len(rr) < 2:
        continue
    for q, lst in ((rr[1], tr_on), (rr[0], tr_sa)):
        P = ts(q, s0); lst.append([float(s0), *P.tolist(), float(lam_plus(*P)[0])])
out["tracks"] = dict(avg_on=tr_on, avg_saddle=tr_sa)
ONM = {l.split(",")[0]: [float(x) for x in l.split(",")[3:5]] for l in open(os.path.join(R, "modern", "analysis", "on_attractor_means_2026-11-26.csv")) if not l.startswith("sigma")}
c_on, c_e = [], []
for tag in TAGS:
    s0 = int(tag) / 1000
    Pon = np.array(ONM["%.3f" % s0])
    E = np.fromfile(os.path.join(R, "modern", "runs", "edge_s%s_n2000.f32" % tag), dtype=np.float32).reshape(-1, 5).astype(float)[30000:]
    Pe = E[:, 3:5].mean(0)
    lt = float(lam_plus(E[:, 3], E[:, 4])[0].mean())
    c_on.append([s0, *Pon.tolist(), float(lam_plus(*Pon)[0])]); c_e.append([s0, *Pe.tolist(), float(lam_plus(*Pe)[0]), lt])
    print("%s  on (%.4f, %.4f) lambda %+.3f | edge (%.4f, %.4f) lambda at mean %+.3f, mean along track %+.3f | averaged u %.3f" % (
        tag, *Pon, c_on[-1][3], *Pe, c_e[-1][3], lt, MU * (roots(s0)[1] - roots(s0)[0]) if len(roots(s0)) > 1 else float("nan")))
out["tracks"]["coupled_on"] = c_on; out["tracks"]["coupled_edge"] = c_e
fold = tr_on[-1]
print("last averaged forcing %.5f: on (%.4f, %.4f) lambda %+.4f; saddle (%.4f, %.4f) lambda %+.4f" % (fold[0], *fold[1:], *tr_sa[-1][1:]))
# 5 atmospheric states of the coupled model on the on attractor (x, y, z of Lorenz-84; stored scaled by 1/5000) for panel a
atm = A_on_full = np.loadtxt(os.path.join(F, "attractor_on.csv"), delimiter=",")[:, 0:3] * 5000.0
atm = atm[np.sort(rng.choice(len(atm), size=2500, replace=False))]
out["atmosphere"] = atm.tolist()
print("atmosphere: x %.2f to %.2f, y %.2f to %.2f, z %.2f to %.2f" % (atm[:, 0].min(), atm[:, 0].max(), atm[:, 1].min(), atm[:, 1].max(), atm[:, 2].min(), atm[:, 2].max()))
# 4 e-folding times of the two coupled rates (years; one time unit is about a century) and record lengths
import re
esc, rec = [], []
for tag in TAGS:
    k = float(re.search(r"RESULT box=full1 kappa=([\d.]+)", open(os.path.join(R, "modern", "runs", "kappa_s%s_n2000" % tag, "kappa2.log")).read()).group(1))
    Ly = np.array([[float(v) for v in l.split()] for l in open(os.path.join(R, "modern", "runs", "lyapunov_on_s%s.txt" % tag)) if not l.startswith("#")])
    r3, r23 = abs(Ly[:, 2].mean()), abs((Ly[:, 1] + Ly[:, 2]).mean())
    esc.append(100 / k); rec += [100 / r3, 100 / r23]
out["timescales"] = dict(escape_years=[min(esc), max(esc)], recovery_years=[min(rec), max(rec)],
                         records={"RAPID": 19, "GLORYS12": 33, "ORAS5": 68, "SST": 150})
print("e-folding times: escape %.0f to %.0f years, recovery %.0f to %.0f years" % (min(esc), max(esc), min(rec), max(rec)))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"))
print("wrote", OUT)
