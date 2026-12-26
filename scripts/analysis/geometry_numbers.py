"""Numbers on the geometry of the coupled model quoted in the Results and Methods (26 Nov 2026).
Usage: python3 -I geometry_numbers.py PROJECT_ROOT
1  averaged ocean at the nominal forcing: distance of on state and saddle; shift of the coupled edge-track mean from the saddle
2  final-state maps at sigma0 = 0.9: shares of off outcomes, mixing of neighbouring grid points against independent outcomes
3  trajectories leaving the edge state (Figure 1a): outcomes, split start points, share still near the edge state
"""
import os, sys, math, glob
import numpy as np

R = sys.argv[1]
RUNS = os.path.join(R, "modern", "runs")
F = os.path.join(R, "modern", "analysis", "figure1_2026-11-26")
EPS_A, MU = 0.34, 7.5
TAGS = ["0800", "0830", "0850", "0870", "0890", "0900", "0910", "0920", "0923", "0926"]


def roots(theta, sigma):
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), theta * MU / EPS_A - sigma * MU - (1 / EPS_A + 1), theta / EPS_A - sigma * (1 / EPS_A + 1)]
    return sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-12 and v.real > 0)


def ts(q, theta, sigma):
    return (theta / EPS_A) / (1 / EPS_A + 1 + MU * q), sigma / (1 + MU * q)


print("1  AVERAGED OCEAN AND COUPLED EDGE STATE")
print("tag   d(on, saddle)  saddle (T, S)       edge-track mean (T, S)  shift (dT, dS)")
shifts = []
for tag in TAGS:
    s0 = int(tag) / 1000
    r = roots(1.0, s0)
    on, sa = ts(r[1], 1.0, s0), ts(r[0], 1.0, s0)
    E = np.fromfile(os.path.join(RUNS, "edge_s%s_n2000.f32" % tag), dtype=np.float32).reshape(-1, 5).astype(float)[30000:]
    eT, eS = E[:, 3].mean(), E[:, 4].mean()
    shifts.append((eT - sa[0], eS - sa[1]))
    print("%s  %.4f         (%.4f, %.4f)    (%.4f, %.4f)        (%+.4f, %+.4f)" % (tag, math.dist(on, sa), *sa, eT, eS, eT - sa[0], eS - sa[1]))
sh = np.array(shifts)
print("shift range: dT %.4f to %.4f, dS %.4f to %.4f" % (sh[:, 0].min(), sh[:, 0].max(), sh[:, 1].min(), sh[:, 1].max()))


def load_map(name):
    parts = sorted(glob.glob(os.path.join(F, name + "_rows*.csv")))
    M = np.vstack([np.loadtxt(p, delimiter=",", ndmin=2) for p in parts])
    a = open(os.path.join(F, name + "_axes.txt")).read().split()
    return M, [float(a[1]), float(a[2]), float(a[4]), float(a[5])], int(a[7])


def mixing(M):
    """share of neighbouring grid points (along T and along S) with different final states"""
    return 0.5 * ((M[1:, :] != M[:-1, :]).mean() + (M[:, 1:] != M[:, :-1]).mean())


print("\n2  FINAL-STATE MAPS (label 2 = off state; rows along S, columns along T)")
maps = {}
for name in ("map_wide", "map_zoom1", "map_zoom2"):
    M, ext, n = load_map(name)
    maps[name] = (M, ext, n)
    p = (M == 2).mean()
    print("%-9s %dx%d, T %.4f to %.4f, S %.4f to %.4f, spacing %.2e (T) %.2e (S); share off %.3f; mixing %.3f; independent 2p(1-p) %.3f" % (
        name, M.shape[0], M.shape[1], *ext, (ext[1] - ext[0]) / (n - 1), (ext[3] - ext[2]) / (n - 1), p, mixing(M), 2 * p * (1 - p)))
M1, e1, n1 = maps["map_zoom1"]
rows = (M1 == 2).mean(1)
print("zoom1 share off in the first and last row: %.3f, %.3f" % (rows[0], rows[-1]))
_, e2, _ = maps["map_zoom2"]
d1 = (e1[1] - e1[0]) / (n1 - 1)
j0, j1 = round((e2[0] - e1[0]) / d1), round((e2[1] - e1[0]) / d1)
i0, i1 = round((e2[2] - e1[2]) / d1), round((e2[3] - e1[2]) / d1)
sub = M1[i0:i1 + 1, j0:j1 + 1]
p = (sub == 2).mean()
print("zoom1 square under zoom2 (rows %d-%d, columns %d-%d): share off %.3f, mixing %.3f, independent %.3f" % (i0, i1, j0, j1, p, mixing(sub), 2 * p * (1 - p)))

print("\n3  TRAJECTORIES LEAVING THE EDGE STATE (sigma0 = 0.9)")
D = np.genfromtxt(os.path.join(F, "tree.csv"), delimiter=",", names=True)
on_m = np.loadtxt(os.path.join(F, "attractor_on.csv"), delimiter=",")[:, 3:5].mean(0)
off_m = np.loadtxt(os.path.join(F, "attractor_off.csv"), delimiter=",")[:, 3:5].mean(0)
edge_m = np.loadtxt(os.path.join(F, "edge_track.csv"), delimiter=",")[:, 3:5].mean(0)
traj = {}
for r in D:
    traj.setdefault((int(r["id"]), int(r["sign"])), []).append((r["t"], r["T"], r["S"], int(r["label"])))
final = {}
for k, v in traj.items():
    v.sort()
    lab = v[-1][3]
    if lab == 0:
        x = np.array(v[-1][1:3])
        lab = 1 if np.linalg.norm(x - on_m) < np.linalg.norm(x - off_m) else 2
    final[k] = lab
und = sum(1 for v in traj.values() if v[-1][3] == 0)
ids = sorted(set(k[0] for k in traj))
split = sum(1 for i in ids if final[(i, -1)] != final[(i, 1)])
print("trajectories %d; undecided at the end of the run %d (assigned to the nearer attractor mean); on %d, off %d; split start points %d of %d" % (
    len(traj), und, sum(1 for v in final.values() if v == 1), sum(1 for v in final.values() if v == 2), split, len(ids)))
share, near_set = {}, {}
for t in (1.0, 2.0, 3.0):
    near_set[t] = set()
    for k, v in traj.items():
        a = np.array(v)
        if a[-1, 0] + 1e-9 < t:
            continue  # reached an attractor before t
        row = a[np.argmin(abs(a[:, 0] - t))]
        if np.linalg.norm(row[1:3] - edge_m) < 0.05:
            near_set[t].add(k)
    share[t] = len(near_set[t]) / len(traj)
n2, n3 = len(near_set[2.0]), len(near_set[3.0]); both = len(near_set[2.0] & near_set[3.0]); q = n3 / n2
print("share within 0.05 of the edge-track mean at t = 1, 2, 3: %.3f, %.3f, %.3f; rate between t = 2 and 3: %.3f per time unit" % (
    share[1.0], share[2.0], share[3.0], -math.log(q)))
print("near at t = 3 and also at t = 2: %d of %d; binomial standard error of the rate (n = %d trials at t = 2): %.3f" % (
    both, n3, n2, math.sqrt((1 - q) / (n2 * q))))
