"""Check of the saddle Lyapunov spectrum against the ocean Jacobian along the edge track (26 Nov 2026).
Usage: python3 -I saddle_spectrum_check.py RUNS_DIR TAG       (TAG 0900 for sigma0 = 0.9)
Reads lyapunov_saddle_s<TAG>_n2000.h5 (per-member spectra and lifetimes) and edge_s<TAG>_n2000.f32 (edge track, five float32 per row, rows
every 7.5e-5 time units; atmosphere scaled by 1/5000). Prints: the middle three exponents per lifetime tercile; their sum against the ocean
trace; the largest eigenvalue of the ocean Jacobian along the track (mean and quantiles) and the eigenvalues of the mean Jacobian.
"""
import sys, os, numpy as np, h5py

EPS_A, MU = 0.34, 7.5
runs, tag = sys.argv[1], sys.argv[2]
hf = os.path.join(runs, "lyapunov_saddle_s%s_n2000.h5" % tag)
if os.path.exists(hf):
    with h5py.File(hf, "r") as f:
        tau = np.array(f["tau_saddle"]); L = np.array(f["lyapunov_saddle"])
    if L.shape[0] != tau.shape[0]:
        L = L.T
    print("members %d, lifetimes %.2f to %.2f" % (len(tau), tau.min(), tau.max()))
    print("mean spectrum: " + " ".join("%.3f" % v for v in L.mean(axis=0)))
    order = np.argsort(tau); thirds = np.array_split(order, 3)
    for i, idx in enumerate(thirds, 1):
        m = L[idx].mean(axis=0)
        print("lifetime tercile %d (tau %.2f to %.2f): lambda_2 %.3f lambda_3 %.3f lambda_4 %.3f, sum of the three %.3f" % (
            i, tau[idx].min(), tau[idx].max(), m[1], m[2], m[3], m[1] + m[2] + m[3]))
else:
    print("no saddle spectrum file for tag %s" % tag)
E = np.fromfile(os.path.join(runs, "edge_s%s_n2000.f32" % tag), dtype=np.float32).reshape(-1, 5).astype(float)
E = E[30000:]                                   # spin-up of 2.25 time units
T, S = E[:, 3], E[:, 4]
def jac(T, S):
    q = T - S; s = np.sign(q)                   # |S - T| = s (T - S)
    a = -1 / EPS_A - 1 - MU * s * (2 * T - S); b = MU * s * T
    c = -MU * s * S; d = -1 - MU * s * (T - 2 * S)
    return a, b, c, d
a, b, c, d = jac(T, S)
tr = a + d; det = a * d - b * c; disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
lmax = tr / 2 + disc; lmin = tr / 2 - disc
print("ocean Jacobian along the track: largest eigenvalue mean %.3f, quantiles 5/50/95 %% %.3f %.3f %.3f; smallest mean %.3f; trace mean %.3f" % (
    lmax.mean(), *np.percentile(lmax, [5, 50, 95]), lmin.mean(), tr.mean()))
am, bm, cm, dm = a.mean(), b.mean(), c.mean(), d.mean()
ev = np.linalg.eigvals(np.array([[am, bm], [cm, dm]]))
print("eigenvalues of the mean Jacobian: %s; mean (T, S) %.4f %.4f; share of rows with q < 0: %.3f" % (
    " ".join("%.3f" % v for v in sorted(ev.real, reverse=True)), T.mean(), S.mean(), np.mean(T - S < 0)))
