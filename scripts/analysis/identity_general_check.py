"""Check of the eigenvalue identity of the two-box ocean for general parameters (27 Nov 2026).
Model (branch Psi = T - S > 0):  dT/dt = a - T (p + m Psi),  dS/dt = b - S (q + m Psi)  (Stommel 1961 flow law, linear in |Psi|).
Claim: at each equilibrium Psi_i the Jacobian eigenvalues are -m (Psi_i - Psi_j), j != i, over the three roots of the cubic
P(Psi) = a (q + m Psi) - b (p + m Psi) - Psi (p + m Psi)(q + m Psi), including a root outside the branch.
Contrast: Cessi's flow law with (T - S)^2 in place of m |T - S| (Glendinning and Simpson 2022), where the slow eigenvalues of
node and saddle differ.
Usage: python3 -I identity_general_check.py
"""
import numpy as np
rng = np.random.default_rng(20261127)

def jac(T, S, p, q, m):
    Psi = T - S
    return np.array([[-(p + m * Psi) - m * T, m * T], [-m * S, -(q + m * Psi) + m * S]])

worst, n_eq = 0.0, 0
for trial in range(20000):
    p, q, m = rng.uniform(0.2, 5.0), rng.uniform(0.2, 5.0), rng.uniform(0.5, 10.0)
    a, b = rng.uniform(0.1, 10.0), rng.uniform(0.1, 10.0)
    c = [-m ** 2, -m * (p + q), a * m - b * m - p * q, a * q - b * p]          # coefficients of P, highest power first
    roots = np.roots(c)
    for i, r in enumerate(roots):
        if abs(r.imag) > 1e-9 or r.real <= 0:
            continue                                                            # equilibria of the branch Psi > 0 only
        Psi = r.real; T = a / (p + m * Psi); S = b / (q + m * Psi)
        ev = np.sort_complex(np.linalg.eigvals(jac(T, S, p, q, m)))
        pred = np.sort_complex(np.array([-m * (Psi - roots[j]) for j in range(3) if j != i]))
        worst = max(worst, np.max(np.abs(ev - pred)) / max(1.0, np.max(np.abs(ev))))
        n_eq += 1
print("Stommel flow law: %d equilibria in 20000 random parameter sets; largest relative deviation from -m (Psi_i - Psi_j): %.1e" % (n_eq, worst))

# Cessi's version (Glendinning and Simpson 2022, Eq. 29): dx/dt = -alpha (x - 1) - x (1 + mm (x - y)^2), dy/dt = pp - y (1 + mm (x - y)^2)
alpha, mm = 36.0, 7.5
def rhs(v, pp):
    x, y = v; g = 1 + mm * (x - y) ** 2
    return np.array([-alpha * (x - 1) - x * g, pp - y * g])
def jac_c(v, pp, h=1e-7):
    return np.array([(rhs(v + h * e, pp) - rhs(v - h * e, pp)) / (2 * h) for e in np.eye(2)]).T
print("Cessi flow law, alpha = 36, m = 7.5: slow eigenvalues of node and saddle")
for pp in (0.95, 1.0, 1.05):
    eqs = []
    for y0 in np.linspace(0.0, 1.5, 3001):
        v = np.array([1.0, y0])
        for _ in range(60):
            v = v - np.linalg.solve(jac_c(v, pp), rhs(v, pp))
        if np.linalg.norm(rhs(v, pp)) < 1e-10 and not any(np.linalg.norm(v - w) < 1e-6 for w in eqs):
            eqs.append(v)
    eqs.sort(key=lambda w: w[1])
    out = []
    for w in eqs:
        ev = np.linalg.eigvals(jac_c(w, pp)); out.append("y=%.4f eig %s" % (w[1], np.array2string(np.sort(ev.real), precision=3)))
    print("  p = %.2f: " % pp + "; ".join(out))

# Limit of fast temperature relaxation (p -> infinity with a / p fixed): T -> a / p, the branch condition becomes a quadratic in Psi,
# the third root moves to -infinity with the fast eigenvalue, and the slow eigenvalues are +-m (Psi_on - Psi_sa), the elementary
# property of two roots of a quadratic (stated for the asymptotic two-box model by Thual and McWilliams 1992, Appendix C).
print("Fast temperature relaxation, theta = a / p = 1, q = 1, m = 7.5, b = 0.9:")
for p in (1 / 0.34, 30.0, 300.0, 3000.0):
    a, b, q, m = p * 1.0, 0.9, 1.0, 7.5
    roots = np.sort(np.roots([-m ** 2, -m * (p + q), a * m - b * m - p * q, a * q - b * p]).real)
    psa, pon = roots[1], roots[2]
    Ts, Ss = a / (p + m * psa), b / (q + m * psa); To, So = a / (p + m * pon), b / (q + m * pon)
    es = np.sort(np.linalg.eigvals(jac(Ts, Ss, p, q, m)).real); eo = np.sort(np.linalg.eigvals(jac(To, So, p, q, m)).real)
    print("  p = %7.2f: third root %9.3f; saddle eigenvalues %s; on-state eigenvalues %s" % (
        p, roots[0], np.array2string(es, precision=3), np.array2string(eo, precision=3)))
