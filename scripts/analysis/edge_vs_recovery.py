"""Edge-state escape rate against on-state recovery rate in the coupled model M1 (descriptive, 26 Nov 2026).
Usage: python3 -I edge_vs_recovery.py RUNS_DIR
Reads RUNS_DIR/lyapunov_on_s<tag>.txt (code/legacy_reproduction/lyapunov_on_attractor.jl; 100 members per sigma0) and prints, per sigma0:
mean Lyapunov exponents of the on attractor with 95 percent bootstrap intervals over members (2000 resamples, seed 26) for lambda_2 to
lambda_4; the recovery rate |lambda_3|; kappa-hat of the edge state (seen, reproduction log section 9b); their ratio; u of the uncoupled
saddle (= uncoupled on-state rate); the mean (T, S) of the on attractor and its distance to the mean of the edge state; and the
record-length arithmetic with the coupled rates.
"""
import sys, os, math, random, statistics as st

SIG = [(0.800, "0800"), (0.850, "0850"), (0.900, "0900"), (0.920, "0920"), (0.926, "0926")]
KAPPA = {0.800: (1.720, 1.642, 1.821), 0.850: (1.330, 1.280, 1.384), 0.900: (0.686, 0.646, 0.736), 0.920: (0.536, 0.495, 0.568),
         0.926: (0.407, 0.370, 0.443)}                          # reproduction log 9b, block 90 percent intervals (seen)
U = {0.800: 1.5471, 0.850: 1.2038, 0.900: 0.7078, 0.920: 0.3473, 0.926: 0.0799}       # uncoupled_ocean_sheet.py
EDGE = {0.800: (0.7412, 0.7249), 0.850: (0.7145, 0.6782), 0.900: (0.6762, 0.6098), 0.920: (0.6532, 0.5670), 0.926: (0.6459, 0.5526)}
RECORDS = [("RAPID", 19), ("GLORYS12", 33), ("ORAS5", 68)]

def boot(v, rng, n=2000):
    m = [st.mean(rng.choices(v, k=len(v))) for _ in range(n)]
    m.sort(); return m[int(0.025 * n)], m[int(0.975 * n) - 1]

rng = random.Random(26); rows = {}
print("sigma0 | on attractor: lambda_1  lambda_2 [95%]  lambda_3 [95%]  lambda_4 [95%] | kappa-hat [block 90%] | kappa-hat/|lambda_3| | u (uncoupled) | |lambda_3|/u")
for s0, tag in SIG:
    lines = [l for l in open(os.path.join(sys.argv[1], "lyapunov_on_s%s.txt" % tag)) if not l.startswith("#")]
    head = open(os.path.join(sys.argv[1], "lyapunov_on_s%s.txt" % tag)).readline()
    sp = [[float(x) for x in l.split()] for l in lines]
    cols = list(zip(*sp)); means = [st.mean(c) for c in cols]; ci = [boot(list(c), rng) for c in cols]
    T = float(head.split("mean (T, S) = (")[1].split(",")[0]); S = float(head.split("mean (T, S) = (")[1].split(",")[1].split(")")[0])
    rows[s0] = (means, ci, T, S)
    k = KAPPA[s0]; r = -means[2]
    print("%.3f  | %8.2f  %+.3f [%+.3f, %+.3f]  %+.3f [%+.3f, %+.3f]  %+.3f [%+.3f, %+.3f] | %.3f [%.3f, %.3f] | %.2f | %.3f | %.2f" % (
        s0, means[0], means[1], *ci[1], means[2], *ci[2], means[3], *ci[3], k[0], k[1], k[2], k[0] / r, U[s0], r / U[s0]))
print("\nmean (T, S) of the on attractor, of the edge state, and their distance (Euclidean, dimensionless); uncoupled on-saddle distance")
UNC = {0.800: 0.4504, 0.850: 0.3491, 0.900: 0.2045, 0.920: 0.1002, 0.926: 0.0230}
for s0, tag in SIG:
    means, ci, T, S = rows[s0]; e = EDGE[s0]
    print("  %.3f  on (%.4f, %.4f)  edge (%.4f, %.4f)  |edge - on| %.4f   uncoupled |saddle - on| %.4f" % (s0, T, S, e[0], e[1], math.dist((T, S), e), UNC[s0]))
print("\nrecord-length arithmetic with the coupled rates (one time unit = a century): e-folding times 1/rate in years, and L * rate")
print("  1/|lambda_3| in years: " + "  ".join("%.3f: %.0f" % (s0, 100 / -rows[s0][0][2]) for s0, _ in SIG))
print("  1/kappa-hat in years:  " + "  ".join("%.3f: %.0f" % (s0, 100 / KAPPA[s0][0]) for s0, _ in SIG))
for name, yrs in RECORDS:
    L = yrs / 100
    print("  %-9s %d years: L |lambda_3| %s | L kappa-hat %s" % (name, yrs, " ".join("%.3f" % (L * -rows[s][0][2]) for s, _ in SIG),
          " ".join("%.3f" % (L * KAPPA[s][0]) for s, _ in SIG)))
print("  relative sd sqrt(2 / (r L)) of a decay rate r from a record of length L (large-L result for an Ornstein-Uhlenbeck process, recalled),")
print("  r = |lambda_3|: " + " | ".join("%s %s" % (name, " ".join("%.1f" % math.sqrt(2 / (-rows[s][0][2] * yrs / 100)) for s, _ in SIG)) for name, yrs in RECORDS))

# The zero exponent of the on attractor (flow direction) is estimated at -0.03 to -0.07 with intervals that exclude zero; the finite-time
# split between the neutral and the slow direction is then uncertain, so |lambda_2 + lambda_3| (contraction of the slow plane) is given
# beside |lambda_3| as a second estimate of the recovery rate.
print("\nrecovery rate from |lambda_2 + lambda_3| beside |lambda_3|, with 95 percent bootstrap intervals over members")
rng2 = random.Random(27)
for s0, tag in SIG:
    lines = [l for l in open(os.path.join(sys.argv[1], "lyapunov_on_s%s.txt" % tag)) if not l.startswith("#")]
    v = [-(float(l.split()[1]) + float(l.split()[2])) for l in lines]; m = st.mean(v); lo, hi = boot(v, rng2)
    r3 = -rows[s0][0][2]
    print("  %.3f  |lambda_3| %.3f  |lambda_2 + lambda_3| %.3f [%.3f, %.3f]  kappa-hat / rate %.2f to %.2f  rate / u %.2f to %.2f" % (
        s0, r3, m, lo, hi, KAPPA[s0][0] / m, KAPPA[s0][0] / r3, r3 / U[s0], m / U[s0]))
