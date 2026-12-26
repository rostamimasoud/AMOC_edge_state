"""Verdict of the estimator check V0 (rule results/decision_rule_step2_predictions_2026-11-30.txt, section 1.10).

Reads the outputs of scripts/v0_batch.sh (escape runs of legacy_reproduction/escape_rate_v0.jl, pulse and attractor files of
scripts/v0_pulse.jl) and the stored summaries of the review controls; writes results/v0_result_2026-11-30.txt.
usage: python3 -I scripts/analysis/v0_verdict.py
"""
import os

R = os.path.expanduser("~/Documents/amoc_edge_resilience")
A = os.path.join(R, "modern", "analysis", "v0_2026-11-30")
RC = os.path.join(R, "modern", "analysis", "review_controls_2026-11-27")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "v0_result_2026-11-30.txt")

KAPPA_STORED, TOL_A = 0.6864, 5e-4
RANGE_B = (0.643, 0.677)          # stored recovery range without feedback at 0.900
RANGE_C = (0.675, 0.724)          # stored recovery range with feedback at 0.900
LO, HI = 0.8, 1.25


def kv(line):
    out = {}
    for w in line.split():
        if "=" in w:
            k, v = w.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def grep(path, prefix, extra=""):
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(prefix) and extra in line:
                return kv(line)
    return None


def cls(lo, hi):
    if lo >= LO and hi <= HI:
        return "INSIDE"
    if lo > HI:
        return "ABOVE"
    if hi < LO:
        return "BELOW"
    return "STRADDLING"


def esc(tag):
    log = os.path.join(A, "escape_" + tag, "escape.log")
    return grep(log, "RESULT", "box=full1"), grep(log, "V0BOX"), grep(log, "V0RESULT")


L = []
p = L.append
p("V0 RESULT, 30 Nov 2026 (rule results/decision_rule_step2_predictions_2026-11-30.txt, commit 00bdfc9, section 1.10)")
p("Outputs: modern/analysis/v0_2026-11-30 of the project folder. Codes: legacy_reproduction/escape_rate_v0.jl, scripts/v0_pulse.jl,")
p("scripts/v0_batch.sh, this script. Labels: (a), (b) judged; (c), (d) reported, computed after the rule.")
p("")

# attractor statistics against the stored summaries (F1 = 0.1)
p("Attractor statistics (spin-up 10, 50 time units; O against the stored summaries of the review controls where stored)")
for tag in ["s0900_f01", "s0920_f01", "s0923_f01", "s0926_f01", "s0900_f0", "s0920_f0"]:
    a = grep(os.path.join(A, "attractors_%s.txt" % tag), "sigma0")
    s = ""
    if tag.endswith("f01"):
        st = grep(os.path.join(RC, "summary_%s.txt" % tag[1:5]), "on_T")
        s = "  stored O_T=%.6f O_S=%.6f O_sdT=%.6f O_sdS=%.6f" % (st["on_T"], st["on_S"], st["on_sdT"], st["on_sdS"])
    p("  %-10s O=(%.6f, %.6f) sd=(%.6f, %.6f)  C=(%.6f, %.6f) sd=(%.6f, %.6f)%s" % (
        tag, a["O_T"], a["O_S"], a["O_sdT"], a["O_sdS"], a["C_T"], a["C_S"], a["C_sdT"], a["C_sdS"], s))
p("")

# (a)
f1, box, v0 = esc("s0900_f01")
pass_a = f1 is not None and abs(f1["kappa"] - KAPPA_STORED) <= TOL_A
p("(a) Escape counting, sigma0 = 0.900, F1 = 0.1, stored track edge_s0900_n2000")
p("    box full1, stored window: kappa = %.4f (stored %.4f, |difference| = %.1e, tolerance %.0e) -> %s" % (
    f1["kappa"], KAPPA_STORED, abs(f1["kappa"] - KAPPA_STORED), TOL_A, "PASS" if pass_a else "FAIL"))
if v0 and v0.get("status") == "OK":
    p("    estimator of 1.3/1.4 (reported): kappa = %.4f, interval [%.4f, %.4f] (bootstrap over members [%.4f, %.4f], over start"
      " points [%.4f, %.4f], thirds %.4f / %.4f / %.4f), window [%.2f, %.2f]" % (
          v0["kappa"], v0["lo"], v0["hi"], v0["boot_lo"], v0["boot_hi"], v0["bootstart_lo"], v0["bootstart_hi"],
          v0["third1"], v0["third2"], v0["third3"], v0["t_a"], v0["t_b"]))
p("")

# (b), (c)
pulses = {t: grep(os.path.join(A, "pulse_%s.txt" % t), "PULSE") for t in ["s0900_f0", "s0920_f0", "s0900_f01"]}


def pulse_line(q):
    mm = max(q["r"], q["r2"]) / min(q["r"], q["r2"]) > 1.25
    return ("r = %.4f [%.4f, %.4f], r' = %.4f [%.4f, %.4f], r/r' = %.3f%s%s, e = %s" % (
        q["r"], q["r_lo"], q["r_hi"], q["r2"], q["r2_lo"], q["r2_hi"], q["r"] / q["r2"], ", MULTI-MODE" if mm else "",
        ", D changes sign in the window" if q["sign_change"] == "true" else "", q["e"]))


qb = pulses["s0900_f0"]
pass_b = qb["r_lo"] <= RANGE_B[1] and qb["r_hi"] >= RANGE_B[0]
p("(b) Pulse without feedback, sigma0 = 0.900 (200 pairs, pulse 0.01, window [0.25, 2.5], secondary [0.5, 2.5])")
p("    " + pulse_line(qb))
p("    95 percent interval of r against the stored range [%.3f, %.3f]: %s -> %s" % (
    RANGE_B[0], RANGE_B[1], "overlaps" if pass_b else "does not overlap", "PASS" if pass_b else "FAIL"))
p("")
qc = pulses["s0900_f01"]
inside_c = qc["r_lo"] <= RANGE_C[1] and qc["r_hi"] >= RANGE_C[0]
p("(c) Pulse with feedback, sigma0 = 0.900 (reported, not judged)")
p("    " + pulse_line(qc))
p("    against the stored recovery range [%.3f, %.3f]: interval %s; r / range ends = %.3f, %.3f" % (
    RANGE_C[0], RANGE_C[1], "overlaps" if inside_c else "does not overlap", qc["r"] / RANGE_C[0], qc["r"] / RANGE_C[1]))
p("    (kick test R3 of the review controls: 0.919)")
p("")

# (d)
p("(d) Classes of kappa / r near the fold in the conventions of the rule (reported, computed after the rule)")
p("    kappa: estimator of 1.3/1.4; r: pulse of (b) without feedback, |local eigenvalue at the on mean| with feedback (single number)")
rows = [("s0900_f01", "with feedback 0.900 (not part of (d): not near the fold; shown for comparison)", None), ("s0920_f0", "without feedback 0.920", "s0920_f0"),
        ("s0920_f01", "with feedback 0.920", None), ("s0923_f01", "with feedback 0.923", None), ("s0926_f01", "with feedback 0.926", None)]
for tag, label, ptag in rows:
    f1, box, v0 = esc(tag)
    p("  %s" % label)
    if box is None:
        p("    no output")
        continue
    p("    box: centre (%.4f, %.4f), half-widths (%.4f, %.4f), halved: %s; gaps in sd (T, S): O (%.2f, %.2f), C (%.2f, %.2f)%s" % (
        box["centre_T"], box["centre_S"], box["hw_T"], box["hw_S"], box["halved"], box["gapO_T"], box["gapO_S"],
        box["gapC_T"], box["gapC_S"], "" if box["halved"] == "none" else
        "; before halving O (%.2f, %.2f), C (%.2f, %.2f)" % (box["gapO0_T"], box["gapO0_S"], box["gapC0_T"], box["gapC0_S"])))
    if v0 is None or v0.get("status") != "OK":
        p("    kappa VOID (exclusion check failed after halving): not judged")
        continue
    flag = " FLAG (re-entry share above 5 percent)" if v0["reentry_share"] > 0.05 else ""
    p("    kappa = %.4f [%.4f, %.4f] (members [%.4f, %.4f], start points [%.4f, %.4f], thirds %.4f / %.4f / %.4f), window [%.2f, %.2f],"
      " N0 = %d, N(t_end) below max(30, 0.05 N0): %s" % (
          v0["kappa"], v0["lo"], v0["hi"], v0["boot_lo"], v0["boot_hi"], v0["bootstart_lo"], v0["bootstart_hi"], v0["third1"],
          v0["third2"], v0["third3"], v0["t_a"], v0["t_b"], v0["N0"], v0["reached_nmin"]))
    p("    re-entry before t_b: %.4f of all members (%.4f of the members that left)%s; outside the box at t = 0: %.4f;"
      " box full1 (stored window) kappa = %.4f" % (v0["reentry_share"], v0["reentry_share_of_leavers"], flag, v0["start_outside"], f1["kappa"]))
    gaps_out = []
    with open(os.path.join(A, "escape_" + tag, "v0_members_%s.csv" % tag)) as f:
        next(f)
        for line in f:
            w = line.strip().split(",")
            te, tr = float(w[3]), float(w[4])
            if tr == tr and tr <= v0["t_b"]:
                gaps_out.append(tr - te)
    gaps_out.sort()
    if gaps_out:
        n = len(gaps_out)
        p("    time outside before the re-entry (added after the values were seen): median %.3f, 90th percentile %.3f, share below 0.05: %.3f"
          % (gaps_out[n // 2], gaps_out[min(n - 1, int(0.9 * n))], sum(g < 0.05 for g in gaps_out) / n))
    if ptag:
        q = pulses[ptag]
        rlo, rhi, rtxt = q["r_lo"], q["r_hi"], "r = %.4f [%.4f, %.4f] from the pulse (%s)" % (q["r"], q["r_lo"], q["r_hi"], pulse_line(q))
        rp = q["r"]
    else:
        st = grep(os.path.join(RC, "summary_%s.txt" % tag[1:5]), "on_T")
        rp = rlo = rhi = abs(st["on_lam_at_mean"])
        rtxt = "r = |on_lam_at_mean| = %.4f" % rp
    lo, hi = v0["lo"] / rhi, v0["hi"] / rlo
    p("    " + rtxt)
    p("    kappa / r = %.3f, interval [%.3f, %.3f] -> %s" % (v0["kappa"] / rp, lo, hi, cls(lo, hi)))
p("")
p("OVERALL: V0 %s ((a) %s, (b) %s)" % ("PASSES" if pass_a and pass_b else "FAILS", "PASS" if pass_a else "FAIL",
                                       "PASS" if pass_b else "FAIL"))
p("")


def lam_plus(T, S, eps_a=0.34, mu=7.5):
    s = 1.0 if T > S else -1.0
    j11 = -1 / eps_a - 1 - mu * s * (2 * T - S); j12 = mu * s * T; j21 = -mu * s * S; j22 = -1 - mu * s * (T - 2 * S)
    tr = j11 + j22; dt = j11 * j22 - j12 * j21; disc = (tr / 2) ** 2 - dt
    return tr / 2 + disc ** 0.5 if disc >= 0 else tr / 2


p("Diagnostics, added after the values were seen (not judged): |local eigenvalue of the averaged-ocean Jacobian at the on mean| without feedback:")
for tag in ["s0900_f0", "s0920_f0"]:
    a = grep(os.path.join(A, "attractors_%s.txt" % tag), "sigma0")
    p("  %s: %.4f (pulse r = %.4f)" % (tag, abs(lam_plus(a["O_T"], a["O_S"])), pulses[tag]["r"]))
p("  At 0.900 the pulse r lies between the stored recovery range (from the on-attractor spectrum) and this local eigenvalue.")
p("  Re-entries: at every value at least 82 percent of the members leave the box of 1.4 and come back, about 98 percent of them")
p("  within 0.05 time units (fast crossings of the box edge). At 0.900 the box contains the whole track (no member starts outside)")
p("  and kappa is close to that of box full1; near the fold the half-width in T is smaller than the half-range of the track in T")
p("  (box full1 half-widths below) and 2 to 3.5 percent of the members start outside the box.")
for tag in ["s0900_f01", "s0920_f0", "s0920_f01", "s0923_f01", "s0926_f01"]:
    log = os.path.join(A, "escape_" + tag, "escape.log")
    w = None
    with open(log, errors="replace") as f:
        for line in f:
            if line.startswith("box full1"):
                w = [float(x) for x in line.split("[")[1].split("]")[0].split(",")]
    b = esc(tag)[1]
    p("  %s: box 1.4 half-widths (T, S) = (%.4f, %.4f); box full1 half-widths = (%.4f, %.4f)" % (tag, b["hw_T"], b["hw_S"], w[3] / 2, w[4] / 2))
p("")
p("Choices not fixed by the rule (made before any value was seen):")
p("  - mean of E = mean of T and S over the track after the spin-up (the centre of the box of 1.3);")
p("  - bootstrap of 1.3 over single members (the 5 perturbed members of a start point counted separately); the bootstrap over start")
p("    points is reported beside it; percentiles 2.5 and 97.5 percent; thirds fitted with their own N0, t_a and t_b;")
p("  - exclusion check failing: every half-width with gap below 3 sd against the failing attractor is halved (both, since the")
p("    condition fails only when both coordinates fail); O and C statistics from spin-up 10 and 50 time units of the stored")
p("    attractor points (protocol of the review controls);")
p("  - re-entry share: members that left the box and are inside it again at an output time up to t_b, over all members;")
p("  - pulse: D sampled every 0.01 time units; fit over all samples in the window; pairs from one on-attractor run;")
p("  - integration of the escape members continued past the stop of driver 2 while N >= max(30, 0.05 N0), up to 40 time units.")

text = "\n".join(L) + "\n"
with open(OUT, "w") as f:
    f.write(text)
print(text)
