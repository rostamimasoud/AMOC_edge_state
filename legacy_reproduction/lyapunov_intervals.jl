# Mean Lyapunov spectra with 95 percent bootstrap intervals (resampling the members of each ensemble) from a lyapunov_spectrum_*.h5 file, next to the values of Table 1 of the paper.
using HDF5, Statistics, Random, Printf
Random.seed!(20261125)
f = ARGS[1]
paper = Dict("u1" => [(535, 2), (-0.04, 0.02), (-0.67, 0.02), (-8.11, 0.13), (-1230, 2)],
             "u2" => [(531, 2), (-0.015, 0.017), (-2.65, 0.03), (-2.91, 0.04), (-1155, 2)],
             "saddle" => [(538, 2), (0.13, 0.07), (-0.56, 0.14), (-6.0, 0.3), (-1182, 4)])
rows = Dict("u1" => 27:3:39, "u2" => 28:3:40, "saddle" => 29:3:41)
data = h5open(f, "r") do h
    Dict("u1" => read(h, "lyapunov_u1"), "u2" => read(h, "lyapunov_u2"), "saddle" => read(h, "lyapunov_saddle"))
end
nin = 0; noverlap = 0
for key in ("u1", "u2", "saddle")
    L = data[key]; n = size(L, 1)
    @printf("%s: %d ensemble members\n", key, n)
    for j in 1:5
        m = mean(L[:, j]); bs = sort([mean(L[rand(1:n, n), j]) for _ in 1:2000]); lo = bs[50]; hi = bs[1950]
        pv, pu = paper[key][j]
        inside = abs(m - pv) <= pu; overlap = !(hi < pv - pu || lo > pv + pu)
        global nin += inside; global noverlap += overlap
        @printf("   R%02d lambda%d: mean %10.4f  95%% interval [%10.4f, %10.4f]   paper %9.3f +- %-6g   paper inside our interval: %-3s  intervals overlap: %-3s  mean inside the paper interval: %s\n",
                collect(rows[key])[j], j, m, lo, hi, pv, pu, (lo <= pv <= hi) ? "yes" : "no", overlap ? "yes" : "no", inside ? "yes" : "no")
    end
    if key == "u2"
        s = L[:, 3] .+ L[:, 4]; bs = sort([mean(s[rand(1:n, n)]) for _ in 1:2000])
        @printf("   off state lambda3 + lambda4: mean %.4f, 95%% interval [%.4f, %.4f], paper -5.560\n", mean(s), bs[50], bs[1950])
    end
end
@printf("means inside the interval of the paper: %d of 15; intervals overlapping the paper interval: %d of 15\n", nin, noverlap)
