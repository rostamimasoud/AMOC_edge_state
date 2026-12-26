# More data for Figure 1 at one forcing value. Two modes:
#   tree: trajectories that start on the edge track, displaced by +-delta along the line joining the attractor means, followed until they
#         come within 0.05 of an attractor mean or for at most tmax time units; (t, T, S) every 0.0075 time units.
#         usage: julia --project=. scripts/geometry_tree_map.jl <sigma0> <edge .jld2> <out folder> tree <n start points> <delta> <tmax> [<tail>]
#         tail (default 0): time units written after the first approach to an attractor mean, so that the plotted path enters the attractor.
#   map:  final-state labels on a (T, S) grid at the atmospheric state of the middle row of the track, rows row0..row1 of an n x n grid.
#         usage: ... map <Tlo> <Thi> <Slo> <Shi> <n> <row0> <row1> <name>
# Labels as in scripts/geometry_data.jl (within 0.05 of an attractor mean, at most 15 time units, then the nearer mean).
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, DynamicalSystems, OrdinaryDiffEqLowOrderRK, Statistics, Random, Printf, Dates, LinearAlgebra, JLD2, DelimitedFiles
sigma0 = parse(Float64, ARGS[1]); edgefile = ARGS[2]; outdir = ARGS[3]; mode = ARGS[4]
mkpath(outdir); Random.seed!(20261127)
scale = 5000.0; Tmax = 15.0; chunk = 0.25; radius = 0.05
p = parameters_scaled(sigma0); diffeq = (alg = DP5(), adaptive = false, dt = 7.5e-6)
u1 = [2.0, 1.0, 0.0, 1.5, 0.5] ./ [scale, scale, scale, 1.0, 1.0]
u2 = [1.0, 0.0, 2.0, 1.5, 1.125] ./ [scale, scale, scale, 1.0, 1.0]
ds = CoupledODEs(rhs_scaled!, collect(u1), p; diffeq = diffeq)
traj(u0, T, Ttr, dts) = Matrix(trajectory(ds, T, u0; Ttr = Ttr, Δt = dts)[1])
means = [vec(mean(traj(u1, 20.0, 150.0, 7.5e-4); dims = 1))[4:5], vec(mean(traj(u2, 20.0, 150.0, 7.5e-4); dims = 1))[4:5]]
E = load(edgefile, "edge"); tE = load(edgefile, "time"); k0 = findfirst(t -> t - tE[1] >= 2.25, tE)
if mode == "tree"
    n = parse(Int, ARGS[5]); delta = parse(Float64, ARGS[6]); tmax = parse(Float64, ARGS[7])
    tail = length(ARGS) >= 8 ? parse(Float64, ARGS[8]) : 0.0
    d = (means[2] .- means[1]) ./ norm(means[2] .- means[1])
    picks = round.(Int, range(k0, size(E, 1), length = n))
    open(joinpath(outdir, "tree.csv"), "w") do io
        println(io, "id,sign,label,t,T,S")
        for (id, k) in enumerate(picks), sg in (-1, 1)
            u = copy(E[k, :]); u[4:5] .+= sg * delta .* d
            X = traj(u, tmax, 0.0, 7.5e-3); lab = 0; last = size(X, 1)
            for r in axes(X, 1)
                for j in 1:2; norm(X[r, 4:5] .- means[j]) < radius && (lab = j); end
                lab != 0 && (last = min(size(X, 1), r + round(Int, tail / 7.5e-3)); break)
            end
            for r in 1:last
                @printf(io, "%d,%d,%d,%.4f,%.6f,%.6f\n", id, sg, lab, (r - 1) * 7.5e-3, X[r, 4], X[r, 5])
            end
        end
    end
    println("tree done: ", n, " start points")
elseif mode == "map"
    Tlo, Thi, Slo, Shi = parse.(Float64, ARGS[5:8]); n = parse(Int, ARGS[9]); r0 = parse(Int, ARGS[10]); r1 = parse(Int, ARGS[11])
    name = ARGS[12]
    km = (k0 + size(E, 1)) ÷ 2; atm = E[km, 1:3]
    function label_states(states)
        m = length(states); labels = zeros(Int8, m); cur = [copy(s) for s in states]; alive = collect(1:m); t = 0.0
        while t < Tmax && !isempty(alive)
            pds = ParallelDynamicalSystem(ds, [cur[i] for i in alive])
            step!(pds, chunk, true); t += chunk
            keep = Int[]
            for (a, i) in enumerate(alive)
                cur[i] = copy(current_state(pds, a)); hit = 0
                for j in 1:2; norm(cur[i][4:5] .- means[j]) < radius && (hit = j; break); end
                hit == 0 ? push!(keep, i) : (labels[i] = hit)
            end
            alive = keep
        end
        for i in alive; labels[i] = argmin([norm(cur[i][4:5] .- means[j]) for j in 1:2]); end
        return labels
    end
    Ts = range(Tlo, Thi, length = n); Ss = range(Slo, Shi, length = n)
    states = [vcat(atm, [T, S]) for S in Ss[r0:r1] for T in Ts]
    lab = label_states(states)
    writedlm(joinpath(outdir, @sprintf("%s_rows%04d_%04d.csv", name, r0, r1)), permutedims(reshape(lab, n, r1 - r0 + 1)), ',')
    open(joinpath(outdir, name * "_axes.txt"), "w") do io
        @printf(io, "T %.6f %.6f S %.6f %.6f n %d atmosphere %.6e %.6e %.6e row %d\n", Tlo, Thi, Slo, Shi, n, atm..., km)
    end
    @printf("%s rows %d to %d: share of label 2 %.3f\n", name, r0, r1, mean(lab .== 2))
end
