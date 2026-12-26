# Data of Figure 1 (geometry of the coupled model at one forcing value): attractor trajectories, the edge track, trajectories that leave the
# edge state toward both attractors, and final-state maps on a (T, S) section at a fixed atmospheric state taken from the edge track.
# usage: julia --project=. scripts/geometry_data.jl <sigma0> <edge file .jld2> <output folder> <map points per side> <zoom half-width> [maps only: 1]
# A state is labelled by the attractor whose mean (T, S) it approaches to within 0.05 (at most 15 time units, then the nearest mean), as in
# scripts/box_counting_section.jl.
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, DynamicalSystems, OrdinaryDiffEqLowOrderRK, Statistics, Random, Printf, Dates, LinearAlgebra, JLD2, DelimitedFiles
sigma0 = parse(Float64, ARGS[1]); edgefile = ARGS[2]; outdir = ARGS[3]; npix = parse(Int, ARGS[4]); zhw = parse(Float64, ARGS[5])
mapsonly = length(ARGS) >= 6 && ARGS[6] == "1"
mkpath(outdir); Random.seed!(20261126)
scale = 5000.0; dt = 7.5e-6; Tmax = 15.0; chunk = 0.25; radius = 0.05
p = parameters_scaled(sigma0); diffeq = (alg = DP5(), adaptive = false, dt = dt)
u1 = [2.0, 1.0, 0.0, 1.5, 0.5] ./ [scale, scale, scale, 1.0, 1.0]
u2 = [1.0, 0.0, 2.0, 1.5, 1.125] ./ [scale, scale, scale, 1.0, 1.0]
ds = CoupledODEs(rhs_scaled!, collect(u1), p; diffeq = diffeq)
t0 = now()
traj(u0, T, Ttr, dts) = Matrix(trajectory(ds, T, u0; Ttr = Ttr, Δt = dts)[1])
A1 = traj(u1, 20.0, 150.0, 7.5e-4); A2 = traj(u2, 20.0, 150.0, 7.5e-4)
means = [vec(mean(A1; dims = 1))[4:5], vec(mean(A2; dims = 1))[4:5]]
E = load(edgefile, "edge"); tE = load(edgefile, "time")
k0 = findfirst(t -> t - tE[1] >= 2.25, tE)
@printf("sigma0 %.3f: attractor means %s %s; edge track %d rows from row %d [%s]\n", sigma0, string(round.(means[1]; digits = 4)),
        string(round.(means[2]; digits = 4)), size(E, 1), k0, string(canonicalize(now() - t0)))
if !mapsonly
    writedlm(joinpath(outdir, "attractor_on.csv"), A1, ','); writedlm(joinpath(outdir, "attractor_off.csv"), A2, ',')
    writedlm(joinpath(outdir, "edge_track.csv"), E[k0:10:end, :], ',')
end
function label_states(states)
    n = length(states); labels = zeros(Int8, n); cur = [copy(s) for s in states]; alive = collect(1:n); t = 0.0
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
# trajectories that leave the edge state: 24 track states, each displaced by +-1e-3 along the line between the attractor means
if !mapsonly
    d = (means[2] .- means[1]) ./ norm(means[2] .- means[1])
    picks = round.(Int, range(k0, size(E, 1), length = 24))
    open(joinpath(outdir, "departures.csv"), "w") do io
        println(io, "id,sign,label,t,T,S,x,y,z")
        for (id, k) in enumerate(picks), sg in (-1, 1)
            u = copy(E[k, :]); u[4:5] .+= sg * 1e-3 .* d
            X = traj(u, 6.0, 0.0, 7.5e-4); lab = 0
            for r in axes(X, 1)
                for j in 1:2; norm(X[r, 4:5] .- means[j]) < radius && (lab = j); end
                lab != 0 && (X = X[1:r, :]; break)
            end
            for r in axes(X, 1)
                @printf(io, "%d,%d,%d,%.5f,%.6f,%.6f,%.6e,%.6e,%.6e\n", id, sg, lab, (r - 1) * 7.5e-4, X[r, 4], X[r, 5], X[r, 1], X[r, 2], X[r, 3])
            end
        end
    end
    @printf("departures done [%s]\n", string(canonicalize(now() - t0)))
end
# final-state maps at the atmospheric state of the middle of the track: a wide window and a zoom around the edge state of that row
km = (k0 + size(E, 1)) ÷ 2; atm = E[km, 1:3]; ce = E[km, 4:5]
function fsmap(Tlo, Thi, Slo, Shi, n, name)
    Ts = range(Tlo, Thi, length = n); Ss = range(Slo, Shi, length = n)
    states = [vcat(atm, [T, S]) for S in Ss for T in Ts]
    t1 = now(); lab = label_states(states)
    writedlm(joinpath(outdir, name * ".csv"), reshape(lab, n, n)', ',')
    open(joinpath(outdir, name * "_axes.txt"), "w") do io
        @printf(io, "T %.6f %.6f S %.6f %.6f n %d atmosphere %.6e %.6e %.6e row %d\n", Tlo, Thi, Slo, Shi, n, atm..., km)
    end
    @printf("%s: %d labels, share of label 2 %.3f [%s]\n", name, n * n, mean(lab .== 2), string(canonicalize(now() - t1)))
end
fsmap(0.52, 0.76, 0.34, 0.80, npix, "map_wide")
fsmap(ce[1] - zhw, ce[1] + zhw, ce[2] - zhw, ce[2] + zhw, npix, "map_zoom")
