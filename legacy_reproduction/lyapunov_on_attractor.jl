# Lyapunov spectrum of the "AMOC on" attractor of the coupled Stommel-Lorenz-84 model at one value of sigma0, with the protocol
# of lyapunov_saddle.jl of amoc-edgetrack (MIT licence, see README.txt): on trajectory of 100 time units after 20 of spin-up from
# u1, 100 members along it, 7.5 time units of tangent dynamics each after 1 time unit of tangent transient, QR every 100 steps,
# DP5 with fixed step 7.5e-6. Runs in the old environment (Julia 1.8.5, packages of 2022) with EDGETRACK_SRC set.
# Usage: julia --project=<amoc-edgetrack> lyapunov_on_attractor.jl SIGMA0 OUTFILE [F1]   (F1 default 0.1, the value of the study)
include(joinpath(ENV["EDGETRACK_SRC"], "model_definitions.jl"))
using DynamicalSystemsBase
using ChaosTools
using OrdinaryDiffEq
using Statistics
using Printf

sys2(u, p, t) = gottwald_noice_scaled(u, p, t; stochsys = false)
scale = 5000.
fw = parse(Float64, ARGS[1]); outfile = ARGS[2]
F1 = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.1
p_default = param_gwn_default()
p_scaled = zeros(length(p_default) + 1)
p_scaled[1:end-1] = p_default[:]
p_scaled[7] = F1           # feedback of T on the atmosphere
p_scaled[5] = 3e-4         # epsilon_f
p_scaled[12] = fw          # sigma0
p_scaled[end] = scale
u1 = [2., 1., 0., 1.5, 0.5] ./ [scale, scale, scale, 1., 1.]
diffeq_args = (alg = DP5(), adaptive = false, dt = 7.5e-6)
ds = ContinuousDynamicalSystem(sys2, u1, p_scaled)

t0 = time()
sol = trajectory(ds, 100., u1, Ttr = 20., Δt = diffeq_args.dt * 1000, diffeq = diffeq_args)
M = Matrix(sol)
q = M[:, 4] .- M[:, 5]                       # T - S along the trajectory (on state: q > 0)
N_sample = 100
inits = [sol[i, :] for i = 1:Int(ceil(size(sol)[1] / N_sample)):size(sol)[1]]
N_qr = Int(round(7.5 / (diffeq_args.dt * 100)))
specs = zeros(length(inits), dimension(ds))
for i in eachindex(inits)
    specs[i, :] = lyapunovspectrum(ds, N_qr; u0 = inits[i], Δt = diffeq_args.dt * 100, Ttr = 1., diffeq = diffeq_args)
end
open(outfile, "w") do io
    @printf(io, "# on attractor, sigma0 = %.3f, eps_f = 3e-4: mean (T, S) = (%.5f, %.5f), std (T, S) = (%.5f, %.5f), min q = %.5f, members %d, %.0f s\n",
            fw, mean(M[:, 4]), mean(M[:, 5]), std(M[:, 4]), std(M[:, 5]), minimum(q), length(inits), time() - t0)
    println(io, "# lambda_1 lambda_2 lambda_3 lambda_4 lambda_5 (one line per member)")
    for i in axes(specs, 1)
        println(io, join([@sprintf("%.6f", x) for x in specs[i, :]], " "))
    end
end
