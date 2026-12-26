# Equivalence of the ported model with the model of the foundation code (reference values from the legacy environment).
# Run from the code folder:  julia --project=. test/stommel_l84_check.jl
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, DynamicalSystems, OrdinaryDiffEqLowOrderRK, DelimitedFiles, Printf
failures = 0
check(name, ok) = (global failures += !ok; @printf("  %-70s %s\n", name, ok ? "ok" : "FAILED"))

# 1. right-hand side at 60 states and three values of sigma0
R = readdlm(joinpath(@__DIR__, "data", "rhs_reference.csv"), ',')
function largest_difference(R)
    worst = 0.0
    for k in 1:size(R, 1)
        p = parameters_scaled(R[k, 1]); u = R[k, 2:6]; ref = R[k, 7:11]
        d = rhs_scaled(u, p, 0.0)
        worst = max(worst, maximum(abs.(d .- ref) ./ max.(abs.(ref), 1e-12)))
    end
    return worst
end
worst = largest_difference(R)
@printf("largest relative difference of the right-hand side over %d states: %.2e\n", size(R, 1), worst)
check("right-hand side equals the original to 1e-12 relative", worst < 1e-12)

# 2. short trajectory (fixed step Dormand-Prince as in the scripts), start state of the 'on' attractor at sigma0 = 0.9
scale = 5000.0
u1 = [2.0, 1.0, 0.0, 1.5, 0.5] ./ [scale, scale, scale, 1.0, 1.0]
ds = CoupledODEs(rhs_scaled, u1, parameters_scaled(0.9); diffeq = (alg = DP5(), adaptive = false, dt = 7.5e-6))
Tref = readdlm(joinpath(@__DIR__, "data", "trajectory_reference.csv"), ',')
step!(ds, 0.0075 * (size(Tref, 1) - 1), true)
u = current_state(ds); ref = Tref[end, :]
@printf("state after %.4f time units: difference to the original %.2e (absolute), state scale %.2e\n", 0.0075 * (size(Tref, 1) - 1), maximum(abs.(u .- ref)), maximum(abs.(ref)))
check("trajectory after 0.015 time units equals the original to 1e-9", maximum(abs.(u .- ref)) < 1e-9)
# 3. in-place right-hand side (used by the edge tracking, where a single-state integrator and the integrator of two shadowing
#    trajectories must perform identical arithmetic) against the out-of-place function, bit for bit
function largest_inplace_difference(R)
    worst = 0.0; du = zeros(5)
    for k in 1:size(R, 1)
        p = parameters_scaled(R[k, 1]); u = R[k, 2:6]
        rhs_scaled!(du, u, p, 0.0)
        worst = max(worst, maximum(abs.(du .- rhs_scaled(u, p, 0.0))))
    end
    return worst
end
wi = largest_inplace_difference(R)
@printf("largest absolute difference between the in-place and the out-of-place right-hand side: %.2e\n", wi)
check("in-place right-hand side identical to the out-of-place function", wi == 0.0)

# 4. the same trajectory with the in-place function and with a stacked pair of states (ParallelDynamicalSystem) as in the edge tracking
dsi = CoupledODEs(rhs_scaled!, collect(u1), parameters_scaled(0.9); diffeq = (alg = DP5(), adaptive = false, dt = 7.5e-6))
pds = ParallelDynamicalSystem(dsi, [collect(u1), collect(u1) .+ 1e-12])
step!(dsi, 0.0075 * (size(Tref, 1) - 1), true); step!(pds, 0.0075 * (size(Tref, 1) - 1), true)
d_single = maximum(abs.(current_state(dsi) .- current_state(pds, 1)))
@printf("single-state integrator against the first state of the stacked pair after 0.015 time units: %.2e\n", d_single)
check("stacked pair reproduces the single-state trajectory to 1e-15", d_single < 1e-15)
println(failures == 0 ? "\nAll checks passed." : "\n$failures check(s) FAILED.")
exit(failures == 0 ? 0 : 1)
