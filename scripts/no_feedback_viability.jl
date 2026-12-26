# Viability pre-check of the control without feedback (rule results/decision_rule_no_feedback_2026-11-27.txt):
# from the start state u1 of the edge-tracking script, 20 time units of spin-up, then 50 time units; the on state is viable
# if Psi = T - S stays positive and every sample (every 10th integrator state) lies within 0.05 of the mean (T, S).
# usage: julia --project=. scripts/no_feedback_viability.jl <F1> <sigma0> [<sigma0> ...]
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEq, Printf

const DT = 7.5e-6
F1 = parse(Float64, ARGS[1]); sigmas = parse.(Float64, ARGS[2:end])
u1 = [2.0, 1.0, 0.0, 1.5, 0.5] ./ [5000.0, 5000.0, 5000.0, 1.0, 1.0]
Threads.@threads for s0 in sigmas
    p = parameters_scaled(s0; F1 = F1)
    integ = init(ODEProblem(rhs_scaled!, copy(u1), (0.0, 1e6), p), DP5(); adaptive = false, dt = DT, save_everystep = false,
                 save_start = false, save_end = false, dense = false, maxiters = typemax(Int))
    for _ in 1:round(Int, 20 / DT); step!(integ); end
    n = round(Int, 50 / DT); TS = zeros(2, n ÷ 10); k = 0
    for st in 1:n
        step!(integ)
        if st % 10 == 0
            k += 1; TS[1, k] = integ.u[4]; TS[2, k] = integ.u[5]
        end
    end
    mT, mS = sum(TS[1, :]) / k, sum(TS[2, :]) / k
    minpsi = minimum(TS[1, :] .- TS[2, :]); maxd = maximum(hypot.(TS[1, :] .- mT, TS[2, :] .- mS))
    @printf("viability F1=%.2f sigma0=%.3f mean_T=%.5f mean_S=%.5f min_psi=%.5f max_dist=%.5f viable=%s\n",
            F1, s0, mT, mS, minpsi, maxd, minpsi > 0 && maxd <= 0.05)
end
