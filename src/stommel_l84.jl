# Stommel box ocean coupled to the Lorenz-84 atmosphere, scaled formulation.
#
# Model of Gottwald (2021, Climate Dynamics) as used by Mehling, Borner and Lucarini (2024, Physica D 459, 134043).
# This file is a port of the model functions of the repository amoc-edgetrack (model_definitions.jl; MIT licence,
# copyright 2023 Oliver Mehling; licence text in LICENSE-THIRD-PARTY-amoc-edgetrack.txt) to the current packages.
#
# State u = (x, y, z, T, S): x, y, z are the Lorenz-84 variables divided by the scale s, T and S the temperature and
# salinity differences of the Stommel model. The parameter vector is
#   p = (a, b, mu, eps_a, eps_f, F0, F1, G0, G1, theta0, theta1, sigma0, sigma1, x_mean, Delta_mean, s).
module StommelL84

using StaticArrays

export smoothabs, parameters_default, parameters_scaled, rhs_scaled, rhs_scaled!

# smooth version of the absolute value used by the original code
smoothabs(x, xi = 10000) = x * tanh(x * xi)

"Default parameters of the unscaled model (15 values), long-run Lorenz-84 statistics as in the original code."
function parameters_default()
    a, b, F0, G0 = 0.25, 4.0, 8.0, 1.0          # Lorenz-84
    x_std = 0.513; Delta_std = 1.071; x_mean = 1.0147; Delta_mean = 1.7463
    mu = 7.5; theta0 = 1.0; sigma0 = 0.9          # Stommel
    eps_a = 0.34; eps_f = 0.0083                  # timescales
    F1 = 0.0; G1 = 0.0                            # feedback of the ocean on the atmosphere
    perturb_scaling = 0.01                        # coupling strength of Lorenz-84 to Stommel
    theta1 = min(theta0, perturb_scaling / x_std)
    sigma1 = min(sigma0, perturb_scaling / Delta_std)
    return [a, b, mu, eps_a, eps_f, F0, F1, G0, G1, theta0, theta1, sigma0, sigma1, x_mean, Delta_mean]
end

"""
    parameters_scaled(sigma0; eps_f = 3e-4, F1 = 0.1, scale = 5000.0)

Parameter vector (16 values) of the scaled model as set in the scripts of the original code: freshwater forcing sigma0,
timescale parameter eps_f of the atmosphere, feedback F1, scale s of the atmospheric variables.
"""
function parameters_scaled(sigma0::Real; eps_f::Real = 3e-4, F1::Real = 0.1, scale::Real = 5000.0)
    p = parameters_default()
    p[7] = F1; p[5] = eps_f; p[12] = sigma0
    return vcat(p, float(scale))
end

"Right-hand side of the scaled model (deterministic version)."
function rhs_scaled(u, p, t)
    x, y, z, T, S = u
    a, b, mu, eps_a, eps_f, F0, F1, G0, G1, theta0, theta1, sigma0, sigma1, x_mean, Delta_mean, s = p
    Delta = y^2 + z^2
    T_surf = theta0 + theta1 * (s * x - x_mean) / sqrt(eps_f)
    S_surf = sigma0 + sigma1 * (s^2 * Delta - Delta_mean) / sqrt(eps_f)
    dx = 1 / eps_f * (-s * Delta - a / s * (s * x - F0 - F1 * T))
    dy = 1 / eps_f * (s * x * y - s * b * x * z - (s * y - G0 + G1 * T) / s)
    dz = 1 / eps_f * (s * b * x * y + s * x * z - z)
    dT = -1 / eps_a * (T - T_surf) - T - mu * smoothabs(S - T) * T
    dS = S_surf - S - mu * smoothabs(S - T) * S
    return SA[dx, dy, dz, dT, dS]
end


"""
    rhs_scaled!(du, u, p, t)

In-place version of rhs_scaled. For edge tracking the single-state integrator of the basin map and the stacked integrator of the
two shadowing trajectories must perform exactly the same floating-point operations, otherwise the labels of states close to the
basin boundary (almost full dimension, strongly chaotic atmosphere) change between the two integrators; both use this in-place form.
Measured on 24 Nov 2026 (Julia 1.11.9, DynamicalSystems 3.7.0, Attractors 2.0.5, fixed step Dormand-Prince, sigma0 = 0.9): after 0.5 time units the first
state of a stacked pair differs from the single-state trajectory by 6e-3 for the out-of-place function and by exactly 0 for this in-place function.
"""
function rhs_scaled!(du, u, p, t)
    x, y, z, T, S = u
    a, b, mu, eps_a, eps_f, F0, F1, G0, G1, theta0, theta1, sigma0, sigma1, x_mean, Delta_mean, s = p
    Delta = y^2 + z^2
    T_surf = theta0 + theta1 * (s * x - x_mean) / sqrt(eps_f)
    S_surf = sigma0 + sigma1 * (s^2 * Delta - Delta_mean) / sqrt(eps_f)
    du[1] = 1 / eps_f * (-s * Delta - a / s * (s * x - F0 - F1 * T))
    du[2] = 1 / eps_f * (s * x * y - s * b * x * z - (s * y - G0 + G1 * T) / s)
    du[3] = 1 / eps_f * (s * b * x * y + s * x * z - z)
    du[4] = -1 / eps_a * (T - T_surf) - T - mu * smoothabs(S - T) * T
    du[5] = S_surf - S - mu * smoothabs(S - T) * S
    return nothing
end

end # module
