# Rain amounts on a wet day: the EGPD tail, the uniform-plus-tail margins and their fits.
#
# Mirrors david_proj/rain_margins.jl (HMM_Spatial_codepaper d025421, sha256 53cd997f…): names and signatures kept, each
# written with the generic pieces.

const TBETA_SUPPORT = (1 / 32, 1 / 2)

"""
    EGPD(κ, σ, ξ)

Extended generalized Pareto law with a truncated-beta carrier, `F(y) = H(G(y))`.

`G` is the cdf of `GeneralizedPareto(0, σ, ξ)` and `H` that of `Beta(κ, κ)` truncated to `[1/32, 1/2]` and rescaled to
`[0, 1]`.
"""
struct EGPD{H<:ContinuousUnivariateDistribution,G<:GeneralizedPareto} <: ContinuousUnivariateDistribution
    carrier::H
    gpd::G
end

function EGPD(κ::Real, σ::Real, ξ::Real)
    l, u = TBETA_SUPPORT
    return EGPD((truncated(Beta(κ, κ), l, u) - l) / (u - l), GeneralizedPareto(zero(σ), σ, ξ))
end

Distributions.cdf(d::EGPD, y::Real) = cdf(d.carrier, cdf(d.gpd, y))
Distributions.logpdf(d::EGPD, y::Real) = logpdf(d.carrier, cdf(d.gpd, y)) + logpdf(d.gpd, y)
Distributions.quantile(d::EGPD, q::Real) = quantile(d.gpd, quantile(d.carrier, q))
Distributions.minimum(::EGPD) = 0.0
Distributions.maximum(::EGPD) = Inf
Distributions.insupport(::EGPD, y::Real) = y >= 0
Base.rand(rng::AbstractRNG, d::EGPD) = quantile(d, rand(rng))
Distributions.params(d::EGPD) = (d.carrier.ρ.untruncated.α, scale(d.gpd), shape(d.gpd))

# the parameters of the EGPD of a seasonal fit: κ and σ on the log scale, ξ on the logit scale
SPSM.seasonal_family(::Type{EGPD}, basis) = SPSM.TimeVaryingFamily(EGPD,
    SPSM.ParamSpec(κ = basis => SPSM.LogLink(), σ = basis => SPSM.LogLink(), ξ = basis => SPSM.LogitLink()))

"""
    MixedUniformEGPD(p, tail, a, b)

Return the law of a wet-day amount: uniform on `[a, b]` with probability `p`, `b + tail` otherwise.
"""
MixedUniformEGPD(p, tail, a, b) = SplicedDistribution(p, Uniform(a, b), tail, b)

"""
    egpd_family(T, degree)

Return the `EGPD` family whose `κ`, `σ` and `ξ` are trigonometric polynomials of `degree` over a period `T`.
"""
egpd_family(T, degree) = SPSM.seasonal_family(EGPD, SPSM.TrigBasis(T, degree))

"""
    rain_distributions(θ, T; a, b)

Return the K×D×T laws of the wet-day amount given by the coefficients `θ = (; p, κ, σ, ξ)`.
"""
function rain_distributions(θ, T; a, b)
    K, D, n = size(θ.κ)
    family = egpd_family(T, n ÷ 2)
    design = SPSM.PeriodicDesign(family.spec, 1:T)
    X = SPSM.design_matrix(SPSM.TrigBasis(T, n ÷ 2), 1:T)
    tails = [SPSM.distributions(family, design, [θ.κ[k, s, :]; θ.σ[k, s, :]; θ.ξ[k, s, :]]) for k in 1:K, s in 1:D]
    p = [logistic.(X * θ.p[k, s, :]) for k in 1:K, s in 1:D]
    return [MixedUniformEGPD(p[k, s][t], tails[k, s][t], a, b) for k in 1:K, s in 1:D, t in 1:T]
end

"""
    fit_small_rain_probability(r, t, T, degree; b, reference = zeros(2degree + 1), shrinkage = 0)

Return the coefficients of the probability that a wet-day amount is at most `b`, from amounts `r` seen on days `t`.

It maximizes the binomial loglikelihood minus `shrinkage * ‖θ - reference‖²` by Newton's method, from `reference`.
"""
fit_small_rain_probability(r, t, T, degree; b, reference = zeros(2degree + 1), shrinkage = 0.0) =
    _fit_weight(MaximumLikelihood(), r, t, T, degree; at = b, reference, shrinkage)

# the penalty of the paper code on κ, as a function of the linear predictor: the oracle of `CurveTarget(:κ)`
function _κ_penalty(ηκ, Xκ, κc, w, penalty)
    mul!(ηκ, Xκ, κc)
    s = zero(eltype(ηκ))
    @inbounds for t in eachindex(ηκ, w)
        s += w[t] * (exp(ηκ[t]) - 1)^2
    end
    return s / penalty
end

"""
    fit_egpd(y, t, θ0, T; maxiters, solver, penalty = 0.1, reference = θ0, shrinkage = 0)

Return the coefficients `[κ; σ; ξ]` of the periodic `EGPD` fitted to the excesses `y` seen on days `t`.

It minimizes the negative log-likelihood plus `Σₜ wₜ (κ(t) - 1)² / penalty`, `wₜ` the share of the excesses on day `t`,
plus `Σⱼ shrinkageⱼ (θⱼ - referenceⱼ)²`, by the derivative-free `solver` from `θ0`. `shrinkage` is a number or one weight
per coefficient.
"""
function fit_egpd(y, t, θ0, T; maxiters, solver, penalty = 0.1, reference = θ0, shrinkage = 0.0)
    w = shrinkage isa Number ? fill(Float64(shrinkage), length(θ0)) : collect(Float64, shrinkage)
    shrink = all(iszero, w) ? nothing : _Shrinkage(w, collect(Float64, reference))   # zero weights add no term
    m = Seasonal(EGPD; season = (length(θ0) ÷ 3 - 1) ÷ 2)
    est = MaximumLikelihood(; solver, maxiters, additional_loss = CurveTarget(:κ; target = 1.0, scale = penalty))
    return first(_fit_tail(m, est, y, t, θ0, T; maxiters, solver, shrink))
end

"""
    fit_rain_margins(R, z, n2t, θ0; T, a, b, maxiters, solver, reference = nothing, shrinkage = 0, ξ_shrinkage = 0)

Return the coefficients `(; p, κ, σ, ξ)`, each K×D×n, of the margins fitted to the amounts `R` (D×N) in each state of `z`.

A day is wet where `R ≥ a`. `θ0 = (; κ, σ, ξ)` starts the EGPD fits, and its size gives the number of states and the degree.
Each fit adds `shrinkage * ‖θ - reference‖²` to its loss, and `ξ_shrinkage` more on the seasonal harmonics of `ξ`;
`reference = (; p, κ, σ, ξ)` is shaped like the result, and defaults to `θ0` and `p = 0`.
"""
function fit_rain_margins(R, z, n2t, θ0; T, a, b, maxiters, solver, reference = nothing, shrinkage = 0.0, ξ_shrinkage = 0.0)
    K, D, n = size(θ0.κ)
    degree = n ÷ 2
    weights = [fill(float(shrinkage), 2n + 1); fill(shrinkage + ξ_shrinkage, n - 1)]   # [κ; σ; ξ], ξ's constant first
    ref = something(reference, merge((p = zeros(K, D, n),), θ0))
    state_idx = [findall(==(k), z) for k in 1:K]
    θ = (p = zeros(K, D, n), κ = zeros(K, D, n), σ = zeros(K, D, n), ξ = zeros(K, D, n))
    Threads.@threads for I in CartesianIndices((K, D))
        k, s = Tuple(I)
        wet = filter(i -> R[s, i] >= a, state_idx[k])
        r, t = R[s, wet], n2t[wet]
        θ.p[k, s, :] = fit_small_rain_probability(r, t, T, degree; b, reference = ref.p[k, s, :], shrinkage)
        above = r .> b
        u = fit_egpd(r[above] .- b, t[above], [θ0.κ[k, s, :]; θ0.σ[k, s, :]; θ0.ξ[k, s, :]], T; maxiters, solver,
            reference = [ref.κ[k, s, :]; ref.σ[k, s, :]; ref.ξ[k, s, :]], shrinkage = weights)
        θ.κ[k, s, :], θ.σ[k, s, :], θ.ξ[k, s, :] = @views u[1:n], u[n+1:2n], u[2n+1:3n]
    end
    return θ
end
