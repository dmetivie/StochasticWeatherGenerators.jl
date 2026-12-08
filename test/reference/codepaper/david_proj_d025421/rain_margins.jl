# # Rain amounts on a wet day
#
# Uniform on `[a, b]` with probability `p`, `b + EGPD` above `b`. Every parameter is a
# trigonometric polynomial of the day of the year, one per hidden state and site, stored as a
# named tuple `(; p, κ, σ, ξ)` of `K × D × (2degree + 1)` coefficient arrays. `p` and `ξ` go
# through a logistic, `κ` and `σ` through `exp`.

using Distributions, LogExpFunctions
using LinearAlgebra: I, mul!
using SmoothPeriodicStatsModels
using Optimization, SimpleNonlinearSolve   # load `fit_loss_optim` of SmoothPeriodicStatsModels
using OptimizationOptimJL: NelderMead

const TBETA_SUPPORT = (1 / 32, 1 / 2)

"""
    EGPD(κ, σ, ξ)

Extended generalized Pareto law with a truncated-beta carrier, `F(y) = H(G(y))`.

`G` is the cdf of `GeneralizedPareto(0, σ, ξ)` and `H` that of `Beta(κ, κ)` truncated to
`[1/32, 1/2]` and rescaled to `[0, 1]`: the law of `ExtendedGeneralizedPareto(TBeta(κ),
GeneralizedPareto(0, σ, ξ))` in ExtendedExtremes.jl.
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

"""
    MixedUniformEGPD(p, tail, a, b)

Law of a wet-day amount: uniform on `[a, b]` with probability `p`, `b + tail` otherwise.
"""
struct MixedUniformEGPD{P<:Real,E<:EGPD} <: ContinuousUnivariateDistribution
    p::P
    tail::E
    a::Float64
    b::Float64
end

Distributions.cdf(d::MixedUniformEGPD, r::Real) = r ≤ d.b ?
    d.p * clamp((r - d.a) / (d.b - d.a), 0, 1) : d.p + (1 - d.p) * cdf(d.tail, r - d.b)

Distributions.quantile(d::MixedUniformEGPD, q::Real) = q ≤ d.p ?
    d.a + (d.b - d.a) * q / d.p : d.b + quantile(d.tail, (q - d.p) / (1 - d.p))

"""
    egpd_family(T, degree) -> TimeVaryingFamily

The `EGPD` whose `κ`, `σ` and `ξ` are trigonometric polynomials of `degree` over a period `T`.
"""
egpd_family(T, degree) = TimeVaryingFamily(EGPD, ParamSpec(
    κ=TrigBasis(T, degree) => LogLink(),
    σ=TrigBasis(T, degree) => LogLink(),
    ξ=TrigBasis(T, degree) => LogitLink()))

"""
    rain_distributions(θ, T; a, b) -> Array{MixedUniformEGPD,3}

The `K × D × T` laws of the wet-day amount given by the coefficients `θ = (; p, κ, σ, ξ)`.
"""
function rain_distributions(θ, T; a, b)
    K, D, n = size(θ.κ)
    family = egpd_family(T, n ÷ 2)
    design = PeriodicDesign(family.spec, 1:T)
    X = design_matrix(TrigBasis(T, n ÷ 2), 1:T)
    tails = [distributions(family, design, [θ.κ[k, s, :]; θ.σ[k, s, :]; θ.ξ[k, s, :]]) for k in 1:K, s in 1:D]
    p = [logistic.(X * θ.p[k, s, :]) for k in 1:K, s in 1:D]
    return [MixedUniformEGPD(p[k, s][t], tails[k, s][t], a, b) for k in 1:K, s in 1:D, t in 1:T]
end

"""
    fit_small_rain_probability(r, t, T, degree; b, reference = zeros(2degree + 1), shrinkage = 0) -> Vector

Coefficients of the probability that a wet-day amount is at most `b`, from amounts `r` seen on days `t`.

Maximizes the binomial loglikelihood minus `shrinkage * ‖θ - reference‖²`, by Newton's method.
"""
function fit_small_rain_probability(r, t, T, degree; b, reference=zeros(2degree + 1), shrinkage=0.0)
    trials, small = zeros(T), zeros(T)
    for (rᵢ, tᵢ) in zip(r, t)
        trials[tᵢ] += 1
        small[tᵢ] += rᵢ ≤ b
    end
    days = findall(>(0), trials)
    X, m, c = design_matrix(TrigBasis(T, degree), days), trials[days], small[days]
    objective(θ) = sum(m .* log1pexp.(X * θ) .- c .* (X * θ)) + shrinkage * sum(abs2, θ .- reference)
    θ = float.(collect(reference))
    for _ in 1:200
        p = logistic.(X * θ)
        gradient = X' * (m .* p .- c) .+ 2shrinkage .* (θ .- reference)
        hessian = X' * (X .* (m .* p .* (1 .- p))) + (2shrinkage + 1e-10) * I
        Δ = hessian \ gradient
        step, current = 1.0, objective(θ)
        while objective(θ .- step .* Δ) > current && step > 1e-12
            step /= 2
        end
        θ .-= step .* Δ
        maximum(abs, step .* Δ) < 1e-10 && break
    end
    return θ
end

function _κ_penalty(ηκ, Xκ, κc, w, penalty)
    mul!(ηκ, Xκ, κc)
    s = zero(eltype(ηκ))
    @inbounds for t in eachindex(ηκ, w)
        s += w[t] * (exp(ηκ[t]) - 1)^2
    end
    return s / penalty
end

"""
    fit_egpd(y, t, θ0, T; maxiters, penalty = 0.1, reference = θ0, shrinkage = 0) -> Vector

Coefficients `[κ; σ; ξ]` of the periodic `EGPD` fitted to the excesses `y` seen on days `t`.

Minimizes the negative loglikelihood plus `Σₜ wₜ (κ(t) - 1)² / penalty`, `wₜ` the share of the
excesses on day `t`, plus `Σⱼ shrinkageⱼ (θⱼ - referenceⱼ)²`, by Nelder-Mead from `θ0`.
`shrinkage` is a number or one weight per coefficient.
"""
function fit_egpd(y, t, θ0, T; maxiters, penalty=0.1, reference=θ0, shrinkage=0.0,
    family=egpd_family(T, (length(θ0) ÷ 3 - 1) ÷ 2),
    design=PeriodicDesign(family.spec, 1:T))
    groups = group_by_time(t, T)
    nll = PeriodicNLL(family, design, y, groups)
    w = length.(groups) ./ max(length(y), 1)
    Xκ = design.designs[blockindex(family.spec, :κ)]
    ηκ = Vector{float(eltype(θ0))}(undef, size(Xκ, 1))
    loss(θ, _) = nll(θ) + _κ_penalty(ηκ, Xκ, coefs(family.spec, θ, :κ), w, penalty) +
                 sum(shrinkage .* abs2.(θ .- reference))
    # the carrier's normalization, `beta_inc` in κ, has no derivative: hence Nelder-Mead
    sol = fit_loss_optim(loss, y, θ0; solver=NelderMead(), adtype=NoAD(), solve_kwargs=(; maxiters))
    return sol.u
end

"""
    fit_rain_margins(R, z, n2t, θ0; T, a, b, maxiters, reference = nothing, shrinkage = 0, ξ_shrinkage = 0) -> NamedTuple

Coefficients `(; p, κ, σ, ξ)` of the margins fitted to the amounts `R` (`D × N`) in each state of `z`.

A day is wet where `R ≥ a`. `θ0 = (; κ, σ, ξ)` starts the EGPD fits, and its size gives the
number of states and the degree. Each fit adds `shrinkage * ‖θ - reference‖²` to its loss, and
`ξ_shrinkage` more on the seasonal harmonics of `ξ`; `reference = (; p, κ, σ, ξ)` is shaped like
the result, and defaults to `θ0` and `p = 0`.
"""
function fit_rain_margins(R, z, n2t, θ0; T, a, b, maxiters, reference=nothing, shrinkage=0.0, ξ_shrinkage=0.0)
    K, D, n = size(θ0.κ)
    degree = n ÷ 2
    family = egpd_family(T, degree)
    design = PeriodicDesign(family.spec, 1:T)
    weights = [fill(float(shrinkage), 2n + 1); fill(shrinkage + ξ_shrinkage, n - 1)]   # [κ; σ; ξ], ξ's constant first
    ref = something(reference, merge((p=zeros(K, D, n),), θ0))
    state_idx = [findall(==(k), z) for k in 1:K]
    θ = (p=zeros(K, D, n), κ=zeros(K, D, n), σ=zeros(K, D, n), ξ=zeros(K, D, n))
    Threads.@threads for I in CartesianIndices((K, D))
        k, s = Tuple(I)
        wet = filter(i -> R[s, i] ≥ a, state_idx[k])
        r, t = R[s, wet], n2t[wet]
        θ.p[k, s, :] = fit_small_rain_probability(r, t, T, degree; b, reference=ref.p[k, s, :], shrinkage)
        above = r .> b
        u = fit_egpd(r[above] .- b, t[above], [θ0.κ[k, s, :]; θ0.σ[k, s, :]; θ0.ξ[k, s, :]], T;
            maxiters, family, design, reference=[ref.κ[k, s, :]; ref.σ[k, s, :]; ref.ξ[k, s, :]], shrinkage=weights)
        θ.κ[k, s, :], θ.σ[k, s, :], θ.ξ[k, s, :] = @views u[1:n], u[n+1:2n], u[2n+1:3n]
    end
    return θ
end
