# The amount-dependence protocol: how a dependence between the stations enters the amounts of a Rain block.

"""
    AmountFitData

What a dependence of the amounts sees when it fits: the amounts `RR` (D×N), the wet days `wet`, the `days` of the fit
within the window, the dry probabilities `pdry` (NaN outside `days`), the regime path `z`, the period indices `n2t`,
the numbers of regimes `K` and of periods `T`, the `amount` part with its fitted parameters `θamount`, and the `caches`
of the amount laws `(laws, expmix, mixtures)`.
"""
struct AmountFitData{A,C}
    RR::Matrix{Float64}
    wet::BitMatrix
    days::UnitRange{Int}
    pdry::Matrix{Float64}
    z::Vector{Int}
    n2t::Vector{Int}
    K::Int
    T::Int
    amount::Any
    θamount::A
    caches::C
end

"""
    AmountSimData

What a dependence of the amounts sees when it simulates: the occurrence `O` (D×(M+L), the lags first), the memory `M`,
the dry probabilities `pdry` (or `nothing`), the regime path `z`, the period indices `n2t` and the `noise` given to the
amounts.
"""
struct AmountSimData
    O::Matrix{Bool}
    M::Int
    pdry::Union{Nothing,Matrix{Float64}}
    z::Vector{Int}
    n2t::Vector{Int}
    noise::Any
end

"""
    amount_dependence(x)

Return `true` when `x` can be the `dependence` of a [`Rain`](@ref) block, a dependence between the amounts of the stations.
"""
amount_dependence(x) = false
amount_dependence(::MultisiteGaussian) = true

"""
    needs_pdry(dep)

Return `true` when the dependence `dep` of the amounts reads the dry probabilities `pdry` of the occurrence.
"""
needs_pdry(dep) = false

"""
    check_amount_dependence(dep, rain, data)

Throw an `ArgumentError` when the dependence `dep` cannot be fitted in the block `rain` on `data`.
"""
check_amount_dependence(dep, rain, data) = nothing

"""
    dependence_objective(dep)

Return the objective of the log-likelihood that the dependence `dep` gives to its block: `:composite` makes the
block likelihood composite; the default is `:conditional`.
"""
dependence_objective(dep) = :conditional

"""
    dependence_capabilities(dep)

Return the capabilities that the dependence `dep` adds to its block, a NamedTuple of the keys of `capabilities`.
"""
dependence_capabilities(dep) = (;)

"""
    dependence_correlation(θ; lag = 0, kw...)

Return the D×D correlation between the stations of the fitted dependence `θ` at time `lag`.
"""
dependence_correlation(θ; kw...) = not_available("the correlation of $(nameof(typeof(θ)))")

"""
    fit_amount_dependence(dep, estimator, ctx::FitContext, a::AmountFitData)

Return the parameters of the dependence `dep` of the amounts fitted by `estimator`, its
[`default_estimator`](@ref) unless the algorithm gives another one.
"""
fit_amount_dependence(dep, est, ctx, a) = throw(ArgumentError(
    "no `fit_amount_dependence` method for the dependence $(nameof(typeof(dep)))"))

"""
    simulate_amount_levels!(rng, U, dep, θdep, s::AmountSimData)

Fill `U` (D×L) with the level in `(0, 1)` of the amount at each wet site, and `NaN` at dry sites.
"""
simulate_amount_levels!(rng, U, dep, θdep, s) = throw(ArgumentError(
    "no `simulate_amount_levels!` method for the dependence $(nameof(typeof(dep)))"))

"""
    fit_solver(ctx::FitContext)

Return the solver of the fit in `ctx`.
"""
fit_solver(ctx::FitContext) = _solver(ctx)

# ---------------------------------------------------------------- the Gaussian dependence and independent amounts

function fit_amount_dependence(dep::MultisiteGaussian, est::PairwiseRank, ctx::FitContext, a::AmountFitData)
    groups = _dependence_groups(dep.by, a.z, a.n2t, a.K)
    return _gaussian_params(dep, fit_dependence(dep, est, a.RR, a.RR .> 0, groups; rng = ctx.rng), a.K)
end

# the levels `cdf(Normal(), x)` of the wet sites of each day with a wet site, `x` given by `draw_x!(x, n)` or by the noise
_normal_levels!(draw_x!, U::AbstractMatrix{Float64}, s::AmountSimData) = _normal_levels!(draw_x!, U, s.O, s.M, s.noise)

# the same on the occurrence `O` and the `noise`, a function of them so that it is compiled for their types
function _normal_levels!(draw_x!, U::AbstractMatrix{Float64}, O::Matrix{Bool}, M::Int, noise)
    D, L = size(U)
    x = zeros(D)
    for n in 1:L
        any(view(O, :, M + n)) || continue
        noise isa AbstractMatrix ? copyto!(x, view(noise, :, n)) : draw_x!(x, n)
        for i in 1:D
            O[i, M+n] && (U[i, n] = cdf(Normal(), x[i]))
        end
    end
    return U
end

# a random number generator given as the noise of the amounts replaces the one of the block
_noise_rng(rng, s::AmountSimData) = s.noise isa AbstractRNG ? s.noise : rng

function simulate_amount_levels!(rng::AbstractRNG, U::AbstractMatrix{Float64}, ::Nothing, θ, s::AmountSimData)
    return _independent_levels!(_noise_rng(rng, s), U, s)
end

_independent_levels!(r, U, s) = _normal_levels!((x, n) -> randn!(r, x), U, s)

function simulate_amount_levels!(rng::AbstractRNG, U::AbstractMatrix{Float64}, ::MultisiteGaussian,
        θ::GaussianDependenceParams, s::AmountSimData)
    return _gaussian_levels!(_noise_rng(rng, s), U, θ, s)
end

function _gaussian_levels!(r, U, θ, s)
    buf = zeros(size(U, 1))
    return _normal_levels!((x, n) -> _draw!(r, x, buf, θ, group_index(θ, s.z[n], s.n2t[n])), U, s)
end
