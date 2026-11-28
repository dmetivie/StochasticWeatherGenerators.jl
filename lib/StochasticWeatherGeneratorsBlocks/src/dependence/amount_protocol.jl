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

Return `true` when `x` can be the `copula` of a [`Rain`](@ref) block, a dependence between the amounts of the stations.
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
    dependence_likelihood_kind(dep)

Return the likelihood kind that the dependence `dep` gives to its block; the default is `:conditional`.
"""
dependence_likelihood_kind(dep) = :conditional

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
    fit_amount_dependence(dep, ctx::FitContext, a::AmountFitData)

Return the fitted parameters of the dependence `dep` of the amounts.
"""
fit_amount_dependence(dep, ctx, a) = throw(ArgumentError(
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
