# Rain: occurrence and amounts of precipitation given the regimes, with a Gaussian copula between stations for the amounts.

"""
    Rain(; occurrence = Occurrence(), amount = Mixture(Exponential, 2), copula = MultisiteGaussian(...))

The block of a rain variable: wet/dry [`Occurrence`](@ref), wet-day amounts from a [`Mixture`](@ref) and a multisite
Gaussian `copula` on the amounts.

With `amount = nothing` the block simulates the occurrence only, as the variable `:RO`, and `copula` is not used.
"""
struct Rain{O<:Occurrence,A,C} <: AbstractBlock
    occurrence::O
    amount::A     # Union{Nothing,Mixture}
    copula::C     # Union{Nothing,MultisiteGaussian}
end

function Rain(; occurrence = Occurrence(), amount = Mixture(Exponential, 2),
        copula = MultisiteGaussian(by = :regime, estimator = PairwiseRank(), independent = :last))
    occurrence isa Occurrence || throw(ArgumentError("occurrence must be an Occurrence, got a $(typeof(occurrence))"))
    (amount === nothing || amount isa Mixture) ||
        throw(ArgumentError("amount must be a Mixture or nothing, got a $(typeof(amount))"))
    if copula !== nothing
        copula isa MultisiteGaussian ||
            throw(ArgumentError("copula must be a MultisiteGaussian or nothing, got a $(typeof(copula))"))
        copula.estimator === nothing || copula.estimator isa PairwiseRank ||
            not_available("a Rain copula with the estimator $(nameof(typeof(copula.estimator)))")
    end
    return Rain(occurrence, amount, copula)
end

outputs(r::Rain, name::Symbol) = r.amount === nothing ? (:RO,) : (name,)
memory(r::Rain) = r.occurrence.memory
SWGC.likelihood_kind(::Rain) = :conditional
derived_quantities(::Rain) = (:occurrence, :pdry)   # :pdry is reserved
has_additional_loss(r::Rain) =
    has_additional_loss(r.occurrence) || (r.amount !== nothing && has_additional_loss(r.amount))

"""
    RainParams

The fitted parameters of a [`Rain`](@ref) block.
"""
struct RainParams{A}
    occurrence::OccurrenceParams
    amounts::A                 # Matrix{SmoothSeasonalMixture} D×K, or nothing
    expmix::Union{Nothing,NTuple{2,Array{Float64,4}}}   # (weights C×T×K×D, scales C×T×K×D) for exponential mixtures
    mixtures::Union{Nothing,Array{MixtureModel,3}}      # K×T×D, heterogeneous only
    copula::Union{Nothing,GaussianDependenceParams}
    amount_loglik::Float64
    amount_nobs::Int
    amount_dof::Int
end

fit_block(::Rain, ctx::FitContext) = _not_implemented("fit_block(::Rain, …)", "B3")
simulate_block!(rng, out::BlockOutput, ::Rain, θ, ctx::BlockSimContext) =
    _not_implemented("simulate_block!(…, ::Rain, …)", "B3")
nparams(::Rain, θ) = _not_implemented("nparams(::Rain, …)", "B3")
