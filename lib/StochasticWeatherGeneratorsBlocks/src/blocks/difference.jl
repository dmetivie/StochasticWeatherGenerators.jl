# Difference: a variable defined as a parent minus a positive difference, such as TN = TX - ΔT with ΔT Gamma.

"""
    Difference(parent, marginal = Gamma; season = 1, coupling = :raw, coupling_season = 1, copula = nothing,
               additional_loss = nothing)

The block of a variable equal to its `parent` minus a positive difference with Gamma `marginal`, whose parameters have
trigonometric degree `season` (an Int or a NamedTuple `(α, θ)`).

The difference is coupled to the innovation of the parent by a seasonal correlation of degree `coupling_season`.
"""
struct Difference{F,S,P} <: AbstractBlock
    parent::Symbol
    marginal::Type{F}
    season::S
    coupling::Symbol
    coupling_season::Int
    copula::Nothing
    additional_loss::P
end

function Difference(parent::Symbol, marginal::Type = Gamma; season = 1, coupling = :raw, coupling_season = 1,
        copula = nothing, additional_loss = nothing)
    marginal === Gamma || not_available("Difference with the marginal $(nameof(marginal))")
    coupling === :innovation && not_available("Difference(coupling = :innovation)")
    coupling === :raw || throw(ArgumentError("coupling must be :raw, got $(repr(coupling))"))
    copula === nothing || not_available("Difference(copula = …)")
    season = _check_season(season, "Difference"; names = (:α, :θ))
    cs = _check_degree(coupling_season, "coupling_season of Difference")
    return Difference(parent, marginal, season, coupling, cs, nothing, additional_loss)
end

# the values and the standardized innovations of the parent are read
inputs(d::Difference) = (d.parent => :innovations,)
SWGC.likelihood_kind(::Difference) = :conditional
has_additional_loss(d::Difference) = d.additional_loss !== nothing

"""
    DifferenceParams

The fitted parameters of a [`Difference`](@ref) block.
"""
struct DifferenceParams{M}
    marginals::Vector{M}               # SmoothDistribution per station (K states)
    shape::Array{Float64,3}            # K×T×D caches (Gamma α, θ)
    scale::Array{Float64,3}
    u::Array{Float64,3}                # (2c+1)×K×D coupling coefficients
    ρ::Array{Float64,3}                # K×T×D cache
    loglik::Float64
    nobs::Int
    dof::Int
end

fit_block(::Difference, ctx::FitContext) = _not_implemented("fit_block(::Difference, …)", "B5")
simulate_block!(rng, out::BlockOutput, ::Difference, θ, ctx::BlockSimContext) =
    _not_implemented("simulate_block!(…, ::Difference, …)", "B5")
nparams(::Difference, θ) = _not_implemented("nparams(::Difference, …)", "B5")
