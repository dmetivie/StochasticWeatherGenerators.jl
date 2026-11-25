# Occurrence: the wet/dry part of a Rain block, a seasonal Bernoulli chain of memory `memory` given the regimes.

"""
    Occurrence(; memory = 1, season = 1, from = :regimes, copula = nothing, counting = :calendar, additional_loss = nothing)

The occurrence part of a [`Rain`](@ref): wet days follow a Bernoulli chain on the previous `memory` days, with a
trigonometric seasonal curve of degree `season` or monthly tables (`Monthly()`).

`from = :regimes` reuses the regime emission when it covers these stations, `:data` always refits.
`copula` and `counting` apply to `Monthly()` tables only.
"""
struct Occurrence{S,C,P} <: AbstractPart
    memory::Int
    season::S
    from::Symbol
    copula::C
    counting::Symbol
    additional_loss::P
end

function Occurrence(; memory = 1, season = 1, from = :regimes, copula = nothing, counting = :calendar,
        additional_loss = nothing)
    (memory isa Integer && !(memory isa Bool) && memory >= 1) ||
        throw(ArgumentError("memory must be an integer of at least 1, got $(repr(memory))"))
    season = _check_season(season, "Occurrence"; monthly = true)
    from in (:regimes, :data) || throw(ArgumentError("from must be :regimes or :data, got $(repr(from))"))
    counting in (:calendar, :legacy) ||
        throw(ArgumentError("counting must be :calendar or :legacy, got $(repr(counting))"))
    if copula !== nothing
        copula isa MultisiteGaussian || throw(ArgumentError(
            "the occurrence copula must be a MultisiteGaussian or nothing, got a $(typeof(copula))"))
        (season isa Monthly && copula.by === :month && copula.estimator isa MomentMatching && isempty(copula.independent)) ||
            not_available("an Occurrence copula other than MultisiteGaussian(by = :month, estimator = MomentMatching()) " *
                          "with season = Monthly()")
    end
    season isa Monthly && additional_loss !== nothing && not_available("additional_loss with Monthly() tables")
    return Occurrence(Int(memory), season, from, copula, counting, additional_loss)
end

memory(o::Occurrence) = o.memory
has_additional_loss(o::Occurrence) = o.additional_loss !== nothing

"""
    OccurrenceParams

The fitted occurrence part of a [`Rain`](@ref): the wet probabilities `P`, their Gaussian thresholds and copula, and the
bookkeeping of the log-likelihood.
"""
struct OccurrenceParams{M}
    model::M                   # SmoothARPeriodicHMM (trig), the frozen/learned HMM (reuse), or nothing (Monthly)
    P::Array{Float64,4}        # trig: K×D×H×T = curve(model, :p); Monthly: K×D×H×12
    thresholds::Union{Nothing,Array{Float64,4}}   # quantile.(Normal(), P) when copula
    copula::Union{Nothing,GaussianDependenceParams}
    pwet::Vector{Float64}      # wet frequency per station
    reused::Bool
    delegate::Bool             # sample via SPSM (spatial emission)
    monthly::Bool
    loglik::Float64
    nobs::Int
    dof::Int
end

# fit and sampling of the occurrence part
_fit_occurrence(occ::Occurrence, ctx) = _not_implemented("fit of Occurrence", "B3")
_simulate_occurrence!(rng, out, occ::Occurrence, θ, ctx) = _not_implemented("simulation of Occurrence", "B3")
