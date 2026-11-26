"""
    StochasticWeatherGeneratorsWGEN

The WGEN rain-occurrence generator: monthly Markov chains of order `order` at each station, coupled by a Gaussian
copula whose monthly correlation matrices are fitted by moment matching. It runs on the blocks of
`StochasticWeatherGeneratorsBlocks`.
"""
module StochasticWeatherGeneratorsWGEN

import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
using StochasticWeatherGeneratorsBlocks: Monthly, MultisiteGaussian, MomentMatching, ProductGenerator, NoRegimes, Rain,
    Occurrence

export WGEN

"""
    WGEN(; order = 1, season = Monthly(), amount = nothing, copula = MultisiteGaussian(by = :month, estimator = MomentMatching()),
         counting = :calendar)

The WGEN generator class: a Markov chain of order `order` per station and month, with a Gaussian copula between stations.

`amount = Mixture(...)` adds wet-day amounts (independent between stations); `copula = nothing` simulates the stations
independently. `counting = :legacy` reproduces the legacy transition counts, which treat the days of a month as one
sequence across years.

`fit(data, WGEN())` needs an `RR` column and simulates the occurrence as the variable `RO` (0.0 or 1.0), or `RR` with an `amount`.
"""
struct WGEN{S,A,C} <: Blocks.AbstractProductClass
    order::Int
    season::S
    amount::A
    copula::C
    counting::Symbol

    function WGEN(order, season, amount, copula, counting)
        (order isa Integer && !(order isa Bool) && order >= 1) ||
            throw(ArgumentError("order must be an integer of at least 1, got $(repr(order))"))
        season isa Monthly || Blocks.not_available("WGEN with season = $(repr(season))")
        (amount === nothing || amount isa Blocks.Mixture) ||
            throw(ArgumentError("amount must be a Mixture or nothing, got a $(typeof(amount))"))
        if copula !== nothing
            copula isa MultisiteGaussian || throw(ArgumentError(
                "copula must be a MultisiteGaussian or nothing, got a $(typeof(copula))"))
            (copula.by === :month && copula.estimator isa MomentMatching && isempty(copula.independent)) ||
                throw(ArgumentError("the WGEN copula must be MultisiteGaussian(by = :month, estimator = MomentMatching(…)), " *
                                    "got $(repr(copula))"))
        end
        counting in (:calendar, :legacy) ||
            throw(ArgumentError("counting must be :calendar or :legacy, got $(repr(counting))"))
        return new{typeof(season),typeof(amount),typeof(copula)}(Int(order), season, amount, copula, counting)
    end
end

function WGEN(; order = 1, season = Monthly(), amount = nothing,
        copula = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 2000)), counting = :calendar)
    return WGEN(order, season, amount, copula, counting)
end

Blocks.product(w::WGEN) = ProductGenerator(NoRegimes();
    RR = Rain(occurrence = Occurrence(memory = w.order, season = w.season, from = :data, copula = w.copula,
                  counting = w.counting),
        amount = w.amount, copula = nothing))

SWGC.requested_variables(::WGEN) = [:RR]
SWGC.likelihood_kind(::Type{<:WGEN}) = :none
SWGC.likelihood_kind(::WGEN) = :none

Base.:(==)(a::WGEN, b::WGEN) = all(getfield(a, i) == getfield(b, i) for i in 1:fieldcount(WGEN))
Base.hash(a::WGEN, h::UInt) = foldl((h, i) -> hash(getfield(a, i), h), 1:fieldcount(WGEN); init = hash(:WGEN, h))

function Base.show(io::IO, w::WGEN)
    d = WGEN()
    shown = [f for f in fieldnames(WGEN) if getfield(w, f) != getfield(d, f)]
    print(io, "WGEN(")
    for (i, f) in enumerate(shown)
        i > 1 && print(io, ", ")
        print(io, f, " = ")
        show(io, getfield(w, f))
    end
    print(io, ")")
end

function __init__()
    SWGC.register_type(WGEN)
end

end
