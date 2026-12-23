"""
    StochasticWeatherGeneratorsWilks

The multisite rain generators of Wilks: `Wilks1998`, monthly Markov chains of rain occurrence at each station coupled
by a Gaussian dependence. It runs on the blocks of `StochasticWeatherGeneratorsBlocks`.
"""
module StochasticWeatherGeneratorsWilks

import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
using StochasticWeatherGeneratorsBlocks: Monthly, MultisiteGaussian, ProductGenerator, NoRegimes, Rain, Occurrence

export Wilks1998

"""
    Wilks1998(; order = 1, season = Monthly(), amount = nothing, dependence = MultisiteGaussian(by = :month))

The generator of Wilks (1998): a Markov chain of order `order` per station and month, with a Gaussian dependence
between stations.

`amount = Mixture(...)` adds wet-day amounts (independent between stations); `dependence = nothing` simulates the
stations independently. The default algorithm fits the dependence by `MomentMatching()`; `TwoStage(RR = (occurrence =
OccurrenceFit(counting = :legacy),))` counts the transitions as version 1 did.

`fit(Wilks1998(), data)` needs an `RR` column and simulates the occurrence as the variable `RO` (0.0 or 1.0), or `RR`
with an `amount`.
"""
struct Wilks1998{S,A,C} <: Blocks.AbstractProductClass
    order::Int
    season::S
    amount::A
    dependence::C

    function Wilks1998(order, season, amount, dependence)
        (order isa Integer && !(order isa Bool) && order >= 1) ||
            throw(ArgumentError("order must be an integer of at least 1, got $(repr(order))"))
        season isa Monthly || Blocks.not_available("Wilks1998 with season = $(repr(season))")
        (amount === nothing || amount isa Blocks.Mixture) ||
            throw(ArgumentError("amount must be a Mixture or nothing, got a $(typeof(amount))"))
        if dependence !== nothing
            dependence isa MultisiteGaussian || throw(ArgumentError(
                "dependence must be a MultisiteGaussian or nothing, got a $(typeof(dependence))"))
            (dependence.by === :month && isempty(dependence.independent)) || throw(ArgumentError(
                "the Wilks1998 dependence must be MultisiteGaussian(by = :month), got $(repr(dependence))"))
        end
        return new{typeof(season),typeof(amount),typeof(dependence)}(Int(order), season, amount, dependence)
    end
end

Wilks1998(; order = 1, season = Monthly(), amount = nothing, dependence = MultisiteGaussian(by = :month)) =
    Wilks1998(order, season, amount, dependence)

Blocks.product(w::Wilks1998) = ProductGenerator(NoRegimes();
    RR = Rain(occurrence = Occurrence(memory = w.order, season = w.season, dependence = w.dependence), amount = w.amount,
        dependence = nothing))

SWGC.requested_variables(::Wilks1998) = [:RR]
Blocks.reports_likelihood(::Wilks1998) = false

Base.:(==)(a::Wilks1998, b::Wilks1998) = all(getfield(a, i) == getfield(b, i) for i in 1:fieldcount(Wilks1998))
Base.hash(a::Wilks1998, h::UInt) =
    foldl((h, i) -> hash(getfield(a, i), h), 1:fieldcount(Wilks1998); init = hash(:Wilks1998, h))

function Base.show(io::IO, w::Wilks1998)
    d = Wilks1998()
    shown = [f for f in fieldnames(Wilks1998) if getfield(w, f) != getfield(d, f)]
    print(io, "Wilks1998(")
    for (i, f) in enumerate(shown)
        i > 1 && print(io, ", ")
        print(io, f, " = ")
        show(io, getfield(w, f))
    end
    print(io, ")")
end

function __init__()
    SWGC.register_type(Wilks1998)
end

end
