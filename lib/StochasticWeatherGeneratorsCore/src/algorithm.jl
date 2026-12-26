# Fitting algorithms: what `fit(gen, data, alg)` passes to the class, and the chain of estimation stages.

"""
    AbstractFitAlgorithm

Supertype of the fitting algorithms, the third argument of [`fit`](@ref).

Experimental: may change in minor releases.
"""
abstract type AbstractFitAlgorithm end

"""
    default_algorithm(gen)

Return the algorithm that `fit(gen, data)` uses.

Experimental: may change in minor releases.
"""
default_algorithm(gen::AbstractGenerator) = throw(ArgumentError(
    "$(_classname(gen)) does not define `default_algorithm`; pass the algorithm: `fit(gen, data, alg)`"))

"""
    resolve_algorithm(gen, alg, data::WeatherData)

Return `alg` checked against the resolved class `gen`, with its defaults filled in; the default returns `alg`.

Experimental: may change in minor releases.
"""
resolve_algorithm(gen::AbstractGenerator, alg, data) = alg

"""
    Chain(stages...)

The estimation stages of one part of a model, run in turn, each one starting from the result of the previous one.
"""
struct Chain{S<:Tuple}
    stages::S
    function Chain(stages...)
        isempty(stages) && throw(ArgumentError("a Chain needs at least one stage"))
        any(s -> s isa Chain, stages) && throw(ArgumentError("a Chain holds stages, not another Chain"))
        return new{typeof(stages)}(stages)
    end
end

"""
    stages(est)

Return the stages of `est`: those of a [`Chain`](@ref), or `(est,)`.
"""
stages(c::Chain) = c.stages
stages(est) = (est,)

Base.:(==)(a::Chain, b::Chain) = a.stages == b.stages
Base.hash(c::Chain, h::UInt) = hash(c.stages, hash(:Chain, h))

function Base.show(io::IO, c::Chain)
    print(io, "Chain(")
    for (i, s) in enumerate(c.stages)
        i > 1 && print(io, ", ")
        show(io, s)
    end
    print(io, ")")
end

to_plain(c::Chain) = to_plain(c, (stages = c.stages,))
from_plain(::Type{Chain}, fields::NamedTuple, ::VersionNumber) = Chain(fields.stages...)
