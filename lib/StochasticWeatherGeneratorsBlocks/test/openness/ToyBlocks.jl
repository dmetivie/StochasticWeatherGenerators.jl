# A third-party block and class written against the public API only (proof of openness).
module ToyBlocks

import StochasticWeatherGeneratorsBlocks as B
import StochasticWeatherGeneratorsCore as SWGC

"""
Analog resampler: each simulated day copies a training day drawn at random among those of the same regime.
"""
struct RegimeAnalog <: B.AbstractBlock end

struct AnalogParams
    name::Symbol
    X::Matrix{Float64}           # D×N training values
    days::Vector{Vector{Int}}    # training days of each regime
end

B.memory(::RegimeAnalog) = 0
B.scope(::RegimeAnalog) = B.StateScope()

function B.fit_block(::RegimeAnalog, ctx::B.FitContext)
    z = B.hard_regimes(ctx)
    X = B.observations(ctx, ctx.name)
    return AnalogParams(ctx.name, X, [findall(==(k), z) for k in 1:ctx.K])
end

function B.simulate_block!(rng, out::B.BlockOutput, ::RegimeAnalog, θ::AnalogParams, ctx::B.BlockSimContext)
    Y = out.values[θ.name]
    for n in axes(Y, 2)
        days = θ.days[ctx.z[n]]
        Y[:, n] = θ.X[:, days[rand(rng, eachindex(days))]]
    end
    return out
end

B.nparams(::RegimeAnalog, θ) = 0

struct ToyClass <: B.AbstractProductClass end
B.product(::ToyClass) = B.ProductGenerator(B.NoRegimes(); TX = RegimeAnalog())

function __init__()
    SWGC.register_type(RegimeAnalog)
    SWGC.register_type(AnalogParams)
    SWGC.register_type(ToyClass)
end

end
