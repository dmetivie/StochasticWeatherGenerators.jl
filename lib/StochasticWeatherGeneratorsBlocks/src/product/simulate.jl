# Simulating a member: the regime path, then each block in dependency order, with conditioning on `given`.

function SWGC.simulate_member!(rng, buf, g::SWGC.FittedGenerator{<:AbstractProductClass}, ctx)
    _not_implemented("simulate_member!(…, ::FittedGenerator{<:AbstractProductClass}, …)", "B2")
end

"""
    simulate_noise(g, dates; past = nothing, given = (;), noise)

Simulate `g` over `dates` with the noise given per block, and return `(values, regimes)`; for tests.

Blocks absent from `noise` draw from `stream(0, 1, name)`.
"""
function simulate_noise(g, dates; past = nothing, given::NamedTuple = (;), noise::NamedTuple = (;))
    _not_implemented("simulate_noise", "B2")
end

"""
    simulate_block_noise(block, θ; dates, z, past = (;), parents = (;), noise, stations, calendar = Leap366())

Simulate one block with parameters `θ` and the given noise, and return its [`BlockOutput`](@ref); for tests.
"""
function simulate_block_noise(b::AbstractBlock, θ; dates, z, past::NamedTuple = (;), parents::NamedTuple = (;),
        noise = nothing, stations = nothing, calendar = SWGC.Leap366())
    _not_implemented("simulate_block_noise", "B3")
end
