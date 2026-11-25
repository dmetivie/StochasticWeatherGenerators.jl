# Simulating the regime path and decoding it from data.

"""
    simulate_regimes!(rng, z, R::FittedRegimes, ctx::SimContext)

Fill the regime path `z` of the steps of `ctx` from the transition matrices of `R` and return `z`.
"""
function simulate_regimes!(rng, z::AbstractVector{<:Integer}, R, ctx)
    _not_implemented("simulate_regimes!", "B2")
end
