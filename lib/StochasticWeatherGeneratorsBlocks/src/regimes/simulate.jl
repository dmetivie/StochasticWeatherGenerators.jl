# Simulating the regime path.

# one draw from the probability vector `p`: a single `rand(rng)` and the inverse CDF
function _draw(rng::AbstractRNG, p::AbstractVector{<:Real})
    u = rand(rng)
    c = zero(eltype(p))
    for k in eachindex(p)
        c += p[k]
        u <= c && return k
    end
    return lastindex(p)
end

"""
    simulate_regimes!(rng, z, R::FittedRegimes, ctx::SimContext)

Fill the regime path `z` of the steps of `ctx` from the transition matrices of `R` and return `z`.

The first regime is drawn from the climatological frequency of the regimes at the first period index.
"""
function simulate_regimes!(rng::AbstractRNG, z::AbstractVector{<:Integer}, R, ctx)
    K, L = R.K, length(z)
    if K == 1
        fill!(z, 1)
        return z
    end
    t = SWGC.period_indices(ctx)
    z[1] = _draw(rng, view(R.clim, :, t[1]))
    for n in 2:L
        z[n] = _draw(rng, view(R.A, z[n-1], :, t[n-1]))
    end
    return z
end
