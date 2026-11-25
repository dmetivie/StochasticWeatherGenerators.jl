# Reserved slots: what a later version fills in, and the small tools shared by the blocks.

"""
    not_available(what)

Throw the `ArgumentError` for a feature that this version does not provide.
"""
not_available(what) = throw(ArgumentError("$what is not available in this version of StochasticWeatherGeneratorsBlocks"))

_not_implemented(what, step) = error("$what is not implemented yet (Blocks $step)")

# keys a block may declare in `capabilities`
const CAPABILITY_KEYS = (:logdensities, :sequential_only, :approximate_conditional, :handles_missing)

"""
    LatentAR1()

Reserved: an AR(1) on a latent Gaussian scale; the constructor raises "not available".
"""
struct LatentAR1
    LatentAR1(args...; kw...) = not_available("LatentAR1")
end

"""
    FactorCache(factors)

Read-only factors `F` with `F Fᵀ = C` of the correlation matrices `C` of a dependence structure, one per group.
"""
struct FactorCache
    factors::Vector{Matrix{Float64}}
end

"""
    factor(cache, g)
    factor(params, g)

Return the factor of group `g`.
"""
factor(c::FactorCache, g::Integer) = c.factors[g]

"""
    latent_past(block, past)

Reserved: the latent state a block derives from the observed `past`; the default returns `nothing`.
"""
function latent_past end

"""
    marginal(fb::FittedBlock, s, k, t)

Return the univariate marginal law of block `fb` at station index `s`, regime `k` and period index `t`.
"""
function marginal end

"""
    pit(args...)

Reserved: the probability integral transform of observations under a fitted block.
"""
pit(args...; kw...) = not_available("pit")

# ---------------------------------------------------------------- distribution families

const FAMILIES = Dict{String,Type}("Normal" => Normal, "Gamma" => Gamma, "Exponential" => Exponential,
    "Weibull" => Weibull, "LogNormal" => LogNormal)
const FAMILIES_LOCK = ReentrantLock()

"""
    register_family(D::Type; tag = string(nameof(D)))

Allow the distribution family `D` to be saved with a generator under `tag`, and return the tag.
"""
function register_family(D::Type; tag::AbstractString = string(nameof(D)))
    lock(FAMILIES_LOCK) do
        FAMILIES[String(tag)] = D
    end
    return String(tag)
end

function _family_tag(D::Type)
    lock(FAMILIES_LOCK) do
        for (tag, F) in FAMILIES
            F === D && return tag
        end
        return nothing
    end
end

function _family(tag::AbstractString)
    F = lock(() -> get(FAMILIES, String(tag), nothing), FAMILIES_LOCK)
    F === nothing && throw(ArgumentError(
        "unknown distribution family $(repr(tag)) in the generator file; register it with `register_family`"))
    return F
end
