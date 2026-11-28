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

# `pit` is defined for the amounts of a Rain block in `amounts/pit.jl` and `product/readouts.jl`; anything else is reserved
function pit end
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

# ---------------------------------------------------------------- solvers that are not saved

"""
    Unsaved(code)

Stand for a solver or an automatic-differentiation backend that was not saved with a generator, written `code`.

A generator that holds one simulates as usual, and refitting it throws until the solver is passed again.
"""
struct Unsaved
    code::String
end

Base.show(io::IO, u::Unsaved) = print(io, "Unsaved(", repr(u.code), ")")
Base.:(==)(a::Unsaved, b::Unsaved) = a.code == b.code
Base.hash(a::Unsaved, h::UInt) = hash(a.code, hash(:Unsaved, h))

# whether `s` is the default instance of its type, as `NelderMead()`
_default_instance(s) = try
    repr(s) == repr(Base.typename(typeof(s)).wrapper())
catch
    false
end

# the call that stands for solver `s`: `Name()` for a default instance, else `Name(…)`
function _solver_code(s)
    s isa Unsaved && return s.code
    name = string(nameof(typeof(s)))
    return _default_instance(s) ? name * "()" : name * "(…)"
end

"""
    encode_solver(x)

Return the plain form of a solver or an automatic-differentiation backend `x`: a placeholder that only names it.
"""
encode_solver(x) = x === nothing ? nothing : (unsaved = _solver_code(x),)

# solvers have no `==` that sees through their line search: they are compared by type and printed form
_same_solver(a, b) = a === b || (a !== nothing && b !== nothing && typeof(a) === typeof(b) && repr(a) == repr(b))

# the solver `s` of a part, or the error of a solver that was not saved
function _check_saved_solver(s, what)
    s isa Unsaved && throw(ArgumentError(
        "the solver of $what was not saved with the generator ($(s.code)); pass it again, e.g. `Seasonal(…; solver = $(s.code))`"))
    return s
end
