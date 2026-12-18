# Equality, hashing and printing of the specs and the fitted field: the printed form is runnable Julia with the keywords that
# differ from the defaults.

# solvers have no `==` that sees through their line search: they are compared by type and printed form
_same_solver(a, b) = a === b || (a !== nothing && b !== nothing && typeof(a) === typeof(b) && repr(a) == repr(b))

const _ESTIMATOR_FIELDS = fieldnames(PairwiseCensored)
const _FIELD_FIELDS = fieldnames(ConditionalField)
const _PARAMS_FIELDS = (:structure, :distances, :lag, :loglik, :converged, :iterations, :npairs, :start)
const _MGM_FIELDS = fieldnames(MultivariateGneitingMatern)

function _same_fields(a, b, fields)
    for f in fields
        x, y = getfield(a, f), getfield(b, f)
        same = f in (:solver, :adtype) ? _same_solver(x, y) : _same_value(x, y)
        same || return false
    end
    return true
end

# equal, with NaN equal to NaN
_same_value(x, y) = x == y || (x isa Number && y isa Number && isequal(x, y))
_same_value(x::AbstractArray{<:Number}, y::AbstractArray{<:Number}) =
    size(x) == size(y) && all(((a, b),) -> _same_value(a, b), zip(x, y))

function _hash_fields(a, fields, h::UInt)
    h = hash(nameof(typeof(a)), h)
    for f in fields
        x = getfield(a, f)
        h = f in (:solver, :adtype) ? hash(x === nothing ? nothing : repr(x), h) : hash(_hash_value(x), h)
    end
    return h
end

# -0.0 == 0.0 but their hashes differ: the values are hashed with the sign of their zeros dropped
_hash_value(x::AbstractFloat) = x + zero(x)
_hash_value(x::AbstractArray{<:AbstractFloat}) = x .+ zero(eltype(x))
_hash_value(x::NamedTuple) = map(_hash_value, x)
_hash_value(x) = x

Base.:(==)(a::PairwiseCensored, b::PairwiseCensored) = _same_fields(a, b, _ESTIMATOR_FIELDS)
Base.hash(a::PairwiseCensored, h::UInt) = _hash_fields(a, _ESTIMATOR_FIELDS, h)
Base.:(==)(a::ConditionalField, b::ConditionalField) = _same_fields(a, b, _FIELD_FIELDS)
Base.hash(a::ConditionalField, h::UInt) = _hash_fields(a, _FIELD_FIELDS, h)
Base.:(==)(a::ConditionalFieldParams, b::ConditionalFieldParams) = _same_fields(a, b, _PARAMS_FIELDS)
Base.hash(a::ConditionalFieldParams, h::UInt) = _hash_fields(a, _PARAMS_FIELDS, h)
Base.:(==)(a::MultivariateGneitingMatern, b::MultivariateGneitingMatern) = _same_fields(a, b, _MGM_FIELDS)
Base.hash(a::MultivariateGneitingMatern, h::UInt) = _hash_fields(a, _MGM_FIELDS, h)

# whether `s` is the default instance of its type, as `LBFGS()`
_default_instance(s) = try
    repr(s) == repr(Base.typename(typeof(s)).wrapper())
catch
    false
end

# a solver as `Name()` when it is the default instance of its type, else as a comment that stands for `nothing`
function _show_solver(io::IO, s)
    s === nothing && return print(io, "nothing")
    s isa Blocks.Unsaved && return show(io, s)
    return _default_instance(s) ? print(io, nameof(typeof(s)), "()") :
           print(io, "#= ", nameof(typeof(s)), "(…) =# nothing")
end

# the keywords of `x` that differ from the default instance `d`, as `name = value`
function _changed_keywords(io::IO, x, d, fields)
    first = true
    for f in fields
        _same_fields_one(getfield(x, f), getfield(d, f), f) && continue
        first || print(io, ", ")
        first = false
        print(io, f, " = ")
        f in (:solver, :adtype) ? _show_solver(io, getfield(x, f)) : show(io, getfield(x, f))
    end
    return first
end
_same_fields_one(x, y, f) = f in (:solver, :adtype) ? _same_solver(x, y) : x == y

function Base.show(io::IO, e::PairwiseCensored)
    print(io, "PairwiseCensored(")
    _changed_keywords(io, e, PairwiseCensored(), _ESTIMATOR_FIELDS)
    print(io, ")")
end

function Base.show(io::IO, c::ConditionalField)
    print(io, "ConditionalField(")
    c.structure isa Type ? print(io, nameof(c.structure)) : show(io, c.structure)
    d = ConditionalField(c.structure)
    fields = [f for f in _FIELD_FIELDS if f ∉ (:structure, :estimator)]
    push!(fields, :estimator)   # the longest keyword last
    changed = [f for f in fields if !_same_fields_one(getfield(c, f), getfield(d, f), f)]
    isempty(changed) || print(io, "; ")
    for (i, f) in enumerate(changed)
        i > 1 && print(io, ", ")
        print(io, f, " = ")
        show(io, getfield(c, f))
    end
    print(io, ")")
end

Base.show(io::IO, ::ForwardSampler) = print(io, "ForwardSampler()")
Base.show(io::IO, s::GibbsSampler) = print(io, "GibbsSampler(", s == GibbsSampler() ? "" : "sweeps = $(s.sweeps)", ")")

# the parameters of the covariance in the order of `GneitingMatern`
function Base.show(io::IO, m::GneitingMatern)
    print(io, "GneitingMatern(", join(repr.((m.σ², m.c, m.a, m.α, m.β, m.δ, m.ν)), ", "), ")")
end
function Base.show(io::IO, ::MIME"text/plain", m::GneitingMatern)
    print(io, "GneitingMatern(", join((round(x; sigdigits=5) for x in (m.σ², m.c, m.a, m.α, m.β, m.δ, m.ν)), ", "), ")")
end

function Base.show(io::IO, ::MIME"text/plain", θ::ConditionalFieldParams)
    m = θ.structure
    println(io, "ConditionalFieldParams: Gneiting-Matern field, lag ", θ.lag, " days")
    println(io, "  c = ", round(m.c; sigdigits=5), " km, a = ", round(m.a; sigdigits=5), " days")
    println(io, "  α = ", round(m.α; sigdigits=5), ", β = ", round(m.β; sigdigits=5), ", δ = ", round(m.δ; sigdigits=5),
        ", ν = ", round(m.ν; sigdigits=5))
    print(io, "  composite loglikelihood ", round(θ.loglik; sigdigits=8), " on ", θ.npairs[1], " pairs at lag 0 and ",
        θ.npairs[2], " at the other lags")
end

function Base.show(io::IO, θ::ConditionalFieldParams)
    print(io, "ConditionalFieldParams(", θ.structure, ", lag = ", θ.lag, ")")
end


# the pair designs, with the keywords that differ from the defaults
Base.show(io::IO, p::AllPairs) = print(io, "AllPairs(", p == AllPairs() ? "" : "maxdist = $(repr(p.maxdist))", ")")
function Base.show(io::IO, p::SampledPairs)
    d = SampledPairs()
    changed = [string(f, " = ", repr(getfield(p, f))) for f in fieldnames(SampledPairs) if getfield(p, f) != getfield(d, f)]
    print(io, "SampledPairs(", join(changed, ", "), ")")
end

# the parameters of the covariance, with five digits
function Base.show(io::IO, ::MIME"text/plain", m::MultivariateGneitingMatern)
    r(x) = round(x; sigdigits=5)
    p = nvariables(m)
    println(io, "MultivariateGneitingMatern of ", p, p == 1 ? " variable" : " variables")
    println(io, "  ", join((string(n, " = ", r(getfield(m, n))) for n in _TEMPORAL_NAMES), ", "))
    println(io, "  ", join((string(n, " = ", r.(getfield(m, n))) for n in _VARIABLE_NAMES), ", "))
    print(io, "  R¹ = ", r.(m.R¹), ", R² = ", r.(m.R²))
end

Base.:(==)(a::SeasonalFieldParams, b::SeasonalFieldParams) = _same_fields(a, b, _SEASONAL_FIELDS)
Base.hash(a::SeasonalFieldParams, h::UInt) = _hash_fields(a, _SEASONAL_FIELDS, h)

function Base.show(io::IO, θ::SeasonalFieldParams)
    print(io, "SeasonalFieldParams(season = ", θ.season, ", by = ", repr(θ.by), ", groups = ", size(θ.β, 2), ", lag = ",
        θ.lag, ")")
end

# the range of each parameter over the year, per group
function Base.show(io::IO, ::MIME"text/plain", θ::SeasonalFieldParams)
    G = size(θ.β, 2)
    println(io, "SeasonalFieldParams: Gneiting-Matern field, lag ", θ.lag, " days, ",
        θ.by === :regime ? "per regime ($G)" : "pooled over the regimes", ", ",
        θ.season == 0 ? "constant over the year" : "seasonal of degree $(θ.season)")
    r(x) = round(x; sigdigits=4)
    for g in 1:G
        values = [getfield(θ.structures[g, t], n) for t in 1:366, n in _GM_NAMES]
        ranges = map(eachindex(_GM_NAMES)) do j
            lo, hi = extrema(view(values, :, j))
            string(_GM_NAMES[j], " = ", lo == hi ? r(lo) : "$(r(lo))…$(r(hi))")
        end
        println(io, "  ", θ.by === :regime ? "regime $g" : "all days", ": ", join(ranges, ", "))
        println(io, "    ", θ.days[g], " days, composite loglikelihood ", round(θ.loglik[g]; sigdigits=8))
    end
    print(io, "  ", θ.npairs[1], " pairs at lag 0 and ", θ.npairs[2], " at the other lags")
end
