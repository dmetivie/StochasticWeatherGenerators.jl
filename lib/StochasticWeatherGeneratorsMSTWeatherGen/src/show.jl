# Printing: the spec types print runnable Julia with the keywords that differ from the defaults; ==, hash.

const _SPECS = Union{Empirical,Parametric,ZeroInflated,Window,LabelPath,MSTWeatherGen,WeatherTypes}

function Base.:(==)(a::_SPECS, b::_SPECS)
    Base.typename(typeof(a)) === Base.typename(typeof(b)) || return false
    return all(i -> getfield(a, i) == getfield(b, i), 1:fieldcount(typeof(a)))
end

function Base.hash(a::_SPECS, h::UInt)
    h = hash(nameof(typeof(a)), h)
    for i in 1:fieldcount(typeof(a))
        h = hash(getfield(a, i), h)
    end
    return h
end

# ---------------------------------------------------------------- printing helpers

_show_value(io::IO, v) = show(io, v)
_show_value(io::IO, T::Type) = print(io, nameof(T))
function _show_value(io::IO, nt::NamedTuple)
    print(io, "(")
    for (i, (k, v)) in enumerate(pairs(nt))
        i > 1 && print(io, ", ")
        print(io, k, " = ")
        _show_value(io, v)
    end
    print(io, length(nt) == 1 ? ",)" : ")")
end
# a path cannot be printed as code: a comment that stands for `nothing`
_show_value(io::IO, p::LabelPath) = print(io, "#= labels 1:", maximum(p.z), " on ", length(p.z), " days, ",
    first(p.dates), " … ", last(p.dates), " =# nothing")

function _show_call(io::IO, name, args, kws)
    print(io, name, "(")
    for (i, a) in enumerate(args)
        i > 1 && print(io, ", ")
        _show_value(io, a)
    end
    if !isempty(kws)
        isempty(args) || print(io, "; ")
        for (i, (k, v)) in enumerate(kws)
            i > 1 && print(io, ", ")
            print(io, k, " = ")
            _show_value(io, v)
        end
    end
    print(io, ")")
end

# ---------------------------------------------------------------- spec types

Base.show(io::IO, x::Empirical) =
    _show_call(io, "Empirical", (), x.standardize === nothing ? () : (:standardize => x.standardize,))

function Base.show(io::IO, x::Parametric)
    kws = Pair{Symbol,Any}[]
    x.season === nothing || push!(kws, :season => x.season)
    _show_call(io, "Parametric", (x.family,), kws)
end

function Base.show(io::IO, x::ZeroInflated)
    kws = Pair{Symbol,Any}[]
    x.lower == 0 || push!(kws, :lower => x.lower)
    x.season === nothing || push!(kws, :season => x.season)
    x.pool == NearestSites() || push!(kws, :pool => x.pool)
    _show_call(io, "ZeroInflated", (x.margin,), kws)
end

Base.show(io::IO, x::Window) = print(io, "Window(", x.L, ")")

Base.show(io::IO, p::LabelPath) = _show_value(io, p)

function Base.show(io::IO, x::MSTWeatherGen)
    kws = Pair{Symbol,Any}[]
    x.regimes === nothing || push!(kws, :regimes => x.regimes)
    x.season == DEFAULT_SEASON || push!(kws, :season => x.season)
    push!(kws, :variables => x.variables)
    x.transitions == Window(30) || push!(kws, :transitions => x.transitions)
    x.order == 1 || push!(kws, :order => x.order)
    x.nodes == 12 || push!(kws, :nodes => x.nodes)
    x.switch === :transport || push!(kws, :switch => x.switch)
    _show_call(io, "MSTWeatherGen", (), kws)
end

function Base.show(io::IO, x::MSTFit)
    kws = Pair{Symbol,Any}[]
    x.covariance == DEFAULT_COVARIANCE || push!(kws, :covariance => x.covariance)
    isempty(x.shrinkage) || push!(kws, :shrinkage => x.shrinkage)
    _show_call(io, "MSTFit", (), kws)
end

Base.show(io::IO, x::WeatherTypes) = print(io, "WeatherTypes(", x.transitions, ", ", x.K, ")")

# ---------------------------------------------------------------- fitted objects

# the number of cells that pool other sites, when there are some
_show_pooled(io::IO, npooled) = (n = count(>(1), npooled); n > 0 && print(io, ", ", n, " pooled cell", n == 1 ? "" : "s"))

function Base.show(io::IO, T::EmpiricalTables)
    print(io, "EmpiricalTables(", T.dims[1], " levels, ", T.dims[2], " labels, ", T.dims[3], " sites, ", length(T.x),
        " values")
    _show_pooled(io, T.npooled)
    print(io, ")")
end

function Base.show(io::IO, P::ParametricCurves{D}) where {D}
    print(io, "ParametricCurves{", nameof(D), "}(", size(P.dists, 1), " labels, ", size(P.dists, 3), " sites")
    _show_pooled(io, P.npooled)
    print(io, ")")
end

Base.show(io::IO, S::Standardization) = print(io, "Standardization(", size(S.μ, 2), " sites)")

function Base.show(io::IO, m::FittedMargin)
    print(io, "FittedMargin(")
    show(io, m.spec)
    print(io, ", ", size(m.p0, 1), " labels, ", size(m.p0, 3), " sites)")
end

function Base.show(io::IO, c::CovarianceFit)
    print(io, "CovarianceFit(", _nvariables(c), " variables, ", _nlabels(c), " labels, season = ")
    _show_value(io, c.season)
    print(io, ", ", size(c.β, 1), " coefficients per label")
    n, total = _unconverged(c)
    n > 0 && print(io, ", ", n, " of ", total, " steps not converged")
    print(io, ")")
end

Base.show(io::IO, F::LatentFactors) = print(io, "LatentFactors(order ", F.order, ", ", length(F.factors), " cells, ",
    F.switch === :carryover ? "carry-over, " : "", round(factor_bytes(F) / 2^20; digits = 2), " MiB)")

function Base.show(io::IO, p::MSTParams)
    print(io, "MSTParams(", p.regimes.K, " labels, ", join(keys(p.margins), ", "), ", ")
    show(io, p.factors)
    print(io, ")")
end
