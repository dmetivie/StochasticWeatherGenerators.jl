# FitInfo: what a fit saw and reported.

"""
    FitInfo(data::WeatherData; likelihood = (;), nobs = nothing, history = nothing, flags = (;))

Record of a fit: the window data layout, the site metadata and what the class reports.

Classes build it from the window data and the [`LikelihoodTerm`](@ref)s of their components, named in
`likelihood`; [`fit`](@ref) then fills `seed`, `solver` and `versions`.
Read-only properties:
- `dates` (the fit window), `stations`, `variables` (canonical), `names` (original), `kinds`, `calendar`,
  `datecol`, `stationcol`;
- `sites` (station table), `distances` (D×D matrix in km, or `nothing` without coordinates), `crs`;
- `seed`, `rng_derivation`, `solver`, `likelihood` (a NamedTuple of terms), `nobs`, `history`, `versions`;
- `flags`: what the fit flagged, by component, such as the tail cells beyond a `TailGuard`.

Experimental: may change in minor releases.
"""
struct FitInfo{D,S,C<:AbstractCalendar}
    dates::Vector{D}
    stations::Vector{S}
    variables::Vector{Symbol}
    names::Vector{Symbol}
    kinds::Vector{Symbol}
    calendar::C
    datecol::Symbol
    stationcol::Union{Symbol,Nothing}
    sites::NamedTuple
    distances::Union{Matrix{Float64},Nothing}
    crs::Symbol
    seed::Union{UInt64,Nothing}
    rng_derivation::Int
    solver::String
    likelihood::NamedTuple
    nobs::Union{Int,Nothing}
    history::Any
    versions::Dict{String,String}
    flags::NamedTuple
end

_maybe(::Type, ::Nothing) = nothing
_maybe(::Type{T}, x) where {T} = convert(T, x)

function FitInfo(data::WeatherData; likelihood::NamedTuple = (;), nobs = nothing, history = nothing,
        flags::NamedTuple = (;))
    all(t -> t isa LikelihoodTerm, values(likelihood)) || throw(ArgumentError(
        "the likelihood of a FitInfo is a NamedTuple of LikelihoodTerm, got $(typeof(likelihood))"))
    c = coords(data)
    dist = c === nothing ? nothing : _distances(c, _default_metric(data.crs))
    return FitInfo(copy(data.dates), copy(data.stations), copy(data.vars), copy(data.names), copy(data.kinds),
        data.calendar, data.datecol, data.stationcol, sites(data), dist, data.crs, nothing, RNG_DERIVATION, "",
        likelihood, _maybe(Int, nobs), history, Dict{String,String}(), flags)
end

# FitInfo with the fields `fit` owns replaced
function _complete(info::FitInfo; seed, solver, versions)
    return FitInfo(info.dates, info.stations, info.variables, info.names, info.kinds, info.calendar, info.datecol,
        info.stationcol, info.sites, info.distances, info.crs, seed, RNG_DERIVATION, solver, info.likelihood,
        info.nobs, info.history, versions, info.flags)
end
