# The pooling of the dry cells of a margin: the values of the nearest sites, on the same days.

"""
    NearestSites(; min_values = 50, dry_fraction = 0.8, maxdist = Inf)

The pooling of the dry cells of a margin with the values of their nearest sites.

A cell with at least `dry_fraction` of its values at or below its lower bound and fewer than `min_values` above it adds
the values above the bound of its nearest sites, in order of distance and on the same days, until it has `min_values`.
`maxdist` is the distance of the farthest site it may borrow from, in km (in the unit of X and Y for projected data).
The defaults are the rule of R's MSTWeatherGen.
"""
struct NearestSites
    min_values::Int
    dry_fraction::Float64
    maxdist::Float64
    function NearestSites(min_values, dry_fraction, maxdist)
        (min_values isa Integer && !(min_values isa Bool) && min_values >= 1) || throw(ArgumentError(
            "min_values of NearestSites must be an integer of at least 1, got $(repr(min_values))"))
        (dry_fraction isa Real && !(dry_fraction isa Bool) && 0 <= dry_fraction <= 1) || throw(ArgumentError(
            "dry_fraction of NearestSites must be a number in [0, 1], got $(repr(dry_fraction))"))
        (maxdist isa Real && !(maxdist isa Bool) && maxdist > 0) || throw(ArgumentError(
            "maxdist of NearestSites must be a positive distance (Inf for no limit), got $(repr(maxdist))"))
        return new(Int(min_values), Float64(dry_fraction), Float64(maxdist))
    end
end

NearestSites(; min_values = 50, dry_fraction = 0.8, maxdist = Inf) = NearestSites(min_values, dry_fraction, maxdist)

# the `pool` of a part `what`: a NearestSites or nothing
function _check_pool(pool, what::AbstractString)
    (pool === nothing || pool isa NearestSites) || throw(ArgumentError(
        "pool of $what must be NearestSites(…) or nothing, got $(repr(pool))"))
    return pool
end

"""
    pooled_values(pool, X, s, days, above, distances) -> (values, from, own, nsites)

Return the values of site `s` on `days` that are `above` the lower bound, then those of its nearest sites when the cell
meets the rule of `pool`.

`X` holds a row per site, `pool` is a [`NearestSites`](@ref) or `nothing`, and `above(y)` tells whether the value `y` is
above the bound. `from` is the day of each value, `own` the number of the site's own values and `nsites` the number of
sites read. `distances` is needed only when the cell pools. A cell without days does not pool.
"""
function pooled_values(pool, X::AbstractMatrix, s::Integer, days, above, distances)
    vals, from = Float64[], Int[]
    _push_above!(vals, from, X, s, days, above)
    own = length(vals)
    pool === nothing && return vals, from, own, 1
    n = length(days)
    ((n - own) / n >= pool.dry_fraction && own < pool.min_values && size(X, 1) > 1) || return vals, from, own, 1
    distances === nothing && throw(ArgumentError(
        "a cell with few values above its lower bound pools its nearest sites, which needs the distances between " *
        "the sites: add LAT and LON (or X and Y) to the data"))
    nsites = 1
    for s2 in sortperm(view(distances, s, :))
        s2 == s && continue
        length(vals) >= pool.min_values && break
        distances[s, s2] > pool.maxdist && break
        _push_above!(vals, from, X, s2, days, above)
        nsites += 1
    end
    return vals, from, own, nsites
end

function _push_above!(vals, from, X, s, days, above)
    for n in days
        y = X[s, n]
        above(y) || continue
        push!(vals, y)
        push!(from, n)
    end
    return nothing
end

# the distances between the stations of `data` (km, or the unit of X and Y), or `nothing` without coordinates
_site_distances(data::WeatherData) = SWGC.coords(data) === nothing ? nothing : SWGC.distances(data)
