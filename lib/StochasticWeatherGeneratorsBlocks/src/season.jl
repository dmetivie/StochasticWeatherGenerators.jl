# Seasonality choices of the blocks: trigonometric degrees, month tables, and the reserved node-based seasons.

"""
    Monthly()

The `season` value of an [`Occurrence`](@ref) that uses one closed-form table per month instead of a trigonometric curve.
"""
struct Monthly end

"""
    Seasons(groups)

Reserved: seasons defined by groups of period indices; using it raises "not available".
"""
struct Seasons
    groups::Any
end

const MONTH_STARTS = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]

"""
    month_of_index(t)

Return the month (1 to 12) of period index `t` on the 366-day index.
"""
month_of_index(t::Integer) = searchsortedlast(MONTH_STARTS, t - 1)

# `season` as an Int degree, or a NamedTuple of Int degrees (one per name), or `Monthly()` where allowed
function _check_degree(d, what)
    d isa Integer && !(d isa Bool) && d >= 0 && return Int(d)
    d isa Integer && !(d isa Bool) && throw(ArgumentError("$what must be at least 0, got $d"))
    throw(ArgumentError("$what must be an integer, got $(repr(d))"))
end

function _check_season(season, what::AbstractString; names = nothing, monthly::Bool = false)
    if season isa Monthly
        monthly || not_available("season = Monthly() for $what")
        return season
    end
    season isa Integer && return _check_degree(season, "season of $what")
    if season isa NamedTuple
        names === nothing && not_available("a NamedTuple season for $what")
        Set(keys(season)) == Set(names) || throw(ArgumentError(
            "the season of $what must name exactly $(join(repr.(names), ", ")), got $(join(repr.(keys(season)), ", "))"))
        return NamedTuple{keys(season)}(Tuple(_check_degree(d, "season.$k of $what") for (k, d) in pairs(season)))
    end
    not_available("season = $(repr(season)) for $what")
end

"""
    _bases(season, names, T)

Return the NamedTuple of trigonometric bases of the parameters `names`, from an Int degree or a NamedTuple of degrees.
"""
function _bases(season::Integer, names::Tuple, T::Integer)
    b = _trig(T, season)
    return NamedTuple{names}(ntuple(_ -> b, length(names)))
end
function _bases(season::NamedTuple, names::Tuple, T::Integer)
    Set(keys(season)) == Set(names) || throw(ArgumentError(
        "season must name exactly $(join(repr.(names), ", ")), got $(join(repr.(keys(season)), ", "))"))
    return NamedTuple{names}(ntuple(i -> _trig(T, season[names[i]]), length(names)))
end
_bases(season, names::Tuple, T::Integer) = not_available("season = $(repr(season))")
