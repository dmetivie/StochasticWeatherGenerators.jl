# Seasonality choices: trigonometric degrees, month tables, groups of months, and their time-varying-parameters bases.

"""
    Monthly()

The `season` value of an [`Occurrence`](@ref) that uses one closed-form table per month instead of a trigonometric curve.
"""
struct Monthly end

"""
    Seasons(; groups...)
    Seasons(groups::NamedTuple)

Seasons made of groups of calendar months, as in `Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)`.

A group is a month or a tuple, vector or range of months, and may wrap the year. Each month 1 to 12 is in exactly one
group. [`season_of_index`](@ref) gives the group of a period index and [`season_basis`](@ref) the basis.
"""
struct Seasons
    names::Tuple{Vararg{Symbol}}
    level::NTuple{12,Int}          # the group (1 to length(names)) of each month

    function Seasons(names::Tuple{Vararg{Symbol}}, level::NTuple{12,Int})
        ok = !isempty(names) && allunique(names) && all(in(1:length(names)), level) &&
             all(g -> g in level, 1:length(names))
        ok || throw(ArgumentError("a Seasons needs distinct group names and, for each of the 12 months, a group " *
                                  "among them, with no empty group"))
        return new(names, level)
    end
end

const MONTH_STARTS = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
# the number of period indices, on which the months above are laid
const _PERIOD = SWGC.period(SWGC.Leap366())

"""
    month_of_index(t)

Return the month (1 to 12) of period index `t` on the 366-day index.
"""
month_of_index(t::Integer) = searchsortedlast(MONTH_STARTS, t - 1)

# ---------------------------------------------------------------- Seasons

# the months of one group as Ints in 1:12
function _months(name::Symbol, value)
    ms = value isa Union{Tuple,AbstractVector} ? collect(value) : [value]
    all(m -> m isa Integer && !(m isa Bool), ms) || throw(ArgumentError(
        "the group $(repr(name)) of Seasons must be a month or a tuple, vector or range of months, got $(repr(value))"))
    isempty(ms) && throw(ArgumentError("the group $(repr(name)) of Seasons has no months"))
    bad = [m for m in ms if !(1 <= m <= 12)]
    isempty(bad) || throw(ArgumentError(
        "the months of the group $(repr(name)) of Seasons must be in 1:12, got $(join(bad, ", "))"))
    return Int.(ms)
end

function Seasons(groups::NamedTuple)
    isempty(groups) && throw(ArgumentError(
        "Seasons needs at least one group, as in Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)"))
    owners = [Int[] for _ in 1:12]        # the groups that hold each month
    for (g, (name, value)) in enumerate(pairs(groups)), m in _months(name, value)
        push!(owners[m], g)
    end
    absent = [m for m in 1:12 if isempty(owners[m])]
    repeated = [m for m in 1:12 if length(owners[m]) > 1]
    if !isempty(absent) || !isempty(repeated)
        problems = String[]
        isempty(absent) || push!(problems,
            length(absent) == 1 ? "month $(only(absent)) is in no group" : "months $(join(absent, ", ")) are in no group")
        for m in repeated
            gs = [repr(keys(groups)[g]) for g in unique(owners[m])]
            push!(problems, length(gs) == 1 ? "month $m is repeated in the group $(only(gs))" :
                            "month $m is in the groups $(join(gs, ", ", " and "))")
        end
        throw(ArgumentError("the groups of Seasons must hold each month 1 to 12 exactly once: " * join(problems, "; ")))
    end
    return Seasons(keys(groups), ntuple(m -> only(owners[m]), 12))
end
Seasons(; groups...) = Seasons(NamedTuple(groups))
Seasons(groups) = throw(ArgumentError(
    "Seasons takes named groups of months, as in Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11), " *
    "got $(repr(groups))"))

Base.keys(s::Seasons) = s.names
Base.length(s::Seasons) = length(s.names)
Base.broadcastable(s::Seasons) = Ref(s)

"""
    season_of_index(s::Seasons, t)

Return the group number (1 to `length(s)`, in the order given) of the period index `t` of the 366-day index.
"""
function season_of_index(s::Seasons, t::Integer)
    1 <= t <= _PERIOD || throw(ArgumentError("the period index must be in 1:$_PERIOD, got $t"))
    return s.level[month_of_index(t)]
end

# the function `t -> season_of_index(s, t)`, as a struct so that the bases compare and print
struct SeasonIndex
    seasons::Seasons
end
(f::SeasonIndex)(t) = season_of_index(f.seasons, t)
Base.show(io::IO, f::SeasonIndex) = print(io, "SeasonIndex(", f.seasons, ")")

# ---------------------------------------------------------------- season_basis

function _check_366(season, T::Integer)
    T == _PERIOD || throw(ArgumentError(
        "$(nameof(typeof(season))) is defined on the $_PERIOD-day period index, so T must be $_PERIOD, got $T"))
    return nothing
end

"""
    season_basis(season, T = 366)

Return the time-varying-parameters basis of a `season` value over the period indices `1:T`.

`season` is an integer degree (the trigonometric basis, `0` the constant), a [`Seasons`](@ref) or `Monthly()` (one
indicator per group or month, `T = 366` only), a basis (returned as is) or a `NamedTuple` of these.
"""
season_basis(season::Integer, T::Integer = _PERIOD) = _trig(T, _check_degree(season, "season"))
function season_basis(season::Seasons, T::Integer = _PERIOD)
    _check_366(season, T)
    return _indicator(SeasonIndex(season), 1:length(season))
end
function season_basis(season::Monthly, T::Integer = _PERIOD)
    _check_366(season, T)
    return _indicator(month_of_index, 1:12)
end
season_basis(season::_Basis, T::Integer = _PERIOD) = season
season_basis(season::NamedTuple, T::Integer = _PERIOD) = map(s -> season_basis(s, T), season)
season_basis(season, T::Integer = _PERIOD) = throw(ArgumentError(
    "season must be an integer degree, Seasons(...), Monthly(), a time-varying-parameters basis or a NamedTuple of " *
    "these, got $(repr(season))"))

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
        # in the order of `names`, so that equal seasons are `==` and hash alike
        return NamedTuple{Tuple(names)}(Tuple(_check_degree(season[k], "season.$k of $what") for k in names))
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
