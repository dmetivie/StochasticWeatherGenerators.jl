# The specification: the margins of the variables, the transitions of the labels, the label path and the class.

"""
    AbstractMargin

Supertype of the margins of the variables of an [`MSTWeatherGen`](@ref): [`Empirical`](@ref), [`Parametric`](@ref)
and [`ZeroInflated`](@ref).
"""
abstract type AbstractMargin end

# ---------------------------------------------------------------- season values

# the season value `s` checked by Blocks' `season_basis`, integers as Int; a NamedTuple must name exactly `names`
# (`nothing`: a NamedTuple is refused, `:any`: any names)
function _season_value(s, what::AbstractString; names = nothing)
    if s isa NamedTuple
        names === nothing && throw(ArgumentError(
            "the season of $what is one value (an integer degree, Seasons(...), Monthly() or a basis), got $(repr(s))"))
        isempty(s) && throw(ArgumentError("the season of $what is an empty NamedTuple"))
        names === :any || Set(keys(s)) == Set(names) || throw(ArgumentError(
            "the season of $what must name exactly $(join(repr.(names), ", ")), got $(join(repr.(keys(s)), ", "))"))
        return NamedTuple{keys(s)}(map(v -> _season_value(v, what), values(s)))
    end
    try
        season_basis(s)
    catch e
        e isa ArgumentError || rethrow()
        throw(ArgumentError("the season of $what: $(e.msg)"))
    end
    return s isa Integer ? Int(s) : s
end

# ---------------------------------------------------------------- margins

"""
    Empirical(; standardize = nothing)

The nonparametric margin of R's MSTWeatherGen, one table per (season level, label, site): its cdf interpolates the
plotting positions (r - 1/2)/n of the values linearly, with logistic tails beyond them.

`standardize = d` first removes a smooth daily mean and standard deviation per site, fitted over all labels with the
season `d` (a degree, a basis or a NamedTuple `(μ = …, σ = …)`). The model season must be an indicator or constant.
"""
struct Empirical{S} <: AbstractMargin
    standardize::S
    function Empirical{S}(standardize::S) where {S}
        standardize === nothing || _season_value(standardize, "standardize"; names = (:μ, :σ))
        return new{S}(standardize)
    end
end
Empirical(standardize::S) where {S} = Empirical{S}(standardize)
function Empirical(; standardize = nothing, kws...)
    haskey(kws, :shrinkage) && throw(ArgumentError(
        "an Empirical margin has no fitted curves to shrink; shrinkage is a keyword of Parametric(F; shrinkage = …)"))
    isempty(kws) || throw(ArgumentError("Empirical takes the keyword standardize only, got $(join(keys(kws), ", "))"))
    return Empirical(standardize === nothing ? nothing : _season_value(standardize, "standardize"; names = (:μ, :σ)))
end

# the parameter names of a family with a seasonal_family declaration
function _family_names(F, what)
    fam = try
        SPSM.seasonal_family(F, SPSM.ConstantBasis())
    catch e
        e isa ArgumentError || e isa MethodError || rethrow()
        throw(ArgumentError("$what: $F has no SmoothPeriodicStatsModels `seasonal_family`; declare one, or use a " *
                            "declared family such as Normal, Gamma, Weibull or LogNormal"))
    end
    return SPSM.paramnames(fam.spec)
end

"""
    Parametric(F; season = nothing, shrinkage = 0.0)

The margin of the continuous family `F` (`Normal`, `Gamma`, `Weibull`, `LogNormal`, … any family with a
SmoothPeriodicStatsModels `seasonal_family`) per site, whose parameters are seasonal curves of each label.

`season` is the season of the parameters (a degree, `Seasons(...)`, `Monthly()`, a basis or a NamedTuple per
parameter); `nothing` takes the model's. `shrinkage = λ` adds `λ‖θ - θ₀‖²` to the fit of each label at a site, with θ
the coefficients of the label and θ₀ those of the site's fit over all labels, which also starts each label. A site with
fewer than two values of its own takes θ₀ from the values it pools, with a warning.
"""
struct Parametric{F,S} <: AbstractMargin
    family::F
    season::S
    shrinkage::Float64
    function Parametric{F,S}(family::F, season::S, shrinkage = 0.0) where {F,S}
        (family isa Type && family <: ContinuousUnivariateDistribution) || throw(ArgumentError(
            "Parametric takes a continuous family such as Normal or Gamma, got $(repr(family)); for an atom at a " *
            "bound, wrap the margin in ZeroInflated(…)"))
        names = _family_names(family, "Parametric($(nameof(family)))")
        season === nothing || _season_value(season, "Parametric($(nameof(family)))"; names)
        (shrinkage isa Real && !(shrinkage isa Bool) && isfinite(shrinkage) && shrinkage >= 0) || throw(ArgumentError(
            "shrinkage must be a finite nonnegative number, got $(repr(shrinkage))"))
        return new{F,S}(family, season, shrinkage + 0.0)    # + 0.0 turns -0.0 into 0.0, so that hash agrees with ==
    end
end
Parametric(family::F, season::S, shrinkage = 0.0) where {F,S} = Parametric{F,S}(family, season, shrinkage)
function Parametric(family; season = nothing, shrinkage = 0.0)
    F = family isa Union{DataType,UnionAll} ? Base.typename(family).wrapper : family
    F isa Type && F <: ContinuousUnivariateDistribution && season !== nothing &&
        (season = _season_value(season, "Parametric($(nameof(F)))"; names = _family_names(F, "Parametric")))
    return Parametric(F, season, shrinkage)
end

"""
    ZeroInflated(margin; lower = 0.0, season = nothing, pool = NearestSites())

The variable is `lower` with probability p₀ and follows `margin` above it, as rain amounts: its latent value is
censored below the threshold Φ⁻¹(p₀).

`margin` is `Empirical()` or a `Parametric` of a family on the positive reals, the law of `y - lower` given
`y > lower`. `season` is the season of p₀; `nothing` takes the model's. `pool` adds the values of the nearest sites to
the dry cells of `margin` ([`NearestSites`](@ref StochasticWeatherGeneratorsBlocks.NearestSites), by default the rule
of the R package); `nothing` fits each cell on its own values.
"""
struct ZeroInflated{M<:AbstractMargin,S} <: AbstractMargin
    margin::M
    lower::Float64
    season::S
    pool::Union{Nothing,NearestSites}
    function ZeroInflated{M,S}(margin::M, lower::Float64, season::S, pool = NearestSites()) where {M<:AbstractMargin,S}
        margin isa ZeroInflated && throw(ArgumentError(
            "ZeroInflated takes Empirical() or Parametric(F), not another ZeroInflated"))
        margin isa Empirical && margin.standardize !== nothing && throw(ArgumentError(
            "standardize is for variables that are not censored: use ZeroInflated(Empirical()), or Empirical(standardize = " *
            "$(repr(margin.standardize))) without ZeroInflated"))
        if margin isa Parametric
            lo = try
                minimum(margin.family())
            catch
                0.0
            end
            lo >= 0 || throw(ArgumentError(
                "ZeroInflated(Parametric($(nameof(margin.family)))) models y - lower above lower, so it needs a family on the " *
                "positive reals, such as Gamma, Weibull, LogNormal or Exponential"))
        end
        isfinite(lower) || throw(ArgumentError("lower must be finite, got $lower"))
        season === nothing || _season_value(season, "ZeroInflated")
        (pool === nothing || pool isa NearestSites) || throw(ArgumentError(
            "pool must be NearestSites(…) or nothing, got $(repr(pool))"))
        return new{M,S}(margin, lower + 0.0, season, pool)    # + 0.0 turns -0.0 into 0.0, so that hash agrees with ==
    end
end
ZeroInflated(margin::M, lower::Real, season::S, pool = NearestSites()) where {M<:AbstractMargin,S} =
    ZeroInflated{M,S}(margin, Float64(lower), season, pool)
function ZeroInflated(margin; lower = 0.0, season = nothing, pool = NearestSites())
    margin isa AbstractMargin || throw(ArgumentError(
        "ZeroInflated takes a margin, Empirical() or Parametric(F), got $(repr(margin))"))
    (lower isa Real && !(lower isa Bool)) || throw(ArgumentError("lower must be a real number, got $(repr(lower))"))
    return ZeroInflated(margin, lower, season === nothing ? nothing : _season_value(season, "ZeroInflated"), pool)
end

"""
    Window(L)

The transition estimator of the paper: the label transitions of the days within `L` days of each period index, on the
cyclic 366-day calendar.
"""
struct Window
    L::Int
    function Window(L)
        (L isa Integer && !(L isa Bool) && L >= 0) || throw(ArgumentError(
            "the half-width of a Window is a number of days, an integer of at least 0, got $(repr(L))"))
        return new(Int(L))
    end
end

# ---------------------------------------------------------------- label path

"""
    LabelPath(dates, z)

The weather-type label `z[i]` (1 to K) of each date `dates[i]`, sorted by date, as given to [`MSTWeatherGen`](@ref).
"""
struct LabelPath
    dates::Vector{Date}
    z::Vector{Int}
    function LabelPath(dates::AbstractVector, z::AbstractVector)
        length(dates) == length(z) || throw(DimensionMismatch(
            "the regimes path has $(length(dates)) dates for $(length(z)) labels"))
        isempty(z) && throw(ArgumentError("the regimes path is empty"))
        p = sortperm(dates)
        d, k = Date[Date(x) for x in dates[p]], Int[x for x in z[p]]
        dup = unique(d[i] for i in 2:length(d) if d[i] == d[i-1])
        isempty(dup) || throw(ArgumentError(
            "the regimes path gives several labels to $(_dates_list(dup)); give one label per day"))
        bad = findall(<(1), k)
        isempty(bad) || throw(ArgumentError("the labels of the regimes path must be 1 to K, but " *
                                            "$(_dates_list(d[bad])) have the labels $(join(sort(unique(k[bad])), ", "))"))
        K = maximum(k)
        absent = setdiff(1:K, k)
        isempty(absent) || throw(ArgumentError("the labels of the regimes path must be 1 to K = $K, but " *
                                               "$(join(absent, ", ")) never occur; relabel them 1 to $(K - length(absent))"))
        return new(d, k)
    end
end

# at most `n` dates, then a count of the others
function _dates_list(ds; n = 5)
    s = join(string.(first(ds, n)), ", ")
    return length(ds) > n ? "$s and $(length(ds) - n) more" : s
end

_label_path(::Nothing) = nothing
_label_path(p::LabelPath) = p
_label_path(path) = LabelPath(Blocks._path_columns(path)...)

# ---------------------------------------------------------------- the class

const DEFAULT_SEASON = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)

const DEFAULT_ESTIMATOR = PairwiseCensored(pairs = SampledPairs(ncenters = 15, npartners = 15), maxlag = 1)

"""
    MSTWeatherGen(; regimes = nothing, season = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11),
                  variables, transitions = Window(30),
                  estimator = PairwiseCensored(pairs = SampledPairs(ncenters = 15, npartners = 15), maxlag = 1),
                  order = 1, nodes = 12, switch = :transport)

The multivariate space-time weather generator of Obakrim et al. (2025): given weather-type labels, a latent Gaussian
field over the variables and sites with a Gneiting-Matérn covariance per label, and per-variable margins.

- `regimes` is the label path, a table with a date and a `z` column or `(dates, z)`, labels 1 to K; `nothing` is one
  label.
- `season` is the default season of every part: `0`, `Seasons(...)`, `Monthly()`, a degree or a basis. For the
  covariance it may be a NamedTuple naming some parameters (`a₁`, `c_1`, or a group `c`, `ν`, `A`, `B`, `C`, `w`, `π¹`,
  `π²`); the others are constant.
- `variables` is a NamedTuple of margins, such as `(RR = ZeroInflated(Empirical()), TX = Parametric(Normal; season = 2))`.
- `transitions` is `Window(L)` or a season value.
- `estimator` fits the covariance of each label by the censored pairwise likelihood; its `start`, `lower` and `upper`
  name parameters as the season does, and the bounds narrow the parameter space.
- `order` is the order of the vector autoregression of the latent field, and `nodes` the number of period indices
  where smooth covariances are built for simulation.
- `switch` sets the latent state at a change of cell (label, season level or node): `:transport` moves the state of
  the last `order` days to the stationary law of the new cell by the optimal transport map; `:carryover` keeps it, as
  the paper does, which distorts the variance of the days after the change.
"""
struct MSTWeatherGen{R,S,V<:NamedTuple,T,E} <: SWGC.AbstractGenerator
    regimes::R
    season::S
    variables::V
    transitions::T
    estimator::E
    order::Int
    nodes::Int
    switch::Symbol
    function MSTWeatherGen{R,S,V,T,E}(regimes, season, variables, transitions, estimator, order, nodes,
            switch) where {R,S,V<:NamedTuple,T,E}
        (regimes === nothing || regimes isa LabelPath) || throw(ArgumentError(
            "regimes must be nothing or a path, a table with a date and a z column or (dates, z), got a $(typeof(regimes))"))
        _season_value(season, "the model"; names = :any)
        _check_variables(variables, season)
        season isa NamedTuple && _expand_names(season, length(variables), "the model season")
        transitions isa Window || _season_value(transitions, "transitions")
        _check_estimator(estimator, length(variables))
        _check_count(order, "order")
        _check_count(nodes, "nodes")
        _check_switch(switch)
        return new{R,S,V,T,E}(regimes, season, variables, transitions, estimator, order, nodes, switch)
    end
end
function MSTWeatherGen(regimes, season, variables, transitions, estimator, order, nodes, switch = :transport)
    variables === nothing && throw(ArgumentError(
        "MSTWeatherGen needs `variables`, a NamedTuple of margins such as (RR = ZeroInflated(Empirical()), TX = Empirical())"))
    variables isa NamedTuple || throw(ArgumentError(
        "variables must be a NamedTuple of margins such as (RR = ZeroInflated(Empirical()), TX = Empirical()), got a " *
        "$(typeof(variables))"))
    path = _label_path(regimes)
    s = _season_value(season, "the model"; names = :any)
    tr = transitions isa Window ? transitions : _season_value(transitions, "transitions")
    return MSTWeatherGen{typeof(path),typeof(s),typeof(variables),typeof(tr),typeof(estimator)}(path, s, variables, tr,
        estimator, _check_count(order, "order"), _check_count(nodes, "nodes"), _check_switch(switch))
end

MSTWeatherGen(; regimes = nothing, season = DEFAULT_SEASON, variables = nothing, transitions = Window(30),
    estimator = DEFAULT_ESTIMATOR, order = 1, nodes = 12, switch = :transport) =
    MSTWeatherGen(regimes, season, variables, transitions, estimator, order, nodes, switch)

_check_switch(s) = s isa Symbol && s in (:transport, :carryover) ? s :
    throw(ArgumentError("switch must be :transport or :carryover, got $(repr(s))"))

const _MSTFit = SWGC.FittedGenerator{<:MSTWeatherGen}

# ---------------------------------------------------------------- covariance parameters and the estimator

# the groups of the parameters of one variable or one pair of variables, which a name such as `c` stands for
const _GROUPS = (:c, :ν, :A, :B, :C, :w, :π¹, :π²)

# the names of the covariance parameters of `p` variables
_parameter_names(p::Integer) = keys(ST.default_start(MultivariateGneitingMatern, p))

# the group of a parameter name: `c` for `c_2`, `π¹` for `π¹_1_2`, the name itself for a temporal parameter
_group(name::Symbol) = (s = String(name); occursin('_', s) ? Symbol(first(split(s, '_'))) : name)

# the value of each parameter of `p` variables that the NamedTuple `nt` names, directly or by its group (a name
# overrides its group)
function _expand_names(nt::NamedTuple, p::Integer, what)
    names = _parameter_names(p)
    bad = [k for k in keys(nt) if !(k in names || k in _GROUPS)]
    isempty(bad) || throw(ArgumentError(
        "$what names $(join(repr.(bad), ", ")), which is not a covariance parameter of $p variable$(p == 1 ? "" : "s"); " *
        "the parameters are $(join(names, ", ")), and the groups $(join(_GROUPS, ", ")) stand for all theirs"))
    out = Dict{Symbol,Any}()
    for n in names
        haskey(nt, n) ? (out[n] = nt[n]) : haskey(nt, _group(n)) && (out[n] = nt[_group(n)])
    end
    return out
end

# the closed parameter space of a parameter, for a fixed value: the test and its description
function _space(name::Symbol)
    g = _group(name)
    g in (:a₁, :a₂, :d₁, :d₂, :g₁, :g₂, :c, :ν) && return (x -> x > 0, "positive")
    g in (:A, :B, :C) && return (x -> 0 <= x < 1, "in [0, 1)")
    g === :w && return (x -> 0 <= x <= 1, "in [0, 1]")
    g in (:π¹, :π²) && return (x -> -1 < x < 1, "in (-1, 1)")
    return (x -> 0 < x <= 1, "in (0, 1]")
end

"""
    covariance_settings(estimator, p) -> (lower, upper, start)

Return the bounds of the covariance parameters of `p` variables, NamedTuples of the parameter space narrowed by the
`lower` and `upper` of `estimator`, and the starting values that it gives, a NamedTuple of some parameters.
"""
function covariance_settings(e::PairwiseCensored, p::Integer)
    names = _parameter_names(p)
    space = ST.default_bounds(MultivariateGneitingMatern, p)
    lo = e.lower === nothing ? Dict{Symbol,Any}() : _expand_names(e.lower, p, "lower")
    hi = e.upper === nothing ? Dict{Symbol,Any}() : _expand_names(e.upper, p, "upper")
    st = e.start === nothing ? Dict{Symbol,Any}() : _expand_names(e.start, p, "start")
    lower, upper = Float64[], Float64[]
    for n in names
        l, u = Float64(get(lo, n, space[n][1])), Float64(get(hi, n, space[n][2]))
        inside, desc = _space(n)
        if l == u
            inside(l) || throw(ArgumentError("lower = upper = $l fixes $n, which must be $desc"))
        else
            l < u || throw(ArgumentError("the lower bound $l of $n exceeds its upper bound $u"))
            space[n][1] <= l && u <= space[n][2] || throw(ArgumentError(
                "the bounds ($l, $u) of $n leave its parameter space $(space[n]); lower and upper only narrow it"))
        end
        if haskey(st, n)
            s = Float64(st[n])
            (l == u ? s == l : l < s < u) || throw(ArgumentError(
                "the start $s of $n must lie " * (l == u ? "at its fixed value $l" : "strictly between its bounds $l and $u")))
        end
        push!(lower, l)
        push!(upper, u)
    end
    start = NamedTuple{Tuple(n for n in names if haskey(st, n))}(Tuple(Float64(st[n]) for n in names if haskey(st, n)))
    return NamedTuple{names}(Tuple(lower)), NamedTuple{names}(Tuple(upper)), start
end

function _check_estimator(e, p::Integer)
    e isa PairwiseCensored || throw(ArgumentError(
        "the estimator of MSTWeatherGen is PairwiseCensored(…), got $(repr(e))"))
    e.given === nothing || e.given === :none || throw(ArgumentError(
        "MSTWeatherGen fits the unconditional likelihood of its field: the estimator needs given = :none (or nothing), " *
        "got given = $(repr(e.given))"))
    e.σ² == 1 || throw(ArgumentError(
        "the latent field of MSTWeatherGen has unit variance: the estimator needs σ² = 1, got σ² = $(e.σ²)"))
    for (name, v) in ((:start, e.start), (:lower, e.lower), (:upper, e.upper))
        v === nothing || v isa NamedTuple || throw(ArgumentError(
            "the $name of the MSTWeatherGen estimator names the parameters, as in $name = (c = 50.0,); the vector " *
            "[c, a, α, β, δ, ν] is that of a ConditionalField, got $(repr(v))"))
    end
    covariance_settings(e, p)
    return e
end

function _check_count(n, what)
    (n isa Integer && !(n isa Bool) && n >= 1) || throw(ArgumentError("$what must be an integer of at least 1, got $(repr(n))"))
    return Int(n)
end

# the level of each period index of an indicator or constant basis, and the number of levels; `nothing` when smooth
_levels(::SPSM.ConstantBasis) = (ones(Int, 366), 1)
function _levels(b::SPSM.IndicatorBasis)
    lev = Vector{Int}(undef, 366)
    for t in 1:366
        g = b.split_by(t)
        j = findfirst(==(g), b.levels)
        j === nothing && throw(ArgumentError(
            "the IndicatorBasis gives the level $(repr(g)) at period index $t, which is not among its levels $(b.levels)"))
        lev[t] = j
    end
    return lev, length(b.levels)
end
_levels(b) = nothing

_is_smooth(b::NamedTuple) = any(_is_smooth, values(b))
_is_smooth(b) = !(b isa SPSM.ConstantBasis || b isa SPSM.IndicatorBasis)

# the margin inside a ZeroInflated
_inner(m::ZeroInflated) = m.margin
_inner(m::AbstractMargin) = m

function _check_variables(variables::NamedTuple, season)
    isempty(variables) && throw(ArgumentError(
        "variables is empty; give at least one margin, such as (RR = ZeroInflated(Empirical()),)"))
    for (v, m) in pairs(variables)
        m isa AbstractMargin || throw(ArgumentError(
            "the margin of $v must be Empirical(), Parametric(F) or ZeroInflated(…), got $(repr(m))"))
        _inner(m) isa Empirical && _check_empirical_season(v, m, season)
        if season isa NamedTuple
            for (part, s) in _own_seasons(m)
                s === nothing && throw(ArgumentError(
                    "the model season is a NamedTuple, one season per covariance parameter, so the $part of $v = $(repr(m)) " *
                    "needs its own season, such as season = 1"))
            end
        end
    end
    return nothing
end

# the parts of a margin that take the model's season by default, with their own season
_own_seasons(m::Empirical) = ()
_own_seasons(m::Parametric) = (("parameters", m.season),)
_own_seasons(m::ZeroInflated) = (("atom p₀", m.season), _own_seasons(m.margin)...)

function _check_empirical_season(v, m, season)
    lv = season isa NamedTuple ? nothing : _levels(season_basis(season))
    lv === nothing || return nothing
    fix = m isa ZeroInflated ? "use an indicator season (Seasons(…) or Monthly()) or 0, or ZeroInflated(Parametric(Gamma))" :
          "use Empirical(standardize = $(season isa NamedTuple ? 1 : repr(season))) with season = 0"
    throw(ArgumentError("$v = $(repr(m)) has one table per season level, so it needs an indicator or constant season " *
                        "(Seasons(…), Monthly() or 0), but the model season is $(repr(season)); $fix"))
end

"""
    smooth_parts(model::MSTWeatherGen) -> Vector{String}

Return the parts of `model` with a smooth season, which need every label in every month.
"""
function smooth_parts(m::MSTWeatherGen)
    parts = String[]
    _is_smooth(season_basis(m.season)) && push!(parts, "season = $(repr(m.season))")
    m.transitions isa Window || (_is_smooth(season_basis(m.transitions)) &&
                                 push!(parts, "transitions = $(repr(m.transitions))"))
    for (v, mg) in pairs(m.variables)
        any(s -> _is_smooth(season_basis(something(s, m.season))), (s for (_, s) in _own_seasons(mg))) &&
            push!(parts, "$v = $(repr(mg))")
    end
    return parts
end
