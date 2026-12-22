# Persistence through Core's `to_plain`/`from_plain`: the season values (not their bases), the families by name, the
# fitted margins and covariance as typed arrays and coefficients, the transitions; the factors are rebuilt on load.

const TVP = SPSM.TimeVaryingParameters

# ---------------------------------------------------------------- season values and bases

# a season value as plain data: integers, Seasons and Monthly as they are, a basis as `(tvp_basis = name, fields)`
_encode_season(s) = s
_encode_season(s::NamedTuple) = map(_encode_season, s)
_encode_season(::SPSM.ConstantBasis) = (tvp_basis = "ConstantBasis", fields = (;))
_encode_season(b::SPSM.FourierBasis) = (tvp_basis = "FourierBasis", fields = (period = b.period, order = b.order))
_encode_season(b::TVP.PolynomialBasis) =
    (tvp_basis = "PolynomialBasis", fields = (degree = b.degree, center = b.center, scale = b.scale))
_encode_season(b::TVP.BSplineBasis) = (tvp_basis = "BSplineBasis", fields = (knots = b.knots, degree = b.degree))
_encode_season(b::TVP.CyclicBSplineBasis) =
    (tvp_basis = "CyclicBSplineBasis", fields = (period = b.period, n = b.n, degree = b.degree))
_encode_season(b::TVP.CombinedBasis) = (tvp_basis = "CombinedBasis", fields = (bases = map(_encode_season, b.bases),))
function _encode_season(b::SPSM.IndicatorBasis)
    b.split_by === Blocks.month_of_index && b.levels == 1:12 && return Blocks.Monthly()
    b.split_by isa Blocks.SeasonIndex && b.levels == 1:length(b.split_by.seasons) && return b.split_by.seasons
    throw(ArgumentError(
        "the season IndicatorBasis($(b.split_by), $(b.levels)) cannot be saved, since its function is not data; " *
        "use Seasons(…) or Monthly() for the season"))
end
_encode_season(b::TVP.AbstractBasis) = throw(ArgumentError(
    "the season basis $(nameof(typeof(b))) cannot be saved; use an integer degree, Seasons(…), Monthly() or a " *
    "FourierBasis, CyclicBSplineBasis, BSplineBasis or PolynomialBasis"))

_decode_season(s) = s
_decode_season(s::Integer) = Int(s)
function _decode_season(s::NamedTuple)
    keys(s) == (:tvp_basis, :fields) || return map(_decode_season, s)
    f = s.fields
    s.tvp_basis == "ConstantBasis" && return SPSM.ConstantBasis()
    s.tvp_basis == "FourierBasis" && return SPSM.FourierBasis(f.period, f.order)
    s.tvp_basis == "PolynomialBasis" && return TVP.PolynomialBasis(f.degree, f.center, f.scale)
    s.tvp_basis == "BSplineBasis" && return TVP.BSplineBasis(f.knots; degree = f.degree)
    s.tvp_basis == "CyclicBSplineBasis" && return TVP.CyclicBSplineBasis(f.period, f.n; degree = f.degree)
    s.tvp_basis == "CombinedBasis" && return TVP.CombinedBasis(map(_decode_season, Tuple(f.bases)))
    throw(ArgumentError("unknown season basis $(repr(s.tvp_basis)) in the generator file"))
end

# ---------------------------------------------------------------- the specification

SWGC.to_plain(x::Empirical) = SWGC.to_plain(x, (standardize = _encode_season(x.standardize),))
SWGC.from_plain(::Type{Empirical}, f::NamedTuple, v::VersionNumber) =
    Empirical(; standardize = _decode_season(f.standardize))

SWGC.to_plain(x::Parametric) = SWGC.to_plain(x,
    (family = Blocks.encode_field(x.family), season = _encode_season(x.season), shrinkage = x.shrinkage))
# a file written before `shrinkage` fits without it
SWGC.from_plain(::Type{Parametric}, f::NamedTuple, v::VersionNumber) = Parametric(Blocks.decode_field(f.family);
    season = _decode_season(f.season), shrinkage = haskey(f, :shrinkage) ? f.shrinkage : 0.0)

SWGC.to_plain(x::ZeroInflated) =
    SWGC.to_plain(x, (margin = x.margin, lower = x.lower, season = _encode_season(x.season), pool = x.pool))
# a file written before `pool` pools by the rule of the R package
SWGC.from_plain(::Type{ZeroInflated}, f::NamedTuple, v::VersionNumber) = ZeroInflated(f.margin; lower = f.lower,
    season = _decode_season(f.season), pool = haskey(f, :pool) ? f.pool : NearestSites())

_encode_transitions(t::Window) = t
_encode_transitions(t) = _encode_season(t)

SWGC.to_plain(x::WeatherTypes) = SWGC.to_plain(x, (transitions = _encode_transitions(x.transitions), K = x.K))
SWGC.from_plain(::Type{WeatherTypes}, f::NamedTuple, v::VersionNumber) =
    WeatherTypes(_decode_season(f.transitions), Int(f.K))

function SWGC.to_plain(x::MSTWeatherGen)
    return SWGC.to_plain(x, (regimes = x.regimes, season = _encode_season(x.season), variables = x.variables,
        transitions = _encode_transitions(x.transitions), estimator = x.estimator, order = x.order, nodes = x.nodes,
        switch = x.switch))
end
SWGC.from_plain(::Type{MSTWeatherGen}, f::NamedTuple, v::VersionNumber) = MSTWeatherGen(f.regimes,
    _decode_season(f.season), f.variables, _decode_season(f.transitions), f.estimator, f.order, f.nodes,
    _saved_switch(f))

# a generator saved before `switch` transports the state
_saved_switch(f::NamedTuple) = haskey(f, :switch) ? Symbol(f.switch) : :transport

# ---------------------------------------------------------------- the fitted parameters

# a seasonal distribution as its family, the basis of each parameter, its number of states and its coefficients
function _encode_smooth(m)
    spec = m.family.spec
    F = typeof(m.family.dist).parameters[1]
    return (family = Blocks.encode_field(F),
        season = _encode_season(NamedTuple{SPSM.paramnames(spec)}(Tuple(spec.bases))),
        K = length(m.ps) ÷ SPSM.ncoef(spec), coefs = collect(Float64, m.ps))
end

function _decode_smooth(x)
    m = SPSM.SmoothDistribution(Blocks.decode_field(x.family), 366; K = Int(x.K),
        season = map(season_basis, _decode_season(x.season)))
    m.ps .= x.coefs
    return m
end

SWGC.to_plain(x::ParametricCurves) = SWGC.to_plain(x, (shift = x.shift, models = Any[_encode_smooth(m) for m in x.models],
    level = x.level, npooled = x.npooled))
function SWGC.from_plain(::Type{ParametricCurves}, f::NamedTuple, v::VersionNumber)
    models = [_decode_smooth(m) for m in f.models]
    K = Int(first(f.models).K)
    dists = [models[s](t; state = k) for k in 1:K, t in 1:366, s in eachindex(models)]
    # a file written before the pooling of Parametric margins: one level, no site pooled
    level = haskey(f, :level) ? Vector{Int}(f.level) : ones(Int, 366)
    npooled = haskey(f, :npooled) ? Array{Int,3}(f.npooled) : ones(Int, 1, K, length(models))
    return ParametricCurves(dists, Float64(f.shift), models, level, npooled)
end

SWGC.to_plain(x::Standardization) =
    SWGC.to_plain(x, (μ = x.μ, σ = x.σ, models = Any[_encode_smooth(m) for m in x.models]))
SWGC.from_plain(::Type{Standardization}, f::NamedTuple, v::VersionNumber) =
    Standardization(Matrix{Float64}(f.μ), Matrix{Float64}(f.σ), [_decode_smooth(m) for m in f.models])

SWGC.to_plain(x::FittedMargin) =
    SWGC.to_plain(x, (spec = x.spec, lower = x.lower, p0 = x.p0, body = x.body, scale = x.scale))
function SWGC.from_plain(::Type{FittedMargin}, f::NamedTuple, v::VersionNumber)
    p0 = Array{Float64,3}(f.p0)
    threshold = f.spec isa ZeroInflated ? quantile.(Normal(), p0) : fill(-Inf, size(p0))
    return FittedMargin(f.spec, Float64(f.lower), p0, threshold, f.body, f.scale)
end

SWGC.to_plain(x::CovarianceFit) = SWGC.to_plain(x, (season = _encode_season(x.season), lower = x.lower,
    upper = x.upper, β = x.β, loglik = x.loglik, npairs = x.npairs, history = x.history))
SWGC.from_plain(::Type{CovarianceFit}, f::NamedTuple, v::VersionNumber) = CovarianceFit(_decode_season(f.season),
    f.lower, f.upper, Matrix{Float64}(f.β), Vector{Float64}(f.loglik), f.npairs, Vector{Any}(collect(f.history)))

# the label regimes as their source, transitions and path; Blocks' own form rebuilds the transitions from an HMM
_encode_regimes(R) = (source = R.source, A = R.A, path = R.path, dates = R.pathdates,
    loglikelihood = R.loglikelihood, dof = R.dof)

function _decode_regimes(f)
    K = Int(f.source.K)
    path, dts = Vector{Int}(f.path), Vector{Date}(f.dates)
    clim, freq = Blocks._climatology(path, dts, K, 366)
    return Blocks.FittedRegimes(f.source, nothing, K, Array{Float64,3}(f.A), path, dts, copy(path), copy(dts), clim,
        freq, f.loglikelihood, Int(f.dof), nothing, false)
end

SWGC.to_plain(x::MSTParams) = SWGC.to_plain(x, (regimes = _encode_regimes(x.regimes), margins = x.margins,
    covariance = x.covariance, distances = x.distances, order = x.order, nodes = x.nodes, switch = x.switch))
SWGC.from_plain(::Type{MSTParams}, f::NamedTuple, v::VersionNumber) = MSTParams(_decode_regimes(f.regimes), f.margins,
    f.covariance, Matrix{Float64}(f.distances), Int(f.order), Int(f.nodes), _saved_switch(f))

function _register_types()
    for T in (MSTWeatherGen, MSTFit, Empirical, Parametric, ZeroInflated, Window, LabelPath, WeatherTypes, MSTParams,
            FittedMargin, EmpiricalTables, ParametricCurves, Standardization, CovarianceFit)
        SWGC.register_type(T)
    end
    return nothing
end
