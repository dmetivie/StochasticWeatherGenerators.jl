# The fit of an MSTWeatherGen (labels, transitions, margins and latent field, covariance per label) and the read-outs of
# the fitted generator.

"""
    MSTParams

The fitted parameters of an [`MSTWeatherGen`](@ref): the label `regimes` (a `Blocks.FittedRegimes`), the
[`FittedMargin`](@ref) of each variable, the [`CovarianceFit`](@ref) of the latent field, the station `distances` (km),
the `order`, `nodes` and `switch` of the simulation and its [`LatentFactors`](@ref).
"""
struct MSTParams{R,M<:NamedTuple,C<:CovarianceFit}
    regimes::R
    margins::M
    covariance::C
    distances::Matrix{Float64}
    order::Int
    nodes::Int
    switch::Symbol
    factors::LatentFactors
end

MSTParams(regimes, margins::NamedTuple, covariance::CovarianceFit, distances::AbstractMatrix, order::Integer,
    nodes::Integer, switch::Symbol = :transport) = MSTParams(regimes, margins, covariance, Matrix{Float64}(distances),
    Int(order), Int(nodes), switch, latent_factors(covariance, regimes, distances, order, nodes; switch))

# ---------------------------------------------------------------- the class protocol

SWGC.requested_variables(m::MSTWeatherGen) = collect(Symbol, keys(m.variables))
SWGC.capabilities(m::MSTWeatherGen) =
    m.regimes === nothing ? (given_without_past = true,) : (regimes = true, given_without_past = true)
SWGC.nregimes(g::_MSTFit) = g.spec.regimes === nothing ? nothing : SWGC.params(g).regimes.K

"""
    MSTFit(; covariance = PairwiseCensored(pairs = SampledPairs(ncenters = 15, npartners = 15), maxlag = 1),
           shrinkage = (;))

The algorithm of [`MSTWeatherGen`](@ref): the labels and their transitions, the margins, then the covariance of each
label by `covariance`, a censored pairwise likelihood.

The `start`, `lower` and `upper` of `covariance` name parameters as the season does, and the bounds narrow the parameter
space. `shrinkage = (TX = Shrink(λ),)` adds `λ‖θ - θ₀‖²` to the fit of each label of the `Parametric` margin of `TX`
at a site, with θ the coefficients of the label and θ₀ those of the site's fit over all labels, which also starts
each label. A site with fewer than two values of its own takes θ₀ from the values it pools, with a warning.
"""
struct MSTFit{E} <: SWGC.AbstractFitAlgorithm
    covariance::E
    shrinkage::NamedTuple
end

function MSTFit(; covariance = DEFAULT_COVARIANCE, shrinkage = (;))
    _check_covariance(covariance)
    (shrinkage isa NamedTuple && all(s -> s isa Blocks.Shrink, values(shrinkage))) || throw(ArgumentError(
        "shrinkage must be a NamedTuple of Shrink(λ) by variable, such as (TX = Shrink(0.1),), got $(repr(shrinkage))"))
    for (v, s) in pairs(shrinkage)
        isempty(s.extra) || Blocks.not_available("Shrink(λ; extra) for the margin $v of MSTWeatherGen")
    end
    return MSTFit(covariance, shrinkage)
end

Base.:(==)(a::MSTFit, b::MSTFit) = a.covariance == b.covariance && a.shrinkage == b.shrinkage
Base.hash(a::MSTFit, h::UInt) = hash(a.shrinkage, hash(a.covariance, hash(:MSTFit, h)))

SWGC.default_algorithm(::MSTWeatherGen) = MSTFit()

_shrinks_parametric(m) = m isa Parametric || (m isa ZeroInflated && m.margin isa Parametric)

function SWGC.resolve_algorithm(m::MSTWeatherGen, alg::MSTFit, data)
    _check_estimator(alg.covariance, length(m.variables))
    for v in keys(alg.shrinkage)
        haskey(m.variables, v) || throw(ArgumentError(
            "MSTFit(shrinkage) names $v, which is not a variable of the model ($(join(keys(m.variables), ", ")))"))
        _shrinks_parametric(m.variables[v]) || throw(ArgumentError(
            "MSTFit(shrinkage) names $v, whose margin $(repr(m.variables[v])) has no fitted curves to shrink; only a " *
            "Parametric margin has"))
    end
    return alg
end

SWGC.resolve_algorithm(m::MSTWeatherGen, alg, data) = throw(ArgumentError(
    "MSTWeatherGen is fitted by MSTFit(…), got $(repr(alg))"))

"""
    fit_generator(model::MSTWeatherGen, data::WeatherData, alg::MSTFit; rng, solver = nothing, verbose = false, kw...)

Fit `model` to the complete window `data`: the labels of the data days and their transitions, the margins of the
variables and the latent field, then the covariance of each label by the censored pairwise likelihood of
`alg.covariance`, whose site pairs are drawn from `rng`.
"""
function SWGC.fit_generator(m::MSTWeatherGen, data::SWGC.WeatherData, alg::MSTFit; past = nothing, seed = nothing,
        rng = nothing, solver = nothing, verbose::Bool = false, kw...)
    # `past`, the data that `fit` finds before the window, is not used: the fit sees the window only
    coords = SWGC.coords(data)
    coords === nothing && throw(ArgumentError(
        "MSTWeatherGen needs the coordinates of the stations, for the distances of the latent field; give the data " *
        "LAT and LON columns (or X and Y with crs = :planar)"))
    rng = something(rng, SWGC.stream(something(seed, UInt64(0)), :fit, 0))
    lab = labels(m, data)
    verbose && @info "MSTWeatherGen: $(length(lab.z)) days, $(lab.K) label$(lab.K == 1 ? "" : "s")"
    R = fitted_regimes(m.transitions, lab; solver)
    h = SWGC.distances(data)
    Y = _value_matrices(data, keys(m.variables))
    margins = fit_margins(m, Y, lab; distances = h, solver, shrinkage = alg.shrinkage)
    Z, T = latent_field(margins, Y, lab)
    e = alg.covariance
    m.order < e.maxlag && @warn "MSTWeatherGen: the covariance is fitted on pairs up to maxlag = $(e.maxlag) days " *
                                "apart, but the simulation keeps order = $(m.order) of them"
    cov = fit_covariance(Z, T, lab, h; season = m.season, estimator = e, coords, crs = data.crs, rng, verbose)
    prm = MSTParams(R, margins, cov, h, m.order, m.nodes, m.switch)
    term = SWGC.LikelihoodTerm(sum(cov.loglik), _covariance_dof(cov), length(lab.z); objective = :composite)
    info = SWGC.FitInfo(data; likelihood = (covariance = term,), nobs = length(lab.z))
    return SWGC.FittedGenerator(m, prm, info)
end

# the number of free covariance coefficients of all the labels
function _covariance_dof(c::CovarianceFit)
    spec = c.spec
    n = sum((length(SPSM.blockrange(spec, j)) for j in eachindex(spec.links) if !_fixed(spec.links[j])); init = 0)
    return n * _nlabels(c)
end

# ---------------------------------------------------------------- read-outs

function SWGC.transitions(g::_MSTFit; kw...)
    g.spec.regimes === nothing && return invoke(SWGC.transitions, Tuple{SWGC.FittedGenerator}, g)
    return copy(SWGC.params(g).regimes.A)
end

# the label k of g, checked
function _label(g::_MSTFit, k)
    K = _nlabels(SWGC.params(g).covariance)
    (k isa Integer && 1 <= k <= K) || throw(ArgumentError("the label must be an integer in 1:$K, got $(repr(k))"))
    return Int(k)
end

function _period_index(t)
    (t isa Integer && 1 <= t <= _PERIOD) || throw(ArgumentError("t must be a period index in 1:366, got $(repr(t))"))
    return Int(t)
end

"""
    covariance(g, k, t; lag = 0) -> Matrix

Return the (p·D)×(p·D) covariance of the latent field of `g` for label `k` at period index `t`, between the days
`lag` apart; row `(v - 1)D + s` is variable `v` at station `s`.
"""
function ST.covariance(g::_MSTFit, k, t; lag::Integer = 0)
    lag >= 0 || throw(ArgumentError("lag must be at least 0, got $lag"))
    prm = SWGC.params(g)
    m = structure(prm.covariance, _label(g, k), _period_index(t))
    return ST.lag_covariances(m, prm.distances, lag)[lag+1]
end

"""
    parameters(g, k) -> NamedTuple

Return the covariance parameters θ_k(t) of label `k` of `g`, a vector over the period indices 1:366 per parameter.
"""
function SPSM.parameters(g::_MSTFit, k)
    c = SWGC.params(g).covariance
    k = _label(g, k)
    θs = [parameters_at(c, k, t) for t in 1:_PERIOD]
    return NamedTuple{keys(first(θs))}(Tuple([θ[n] for θ in θs] for n in keys(first(θs))))
end

"""
    MarginLaw

The law of one variable of a fitted MSTWeatherGen at one station, label and period index: `cdf` and `quantile` apply.
"""
struct MarginLaw{M<:FittedMargin}
    margin::M
    label::Int
    t::Int
    station::Int
end

function Distributions.cdf(d::MarginLaw, y::Real)
    m, k, t, s = d.margin, d.label, d.t, d.station
    _censored(m) && y < m.lower && return 0.0
    p0 = m.p0[k, t, s]
    _censored(m) && y == m.lower && return p0
    return p0 + (1 - p0) * _cdf(m.body, _scaled(m.scale, Float64(y), t, s), k, t, s)
end

function Distributions.quantile(d::MarginLaw, q::Real)
    0 <= q <= 1 || throw(DomainError(q, "a quantile level must be in [0, 1]"))
    m, k, t, s = d.margin, d.label, d.t, d.station
    p0 = m.p0[k, t, s]
    _censored(m) && q <= p0 && return m.lower
    u = clamp((q - p0) / (1 - p0), floatmin(Float64), prevfloat(1.0))
    return _unscaled(m.scale, _quantile(m.body, u, k, t, s), t, s)
end

Base.show(io::IO, d::MarginLaw) = print(io, "MarginLaw(", d.margin.spec, "; label = ", d.label, ", t = ", d.t,
    ", station = ", d.station, ")")

"""
    marginal(g, v; station, regime = 1, t) -> MarginLaw

Return the law of variable `v` of `g` at `station` (its id), for the label `regime` and period index `t`.
"""
function Blocks.marginal(g::_MSTFit, v; station, regime = 1, t)
    margins = SWGC.params(g).margins
    name = Symbol(v)
    haskey(margins, name) || throw(ArgumentError(
        "no variable $v in the generator; the variables are $(join(keys(margins), ", "))"))
    ids = String[string(s) for s in SWGC.stations(g)]
    s = findfirst(==(string(station)), ids)
    s === nothing && throw(ArgumentError("no station $(repr(station)); the stations are $(join(ids, ", "))"))
    return MarginLaw(margins[name], _label(g, regime), _period_index(t), s)
end
