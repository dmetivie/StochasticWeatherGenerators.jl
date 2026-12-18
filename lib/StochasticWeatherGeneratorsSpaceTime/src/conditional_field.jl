# The conditional latent field: a Gneiting-Matern Gaussian field that ties the amounts of a `Rain` block across sites and days,
# conditioned on the occurrence through the dry probability, as in HMM_Spatial_codepaper.

# the checks of the specs
function _check_count(name, v, lo)
    (v isa Integer && !(v isa Bool) && v >= lo) ||
        throw(ArgumentError("$name must be an integer of at least $lo, got $(repr(v))"))
    return Int(v)
end

function _check_positive(name, v)
    (v isa Real && !(v isa Bool) && isfinite(v) && v > 0) ||
        throw(ArgumentError("$name must be a positive number, got $(repr(v))"))
    return Float64(v)
end

function _check_vector6(name, v)
    (v isa AbstractVector{<:Real} && length(v) == 6 && all(isfinite, v)) ||
        throw(ArgumentError("$name must be 6 finite numbers [c, a, α, β, δ, ν], got $(repr(v))"))
    return Vector{Float64}(v)
end

# a matrix of distances between sites: square, finite, symmetric with a zero diagonal
function _check_distances(h)
    (h isa AbstractMatrix{<:Real} && size(h, 1) == size(h, 2) && size(h, 1) >= 1) || throw(ArgumentError(
        "distances must be a square matrix of the distances between the sites, got " *
        "$(h isa AbstractMatrix ? size(h) : typeof(h))"))
    all(isfinite, h) || throw(ArgumentError("distances must be finite"))
    all(iszero, diag(h)) || throw(ArgumentError("distances must have a zero diagonal"))
    isapprox(h, h'; rtol=1e-12, atol=0) || throw(ArgumentError("distances must be symmetric"))
    all(>=(0), h) || throw(ArgumentError("distances must be nonnegative"))
    ij = _colocated(h)
    ij === nothing || throw(ArgumentError(
        "the sites $(ij[1]) and $(ij[2]) are at distance 0: the field of two sites at one place is singular"))
    return Matrix{Float64}(h)
end

# the first two distinct sites at distance 0, or `nothing`
function _colocated(h)
    for j in axes(h, 2), i in 1:j-1
        iszero(h[i, j]) && return (i, j)
    end
    return nothing
end

# ---------------------------------------------------------------- the estimator

"""
    PairwiseCensored(; maxdist = 2//3, pairs = nothing, maxlag = 10, start = nothing, lower = nothing, upper = nothing,
                     σ² = 1.0, threshold_clamp = 6.0, maxiters = 100, reltol = 1e-12, nchunks = 16, solver = nothing,
                     adtype = nothing, given = nothing, bivariate_cdf = nothing, schedule = nothing)

The estimator of a latent Gaussian field: it maximizes the pairwise censored likelihood of the field.

`pairs` is the pair design, [`AllPairs`](@ref) or [`SampledPairs`](@ref); `nothing` is `AllPairs(; maxdist)`, the sites at
most `maxdist` apart, a fraction of the largest distance (`2//3` is `2 max(h) / 3`; a `Float64` `f` is `f max(h)`). Pairs
are at most `maxlag` days apart. `start`, `lower` and `upper` are the start and bounds of the fit, `nothing` for those of the
structure ([`default_start`](@ref)); a [`ConditionalField`](@ref) takes `[c, a, α, β, δ, ν]` or a NamedTuple of some of
them. `σ²` is the fixed variance and `threshold_clamp` bounds the thresholds. `reltol` is the relative tolerance of the
solver on the loglikelihood (`nothing` for the solver's own). The days are summed in `nchunks` chunks. `solver = nothing` is
the codepaper's `LBFGS(linesearch = BackTracking())`, which needs OptimizationOptimJL loaded; `adtype = nothing` is
`AutoForwardDiff()`. `given` is what the likelihood is conditioned on: `:occurrence` (the censoring pattern) or `:none`;
`nothing` is the conditioning of the model, `:occurrence` for a `ConditionalField`. `bivariate_cdf` is the bivariate normal
cdf of the pairs where both values are censored: `:tsay_ke`, the approximation [`norm_cdf_2d_vfast`](@ref), or `:genz`,
[`norm_cdf_2d_genz`](@ref); `nothing` is that of the model, `:tsay_ke` for a `ConditionalField`. `schedule` is the order
of the steps of the fit: `:stepwise`, groups of parameters in turn, or `:joint`, all the parameters in one step; `nothing`
is that of the model, `:joint` for a `ConditionalField`.
"""
struct PairwiseCensored{S,A} <: Blocks.AbstractDependenceEstimator
    maxdist::Union{Rational{Int},Float64}
    pairs::Union{Nothing,AllPairs,SampledPairs}
    maxlag::Int
    start::Union{Nothing,Vector{Float64},NamedTuple}
    lower::Union{Nothing,Vector{Float64},NamedTuple}
    upper::Union{Nothing,Vector{Float64},NamedTuple}
    σ²::Float64
    threshold_clamp::Float64
    maxiters::Int
    reltol::Union{Nothing,Float64}
    nchunks::Int
    solver::S
    adtype::A
    given::Union{Nothing,Symbol}
    bivariate_cdf::Union{Nothing,Symbol}
    schedule::Union{Nothing,Symbol}
end

function PairwiseCensored(; maxdist=2 // 3, pairs=nothing, maxlag=10, start=nothing, lower=nothing, upper=nothing, σ²=1.0,
    threshold_clamp=6.0, maxiters=100, reltol=1e-12, nchunks=16, solver=nothing, adtype=nothing, given=nothing,
    bivariate_cdf=nothing, schedule=nothing)
    maxdist = _check_maxdist(maxdist)
    pairs === nothing || pairs isa _PairDesign ||
        throw(ArgumentError("pairs must be nothing, AllPairs(…) or SampledPairs(…), got $(repr(pairs))"))
    pairs === nothing || maxdist == 2 // 3 || throw(ArgumentError(
        "give the largest distance of the pairs either as maxdist or in pairs = AllPairs(maxdist = …), not both"))
    given === nothing || given in (:occurrence, :none) ||
        throw(ArgumentError("given must be nothing, :occurrence or :none, got $(repr(given))"))
    bivariate_cdf === nothing || bivariate_cdf in (:tsay_ke, :genz) ||
        throw(ArgumentError("bivariate_cdf must be nothing, :tsay_ke or :genz, got $(repr(bivariate_cdf))"))
    schedule === nothing || schedule in (:stepwise, :joint) ||
        throw(ArgumentError("schedule must be nothing, :stepwise or :joint, got $(repr(schedule))"))
    start, lower, upper = _check_settings("start", start), _check_settings("lower", lower), _check_settings("upper", upper)
    if !any(x -> x isa NamedTuple, (start, lower, upper))
        _check_box(something(start, COV_START), something(lower, COV_LOWER), something(upper, COV_UPPER))
    end
    reltol === nothing || (reltol = _check_positive("reltol", reltol))
    return PairwiseCensored(maxdist, pairs, _check_count("maxlag", maxlag, 0), start, lower, upper, _check_positive("σ²", σ²),
        _check_positive("threshold_clamp", threshold_clamp), _check_count("maxiters", maxiters, 1), reltol,
        _check_count("nchunks", nchunks, 1), solver, adtype, given, bivariate_cdf, schedule)
end

# a start or a bound of the fit: `nothing`, 6 numbers `[c, a, α, β, δ, ν]`, or finite numbers by name
function _check_settings(name, v)
    v === nothing && return nothing
    if v isa NamedTuple
        all(x -> x isa Real && !(x isa Bool) && isfinite(x), values(v)) ||
            throw(ArgumentError("$name must be finite numbers by name, got $(repr(v))"))
        return map(Float64, v)
    end
    return _check_vector6(name, v)
end

function _check_box(start, lower, upper)
    all(lower .<= upper) || throw(ArgumentError("lower must not exceed upper"))
    all(lower .<= start .<= upper) ||
        throw(ArgumentError("start must lie within [lower, upper]; start = $start, lower = $lower, upper = $upper"))
    return nothing
end

# the pair design of an estimator
_pair_design(e::PairwiseCensored) = something(e.pairs, AllPairs(e.maxdist))

# the start and bounds `[c, a, α, β, δ, ν]` of the fit of a `GneitingMatern`: those of the estimator, else the codepaper's
function _gneiting_settings(e::PairwiseCensored)
    start, lower, upper = _gneiting_vector(e.start, COV_START), _gneiting_vector(e.lower, COV_LOWER),
    _gneiting_vector(e.upper, COV_UPPER)
    _check_box(start, lower, upper)
    return start, lower, upper
end

_gneiting_vector(::Nothing, default) = copy(default)
_gneiting_vector(v::Vector{Float64}, _) = copy(v)
function _gneiting_vector(v::NamedTuple, default)
    names = keys(default_start(GneitingMatern))
    issubset(keys(v), names) || throw(ArgumentError(
        "the parameters of a GneitingMatern are $(join(names, ", ")); got $(join(keys(v), ", "))"))
    return [get(v, n, default[k]) for (k, n) in enumerate(names)]
end

"""
    default_covariance_solver()

Return the codepaper's solver of the covariance fit, `LBFGS(linesearch = BackTracking())` from OptimizationOptimJL.
"""
default_covariance_solver() = _default_covariance_solver(OptimJLBackend())

# the tag of the OptimizationOptimJL extension, which adds the method of `_default_covariance_solver` for it
struct OptimJLBackend end

_default_covariance_solver(_) = throw(ArgumentError(
    "PairwiseCensored(solver = nothing) is LBFGS(linesearch = BackTracking()): load OptimizationOptimJL " *
    "(`using OptimizationOptimJL`) or StochasticWeatherGenerators, or pass `solver =`"))

# the largest distance between paired sites
_maxdist(e::PairwiseCensored, h) = _maxdist(_pair_design(e), h)

# ---------------------------------------------------------------- the samplers

"""
    ForwardSampler()

The sampler of the latent field of the codepaper: each day is drawn given its `lag` previous days, from the first day to the last.

See [`simulate_latent_field`](@ref).
"""
struct ForwardSampler end

"""
    GibbsSampler(; sweeps = 3)

The forward draw of [`ForwardSampler`](@ref), then `sweeps` Gibbs sweeps that redraw each day given its `lag` previous and
`lag` next days.

See [`simulate_latent_field_gibbs`](@ref).
"""
struct GibbsSampler
    sweeps::Int
    GibbsSampler(sweeps) = new(_check_count("sweeps", sweeps, 1))
end
GibbsSampler(; sweeps=3) = GibbsSampler(sweeps)

# ---------------------------------------------------------------- the dependence

"""
    ConditionalField(structure = GneitingMatern; lag = 10, sampler = ForwardSampler(), season = 0, by = :pooled,
                     switch = :carryover, estimator = PairwiseCensored(), threshold = :pdry, ties = :none, resolution = 0.1,
                     clamp = 1e-6, distances = nothing)

The dependence of the amounts of a [`Rain`](@ref Blocks.Rain) block through a latent Gaussian field conditioned on the occurrence.

A site is wet on a day when its latent value is above `Φ⁻¹(pdry)`, `pdry` the dry probability of the occurrence given the
previous days, and its amount is the quantile of its margin at the level the value has above that threshold. The field has
the covariance `structure` between sites and days. The `sampler` draws it: [`ForwardSampler()`](@ref ForwardSampler) draws
a day given its `lag` previous days, and [`GibbsSampler(sweeps = 3)`](@ref GibbsSampler) then redraws each day given its
`lag` previous and `lag` next days. The `estimator` fits `structure = GneitingMatern` from the amounts; a `GneitingMatern`
instance is used as it is, with `estimator = nothing`. `ties = :jitter` breaks the ties of rounded small amounts of a
[`Spliced`](@ref Blocks.Spliced) body with a jitter of step `resolution`, `clamp` bounds the level of an amount in
`[clamp, 1 - clamp]`, and `distances` is the D×D matrix of distances in km in the order of the stations, by default from
their coordinates.

`season` and `by` let the covariance change: each of its six parameters is a trigonometric curve of degree `season` in the
day of the year (0, the default, is a constant), one for all the days (`by = :pooled`) or one per regime (`by = :regime`),
on the link onto the bounds of the estimator. A pair of days is fitted with the covariance of its later day, and a day is
drawn with its own (see [`SeasonalFieldParams`](@ref)). `switch` is what the sampler does at a change of regime: `:carryover`
keeps the previous days, and `:transport` moves them by the optimal transport map between the laws of the two regimes.
"""
struct ConditionalField{S,E} <: Blocks.AbstractDependence
    structure::S
    lag::Int
    sampler::Union{ForwardSampler,GibbsSampler}
    season::Int
    by::Symbol
    switch::Symbol
    estimator::E
    threshold::Symbol
    ties::Symbol
    resolution::Float64
    clamp::Float64
    distances::Union{Nothing,Matrix{Float64}}
end

function ConditionalField(structure=GneitingMatern; lag=10, sampler=ForwardSampler(), season=0, by=:pooled,
    switch=:carryover, estimator=structure isa Type ? PairwiseCensored() : nothing, threshold=:pdry, ties=:none,
    resolution=0.1, clamp=1e-6, distances=nothing)
    season = _check_count("season", season, 0)
    by in (:pooled, :regime) || throw(ArgumentError("by must be :pooled or :regime, got $(repr(by))"))
    switch in (:carryover, :transport) || throw(ArgumentError("switch must be :carryover or :transport, got $(repr(switch))"))
    switch === :transport && by !== :regime && throw(ArgumentError(
        "switch = :transport moves the field at a change of regime: it needs by = :regime, got by = $(repr(by))"))
    if structure isa Type
        structure === GneitingMatern ||
            throw(ArgumentError("the structure must be GneitingMatern or an instance of it, got $(repr(structure))"))
        estimator isa PairwiseCensored || throw(ArgumentError(
            "a ConditionalField that fits its structure needs estimator = PairwiseCensored(…), got $(repr(estimator))"))
        _check_estimator(estimator)
    else
        structure isa GneitingMatern ||
            throw(ArgumentError("the structure must be GneitingMatern or an instance of it, got $(repr(structure))"))
        _check_structure(structure)
        estimator === nothing || throw(ArgumentError(
            "a ConditionalField with a given structure is not fitted: its estimator must be nothing, got $(repr(estimator))"))
        season == 0 && by === :pooled || throw(ArgumentError(
            "a given structure is one stationary covariance: it needs season = 0 and by = :pooled, got season = $season, " *
            "by = $(repr(by))"))
    end
    sampler isa Union{ForwardSampler,GibbsSampler} ||
        throw(ArgumentError("sampler must be ForwardSampler() or GibbsSampler(…), got $(repr(sampler))"))
    threshold === :pdry || throw(ArgumentError("threshold must be :pdry, got $(repr(threshold))"))
    ties in (:none, :jitter) || throw(ArgumentError("ties must be :none or :jitter, got $(repr(ties))"))
    (clamp isa Real && !(clamp isa Bool) && 0 < clamp < 0.5) ||
        throw(ArgumentError("clamp must be in (0, 0.5), got $(repr(clamp))"))
    distances === nothing || (distances = _check_distances(distances))
    return ConditionalField(structure, _check_count("lag", lag, 0), sampler, season, by, switch, estimator, threshold, ties,
        _check_positive("resolution", resolution), Float64(clamp), distances)
end

# whether the covariance of a field changes with the regime or the season
_varying(c::ConditionalField) = c.season > 0 || c.by === :regime

# the estimator of a ConditionalField: the likelihood given the occurrence, on all the pairs within a distance, and the
# start and bounds of a GneitingMatern
function _check_estimator(e::PairwiseCensored)
    e.given === :none && throw(ArgumentError(
        "a ConditionalField is conditioned on the occurrence of the rain block: its estimator needs given = :occurrence " *
        "(or nothing), got given = :none"))
    e.schedule === :stepwise && throw(ArgumentError(
        "a ConditionalField fits its six parameters in one step: its estimator needs schedule = :joint (or nothing), " *
        "got schedule = :stepwise"))
    e.pairs === nothing || e.pairs isa AllPairs || throw(ArgumentError(
        "a ConditionalField scores all the pairs within a distance: its estimator needs pairs = AllPairs(…) (or nothing), " *
        "got $(repr(e.pairs))"))
    e.σ² == 1 || throw(ArgumentError(
        "the field of a ConditionalField has unit variance: its estimator needs σ² = 1, got σ² = $(e.σ²)"))
    _gneiting_settings(e)
    return e
end

# a given structure must be a covariance of the Gneiting class
function _check_structure(m::GneitingMatern)
    all(isfinite, (m.σ², m.c, m.a, m.α, m.β, m.δ, m.ν)) ||
        throw(ArgumentError("the parameters of the GneitingMatern must be finite, got $m"))
    (m.σ² > 0 && m.c > 0 && m.a > 0 && m.ν > 0) ||
        throw(ArgumentError("σ², c, a and ν of the GneitingMatern must be positive, got $m"))
    (0 < m.α <= 1 && 0 <= m.β <= 1 && m.δ >= 0) ||
        throw(ArgumentError("α of the GneitingMatern must be in (0, 1], β in [0, 1] and δ nonnegative, got $m"))
    m.σ² == 1 || throw(ArgumentError(
        "the field of a ConditionalField has unit variance: its GneitingMatern needs σ² = 1, got $m"))
    return m
end

# ---------------------------------------------------------------- the fitted field

"""
    ConditionalFieldParams

The fitted field of a [`ConditionalField`](@ref): its `structure` at the site `distances`, the `lag` of the sampler and the
composite loglikelihood `loglik` with the number of pairs at lag 0 and at the other lags in `npairs`.

`regressions` caches the regression of a day on its past, `two_sided` the regressions of the Gibbs sampler on both sides
(built at their first use), and `start`, `converged` and `iterations` record the fit.
"""
struct ConditionalFieldParams{M}
    structure::M
    distances::Matrix{Float64}
    lag::Int
    regressions::Vector{Tuple{Matrix{Float64},Matrix{Float64}}}
    two_sided::_TwoSidedCache{Float64}
    loglik::Float64
    converged::Bool
    iterations::Int
    npairs::NTuple{2,Int}
    start::Vector{Float64}
end

function ConditionalFieldParams(structure, distances::AbstractMatrix, lag::Integer; loglik=NaN, converged=true, iterations=0,
    npairs=(0, 0), start=Float64[structure.c, structure.a, structure.α, structure.β, structure.δ, structure.ν])
    h = Matrix{Float64}(distances)
    return ConditionalFieldParams(structure, h, Int(lag), _regressions(structure, h, lag),
        _TwoSidedCache(Matrix{Float64}[]), Float64(loglik), Bool(converged), Int(iterations),
        (Int(npairs[1]), Int(npairs[2])), Vector{Float64}(start))
end

# ---------------------------------------------------------------- the amount-dependence protocol

Blocks.amount_dependence(::ConditionalField) = true
Blocks.needs_pdry(::ConditionalField) = true
Blocks.dependence_likelihood_kind(c::ConditionalField) = c.structure isa Type ? :composite : :conditional
Blocks.dependence_capabilities(::ConditionalField) = (sequential_only=true, approximate_conditional=true)
Blocks.memory(c::ConditionalField) = c.lag

# the D×D distances of a field: those of the spec, else those of the coordinates of the data
function _field_distances(c::ConditionalField, data, D::Integer)
    if c.distances === nothing
        SWGC.coords(data) === nothing && throw(ArgumentError(
            "ConditionalField needs the coordinates of the stations (the columns LAT and LON) or " *
            "`ConditionalField(distances = …)`"))
        h = SWGC.distances(data)
        ij = _colocated(h)
        ij === nothing || throw(ArgumentError(
            "the stations $(SWGC.stations(data)[ij[1]]) and $(SWGC.stations(data)[ij[2]]) have the same coordinates: the " *
            "field of two stations at one place is singular"))
    else
        h = c.distances
    end
    size(h) == (D, D) || throw(ArgumentError(
        "the distances of the ConditionalField have size $(size(h, 1))×$(size(h, 2)), but the data has $D stations: " *
        "they must be the $D×$D matrix in the order of the stations"))
    return h
end

function Blocks.check_amount_dependence(c::ConditionalField, rain, data)
    rain.amount === nothing && throw(ArgumentError(
        "ConditionalField ties the amounts of a Rain block, which has no amount: give it one, " *
        "e.g. Rain(amount = Spliced(…), copula = ConditionalField())"))
    c.ties === :jitter && !(rain.amount isa Blocks.Spliced) && throw(ArgumentError(
        "ConditionalField(ties = :jitter) needs Rain(amount = Spliced(…)), got a $(nameof(typeof(rain.amount)))"))
    data === nothing || _field_distances(c, data, length(SWGC.stations(data)))
    return nothing
end

# the latent value of each wet amount from its level `U`, `NaN` where dry, with a dry probability that leaves room
# above the threshold
function _latent_values(U, wet, pdry, clamp)
    too_high = wet .& (pdry .>= 1 - 1e-12)
    pdry = copy(pdry)
    if any(too_high)
        @warn "ConditionalField: $(count(too_high)) wet site-days have a dry probability of 1 - 1e-12 or more; " *
              "it is set to 1 - 1e-10 in the latent field"
        pdry[too_high] .= 1 - 1e-10
    end
    X = [wet[s, n] ? censored_latent(U[s, n], pdry[s, n]; clamp) : NaN for s in axes(U, 1), n in axes(U, 2)]
    return X, pdry
end

function Blocks.fit_amount_dependence(c::ConditionalField, ctx::Blocks.FitContext, a::Blocks.AmountFitData)
    h = _field_distances(c, ctx.data, size(a.RR, 1))
    est = something(c.estimator, PairwiseCensored())
    days = a.days
    U = Blocks.pit(a; ties=c.ties, rng=ctx.rng, resolution=c.resolution)[:, days]
    X, pdry = _latent_values(U, a.wet[:, days], a.pdry[:, days], c.clamp)
    threshold = quantile.(Normal(), pdry)
    maxdist = _maxdist(est, h)
    pairs_u0, pairs_u = _near_pairs(h, maxdist)
    npairs = (length(pairs_u0), length(pairs_u))
    bivariate_cdf = something(est.bivariate_cdf, :tsay_ke)
    if c.estimator === nothing
        m = c.structure
        loglik = pairwise_loglikelihood(m, X, clamp.(threshold, -est.threshold_clamp, est.threshold_clamp), h;
            maxdist, maxlag=est.maxlag, nchunks=est.nchunks, bivariate_cdf)
        return ConditionalFieldParams(m, h, c.lag; loglik, converged=true, iterations=0, npairs)
    end
    solver = _fit_option(est.solver === nothing ? default_covariance_solver() : est.solver, "solver")
    adtype = _fit_option(est.adtype === nothing ? ADTypes.AutoForwardDiff() : est.adtype, "adtype")
    start, lower, upper = _gneiting_settings(est)
    m, info = fit_covariance(X, threshold, h, start; lower, upper, maxiters=est.maxiters, maxdist, maxlag=est.maxlag, σ²=est.σ²,
        threshold_clamp=est.threshold_clamp, solver, reltol=est.reltol, adtype, nchunks=est.nchunks, bivariate_cdf,
        return_info=true)
    _varying(c) || return ConditionalFieldParams(m, h, c.lag; info.loglik, info.converged, info.iterations, npairs, start)
    # the covariance per regime or season, from the stationary fit of all the days
    F = _FieldData(X, threshold, h; maxdist, maxlag=est.maxlag, threshold_clamp=est.threshold_clamp, nchunks=est.nchunks,
        bivariate_cdf)
    return _fit_seasonal_field(c, F, a.z[days], a.n2t[days], a.K, m, lower, upper, h, npairs; solver, adtype,
        maxiters=est.maxiters, reltol=est.reltol)
end

# the solver or backend of a fit, or the error of one that was not saved
function _fit_option(x, what)
    x isa Blocks.Unsaved && throw(ArgumentError(
        "the $what of the PairwiseCensored estimator was not saved with the generator ($(x.code)); " *
        "pass it again, e.g. `PairwiseCensored(; $what = $(x.code))`"))
    return x
end

# the level of the amount of a wet site with latent value `x`: the part of the law above its threshold that `x` reaches. A
# site wet with a dry probability of 1 has its threshold clamped to 6 in the sampler.
function _level(x, pdry)
    return censored_level(x, pdry >= 1 ? cdf(Normal(), 6.0) : pdry)
end

# the latent field of the occurrence `Y` drawn by the sampler
_draw_field(rng, ::ForwardSampler, θ::ConditionalFieldParams, Y, pdry) =
    simulate_latent_field(rng, θ.structure, θ.distances, Y, pdry; lag=θ.lag, regressions=θ.regressions)
_draw_field(rng, s::GibbsSampler, θ::ConditionalFieldParams, Y, pdry) =
    simulate_latent_field_gibbs(rng, θ.structure, θ.distances, Y, pdry; lag=θ.lag, sweeps=s.sweeps, regressions=θ.regressions,
        two_sided=θ.two_sided)
_draw_field(rng, c::ConditionalField, θ::ConditionalFieldParams, Y, s::Blocks.AmountSimData) =
    _draw_field(rng, c.sampler, θ, Y, s.pdry)

# θ: a ConditionalFieldParams, or a SeasonalFieldParams (seasonal_field.jl)
function Blocks.simulate_amount_levels!(rng::AbstractRNG, U::AbstractMatrix{Float64}, c::ConditionalField, θ,
    s::Blocks.AmountSimData)
    s.pdry === nothing && throw(ArgumentError("ConditionalField needs the dry probabilities of the occurrence"))
    Y = s.O[:, s.M+1:end]
    if s.noise isa AbstractMatrix{<:Real}
        size(s.noise) == size(U) ||
            throw(DimensionMismatch("the amount noise is $(size(s.noise)) for $(size(U, 1)) stations and $(size(U, 2)) days"))
        X = s.noise
    else
        X = _draw_field(s.noise isa AbstractRNG ? s.noise : rng, c, θ, Y, s)
    end
    for n in axes(U, 2), i in axes(U, 1)
        U[i, n] = Y[i, n] ? _level(X[i, n], s.pdry[i, n]) : NaN
    end
    return U
end

Blocks.dependence_correlation(θ::ConditionalFieldParams; lag=0, kw...) = covariance(θ.structure, θ.distances, lag)

Blocks.cov!(C, m::GneitingMatern, θ, h; lag::Integer=0, vars=nothing) = copyto!(C, covariance(m, h, lag))

# one step of the sampler: the day `x` given the `past` days (columns, the most recent first) within `lower` and `upper`
function Blocks.draw!(rng::AbstractRNG, x::AbstractVector{<:Real}, θ::ConditionalFieldParams, past::AbstractMatrix{<:Real};
    lower=fill(-Inf, length(x)), upper=fill(Inf, length(x)))
    m = min(size(past, 2), θ.lag)
    W, Σ = θ.regressions[m+1]
    μ = W * vec(past[:, 1:m])
    x .= vec(TruncatedMVN.sample(rng, TruncatedMVNormal(μ, Σ, lower, upper), 1))
    return x
end
