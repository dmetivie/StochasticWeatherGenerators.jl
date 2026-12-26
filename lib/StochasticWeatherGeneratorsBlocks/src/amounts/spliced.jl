# Spliced: the amount part of a Rain block, a body on `[a, at]` with a seasonal probability and a seasonal tail above `at`.

"""
    SplicedDistribution(p, body, tail, at)

The law of a wet-day amount: `body` (on `[minimum(body), at]`) with probability `p`, `at + tail` otherwise.
"""
struct SplicedDistribution{P<:Real,B,T} <: ContinuousUnivariateDistribution
    p::P
    body::B
    tail::T
    at::Float64
end

_body_cdf(b::Uniform, r) = clamp((r - b.a) / (b.b - b.a), 0, 1)
_body_cdf(b, r) = cdf(b, r)
_body_quantile(b::Uniform, q, p) = b.a + (b.b - b.a) * q / p
_body_quantile(b, q, p) = quantile(b, q / p)

Distributions.cdf(d::SplicedDistribution, r::Real) =
    r <= d.at ? d.p * _body_cdf(d.body, r) : d.p + (1 - d.p) * cdf(d.tail, r - d.at)
Distributions.quantile(d::SplicedDistribution, q::Real) =
    q <= d.p ? _body_quantile(d.body, q, d.p) : d.at + quantile(d.tail, (q - d.p) / (1 - d.p))
Distributions.logpdf(d::SplicedDistribution, r::Real) =
    r <= d.at ? log(d.p) + logpdf(d.body, r) : log1p(-d.p) + logpdf(d.tail, r - d.at)
Distributions.minimum(d::SplicedDistribution) = minimum(d.body)
Distributions.maximum(d::SplicedDistribution) = d.at + maximum(d.tail)
Base.rand(rng::AbstractRNG, d::SplicedDistribution) = quantile(d, rand(rng))

"""
    Spliced(body, tail; at, weight = nothing, pool = nothing)

The amount part of a [`Rain`](@ref): a wet-day amount lies in `body`, a distribution on `[a, at]`, with the seasonal
probability `weight`, and above `at` it follows `tail`, a [`Seasonal`](@ref) law of the excess over `at`.

`tail` can be a distribution family, as in `Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)`. `weight = nothing` is a
[`SeasonalProbability`](@ref) of the degree of the tail. `pool = NearestSites(…)` fits the weight and the tail of a dry
(regime, station) cell on its amounts of at least `a` and those of its nearest stations on the same days
([`NearestSites`](@ref)); the loglikelihood counts the station's own amounts only. Its estimator is the NamedTuple
`(tail = MaximumLikelihood(…), weight = MaximumLikelihood() or LogitLeastSquares())`.
"""
struct Spliced{B,T,W} <: AbstractPart
    body::B
    tail::T
    at::Float64
    weight::W
    pool::Union{Nothing,NearestSites}
end

function Spliced(body::ContinuousUnivariateDistribution, tail; at::Real, weight = nothing, pool = nothing)
    tail isa Type{<:Distribution} && (tail = Seasonal(tail))
    tail isa Seasonal || throw(ArgumentError(
        "tail must be a distribution family or a Seasonal(…), got $(repr(tail))"))
    weight === nothing && (weight = SeasonalProbability(season = tail.season isa Int ? tail.season : 1))
    weight isa SeasonalProbability || throw(ArgumentError(
        "weight must be a SeasonalProbability(…) or nothing, got $(repr(weight))"))
    (isfinite(at) && at > 0) || throw(ArgumentError("at must be positive, got $at"))
    Distributions.partype(body) === Float64 || throw(ArgumentError(
        "the body must have Float64 parameters (its lower bound is compared with the amounts), got $(repr(body))"))
    minimum(body) >= 0 || throw(ArgumentError("the body must lie on positive amounts, but its minimum is $(minimum(body))"))
    maximum(body) == at || throw(ArgumentError("the body must end at `at` = $at, but its maximum is $(maximum(body))"))
    return Spliced(body, tail, Float64(at), weight, _check_pool(pool, "Spliced"))
end

_pooled(m::Spliced) = m.pool !== nothing

"""
    SplicedParams

The fitted amounts of a [`Spliced`](@ref) part: coefficients of the probability `weight` (K×D×nw) and of the `tailcoef`
(K×D×ntail), the `tails` models, the pooled starts, the cached probabilities `p` and laws (K×T×D), and the `fallback`
cells that copy their station's fit.
"""
struct SplicedParams{M,L}
    weight::Array{Float64,3}
    tails::Matrix{M}
    tailcoef::Array{Float64,3}
    pooled::Union{Nothing,Matrix{Float64}}
    p::Array{Float64,3}
    laws::Array{L,3}
    fallback::Vector{Tuple{Int,Int}}
end

# the number of coefficients of the probability of the body and of the tail of `m`
_nweight(m::Spliced) = 2m.weight.season + 1

# the tail model of `m` over a period `T`, with the coefficients `coef` when given
_tail_model(m::Spliced, T::Integer, coef = nothing) = coef === nothing ?
    SPSM.SmoothDistribution(m.tail.family, T; K = 1, season = m.tail.season) :
    SPSM.SmoothDistribution(m.tail.family, T; K = 1, season = m.tail.season, init = Vector{Float64}(coef))

# the tail models, the probabilities of the body (K×T×D) and the laws (K×T×D) from the coefficients
function _spliced_caches(m::Spliced, weight::Array{Float64,3}, tailcoef::Array{Float64,3}, T::Integer)
    K, D = size(weight, 1), size(weight, 2)
    fam = _tail_model(m, T).family
    design = SPSM.PeriodicDesign(fam.spec, 1:T)
    X = SPSM.design_matrix(SPSM.TrigBasis(T, m.weight.season), 1:T)
    tails = [_tail_model(m, T, view(tailcoef, k, s, :)) for k in 1:K, s in 1:D]
    tail_t = [SPSM.distributions(fam, design, Vector{Float64}(view(tailcoef, k, s, :))) for k in 1:K, s in 1:D]
    p = Array{Float64}(undef, K, T, D)
    for k in 1:K, s in 1:D
        p[k, :, s] = logistic.(X * view(weight, k, s, :))
    end
    laws = [SplicedDistribution(p[k, t, s], m.body, tail_t[k, s][t], m.at) for k in 1:K, t in 1:T, s in 1:D]
    return tails, p, laws
end

# fit of the amount part: the probability of the body and the tail of each station and regime on the wet days of `F`,
# and the cached laws
function _fit_amounts(m::Spliced, est::NamedTuple, ctx::FitContext, RR::Matrix{Float64}, F::AbstractUnitRange)
    _soft(ctx) && return _fit_amounts_soft(m, est, ctx, RR, F)
    D, K, T = size(RR, 1), ctx.K, ctx.T
    solver = _solver(ctx)
    a, at, tail, nw, n2t = Float64(minimum(m.body)), m.at, m.tail, _nweight(m), ctx.n2t
    te, we = est.tail, est.weight
    init = _init_coefficients(tail, te)
    _tail_solver(tail, te, solver)    # a missing or unsaved solver is refused before the threads start
    ntail = length(init)
    stations = SWGC.stations(ctx.data)
    wet = [Int[n for n in F if RR[s, n] >= a && RR[s, n] > 0] for s in 1:D]
    nbelow = sum(count(n -> 0 < RR[s, n] < a, F) for s in 1:D)
    nbelow > 0 && @warn "Rain $(ctx.name): $nbelow positive amount(s) below $a are left out of the amounts"
    # without a pool every station needs two amounts; with one, a station is refused only if a cell falls back to it
    too_few(s) = ArgumentError("station $(stations[s]) has $(length(wet[s])) wet day(s): too few to fit amounts")
    if m.pool === nothing
        for s in 1:D
            length(wet[s]) >= 2 || throw(too_few(s))
        end
    end
    # the tail fitted to the excesses over `at` of the amounts `r` seen at `t`, those with `above`
    fit_tail(r, t, above, start, maxiters; shrink = nothing) =
        first(_fit_tail(tail, te, r[above] .- at, t[above], start, T; maxiters, solver, shrink))
    # the fits of each station over all its regimes: the probability of the body by maximum likelihood, and the tail
    # with `pooled_maxiters`; each regime starts from them, and is pulled toward them by the shrinkage
    wpooled = we isa MaximumLikelihood ? Vector{Vector{Float64}}(undef, D) : nothing
    pooled = te.pooled_maxiters === nothing ? nothing : Matrix{Float64}(undef, D, ntail)
    Threads.@threads for s in 1:D
        r, t = RR[s, wet[s]], n2t[wet[s]]
        wpooled === nothing || (wpooled[s] = _fit_weight(we, r, t, T, m.weight.season; at))
        pooled === nothing || (pooled[s, :] = fit_tail(r, t, r .> at, init, te.pooled_maxiters))
    end
    start(s) = pooled === nothing ? init : pooled[s, :]
    sw = _shrinkage_weights(tail, te)
    shrink(s) = sw === nothing ? nothing : _Shrinkage(sw, pooled[s, :])
    cells = [Int[n for n in wet[s] if ctx.z[n] == k] for k in 1:K, s in 1:D]
    # the amounts of each cell and their days, with those of the nearest stations for a dry cell when `m.pool` is given
    amounts = [(RR[s, cells[k, s]], cells[k, s]) for k in 1:K, s in 1:D]
    npooled = m.pool === nothing ? nothing : ones(Int, K, D)
    if m.pool !== nothing
        days = [Int[n for n in F if ctx.z[n] == k] for k in 1:K]
        dist = _site_distances(ctx.data)
        for s in 1:D, k in 1:K
            v, from, _, ns = pooled_values(m.pool, RR, s, days[k], y -> y >= a && y > 0, dist)
            amounts[k, s] = (v, from)
            length(v) >= 2 && (npooled[k, s] = ns)
        end
    end
    weight, tailcoef = zeros(K, D, nw), zeros(K, D, ntail)
    Threads.@threads for I in CartesianIndices((K, D))
        k, s = Tuple(I)
        r, from = amounts[k, s]
        length(r) < 2 && continue
        t = n2t[from]
        weight[k, s, :] = _fit_body(m.weight, we, r, t, T, at, wpooled === nothing ? nothing : wpooled[s])
        tailcoef[k, s, :] = fit_tail(r, t, r .> at, start(s), te.maxiters; shrink = shrink(s))
    end
    # a cell with fewer than two wet amounts takes the fit of its station over all regimes (D10)
    fallback = Tuple{Int,Int}[(k, s) for s in 1:D for k in 1:K if length(first(amounts[k, s])) < 2]
    allfit = Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}()
    for (k, s) in fallback
        @warn "Rain $(ctx.name): regime $k has $(length(cells[k, s])) wet day(s) at station $(stations[s]); " *
              "the amounts of all regimes are used for it"
        if !haskey(allfit, s)
            length(wet[s]) >= 2 || throw(too_few(s))
            r, t = RR[s, wet[s]], n2t[wet[s]]
            allfit[s] = (wpooled === nothing ? _fit_weight(we, r, t, T, m.weight.season; at) : wpooled[s],
                pooled === nothing ? fit_tail(r, t, r .> at, init, te.maxiters) : pooled[s, :])
        end
        weight[k, s, :], tailcoef[k, s, :] = allfit[s]
    end
    tails, p, laws = _spliced_caches(m, weight, tailcoef, T)
    ll, nobs = 0.0, 0
    for s in 1:D, k in 1:K
        for n in cells[k, s]
            ll += logpdf(laws[k, n2t[n], s], RR[s, n])
        end
        nobs += length(cells[k, s])
    end
    return SplicedParams(weight, tails, tailcoef, pooled, p, laws, fallback), ll, nobs, K * D * (nw + ntail), npooled
end

# fit of the amount part with the posterior weights of the regimes: each cell (regime, station) is fitted to every wet
# amount of its station, weighted by the posterior probability of the regime on that day; its log-likelihood is the
# expected complete one
function _fit_amounts_soft(m::Spliced, est::NamedTuple, ctx::FitContext, RR::Matrix{Float64}, F::AbstractUnitRange)
    m.pool === nothing || throw(ArgumentError("decode = Posterior() fits a Spliced amount without a pool"))
    D, K, T, W = size(RR, 1), ctx.K, ctx.T, ctx.W
    solver = _solver(ctx)
    a, at, tail, nw, n2t = Float64(minimum(m.body)), m.at, m.tail, _nweight(m), ctx.n2t
    te, we = est.tail, est.weight
    init = _init_coefficients(tail, te)
    _tail_solver(tail, te, solver)
    ntail = length(init)
    stations = SWGC.stations(ctx.data)
    wet = [Int[n for n in F if RR[s, n] >= a && RR[s, n] > 0] for s in 1:D]
    nbelow = sum(count(n -> 0 < RR[s, n] < a, F) for s in 1:D)
    nbelow > 0 && @warn "Rain $(ctx.name): $nbelow positive amount(s) below $a are left out of the amounts"
    for s in 1:D
        length(wet[s]) >= 2 ||
            throw(ArgumentError("station $(stations[s]) has $(length(wet[s])) wet day(s): too few to fit amounts"))
    end
    fit_tail(r, t, w, above, start, maxiters; shrink = nothing) = first(_fit_tail(tail, te, r[above] .- at, t[above],
        start, T; maxiters, solver, shrink, w = w === nothing ? nothing : w[above]))
    wpooled = we isa MaximumLikelihood ? Vector{Vector{Float64}}(undef, D) : nothing
    pooled = te.pooled_maxiters === nothing ? nothing : Matrix{Float64}(undef, D, ntail)
    Threads.@threads for s in 1:D
        r, t = RR[s, wet[s]], n2t[wet[s]]
        wpooled === nothing || (wpooled[s] = _fit_weight(we, r, t, T, m.weight.season; at))
        pooled === nothing || (pooled[s, :] = fit_tail(r, t, nothing, r .> at, init, te.pooled_maxiters))
    end
    start(s) = pooled === nothing ? init : pooled[s, :]
    sw = _shrinkage_weights(tail, te)
    shrink(s) = sw === nothing ? nothing : _Shrinkage(sw, pooled[s, :])
    # the days of each cell, those of positive weight, and their weights
    days = [Int[n for n in wet[s] if W[n, k] > 0] for k in 1:K, s in 1:D]
    weight, tailcoef = zeros(K, D, nw), zeros(K, D, ntail)
    Threads.@threads for I in CartesianIndices((K, D))
        k, s = Tuple(I)
        w = W[days[k, s], k]
        sum(w) < 2 && continue
        r, t = RR[s, days[k, s]], n2t[days[k, s]]
        weight[k, s, :] = _fit_body(m.weight, we, r, t, T, at, wpooled === nothing ? nothing : wpooled[s]; weights = w)
        tailcoef[k, s, :] = fit_tail(r, t, w, r .> at, start(s), te.maxiters; shrink = shrink(s))
    end
    # a cell of total weight below two takes the fit of its station over all regimes
    fallback = Tuple{Int,Int}[(k, s) for s in 1:D for k in 1:K if sum(W[days[k, s], k]) < 2]
    for (k, s) in fallback
        @warn "Rain $(ctx.name): regime $k has a total weight of $(round(sum(W[days[k, s], k]); sigdigits = 3)) at " *
              "station $(stations[s]); the amounts of all regimes are used for it"
        r, t = RR[s, wet[s]], n2t[wet[s]]
        weight[k, s, :] = wpooled === nothing ? _fit_weight(we, r, t, T, m.weight.season; at) : wpooled[s]
        tailcoef[k, s, :] = pooled === nothing ? fit_tail(r, t, nothing, r .> at, init, te.maxiters) : pooled[s, :]
    end
    tails, p, laws = _spliced_caches(m, weight, tailcoef, T)
    ll = 0.0
    for s in 1:D, k in 1:K, n in days[k, s]
        ll += W[n, k] * logpdf(laws[k, n2t[n], s], RR[s, n])
    end
    return SplicedParams(weight, tails, tailcoef, pooled, p, laws, fallback), ll, sum(length, wet), K * D * (nw + ntail),
        nothing
end

# the cells (regime, station) of a fitted spliced amount beyond the guard `g`: a tail shape `ξ` above `g.ξmax`, or a
# quantile of level `1 - g.p` above `g.qmax`, on some day
function _tail_flags(m::Spliced, sp::SplicedParams, g::TailGuard, ids)
    K, T, D = size(sp.laws)
    hasξ = :ξ in _family_names(m.tail.family)
    out = (regime = Int[], station = String[], ξ = Float64[], q = Float64[])
    for s in 1:D
        ξs = hasξ ? _tail_curve(sp, :ξ, s) : nothing
        for k in 1:K
            ξ = hasξ ? maximum(ξs[k, :]) : NaN
            q = maximum(quantile(sp.laws[k, t, s], 1 - g.p) for t in 1:T)
            if (hasξ && ξ > g.ξmax) || q > g.qmax
                push!(out.regime, k), push!(out.station, string(ids[s])), push!(out.ξ, ξ), push!(out.q, q)
            end
        end
    end
    return out
end
