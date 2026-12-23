# A ConditionalField whose covariance changes with the regime (`by = :regime`) and smoothly with the day of the year
# (`season`, a trigonometric degree): each parameter θ ∈ (c, a, α, β, δ, ν) of group g is θ_g(t) = link⁻¹(B(t) β_g),
# with B the basis of `season_basis(season)` and the link onto the bounds of the estimator, as the parameters of the
# regimes and of the margins.
#
# The fit scores each pair of days with the covariance of its later day, by the pairwise likelihood of the codepaper given
# the occurrence. The likelihood is then the sum over the groups of the pairs whose later day is in the group, and the
# coefficients of each group are fitted apart, from the stationary fit of all the days. The forward sampler draws day n
# from its regression on the `lag` previous days with the covariance of day n; with `switch = :transport`, the last `lag`
# days are first moved by the optimal transport map between the stationary laws of the two regimes at a change of regime.
# The Gibbs sweeps redraw day n from its regression on the days on both sides, with the covariance of day n.

const _GM_NAMES = (:c, :a, :α, :β, :δ, :ν)

# the number of days of the year where the transport maps between the regimes are taken, as the nodes of MSTWeatherGen
const TRANSPORT_NODES = 12

# ---------------------------------------------------------------- the parametrization

# the link of a parameter fixed at `a` (lower = upper)
struct _FixedLink
    a::Float64
end
(l::_FixedLink)(η) = l.a + zero(η)

_bounded_link(lo, hi) = lo == hi ? _FixedLink(Float64(lo)) : SPSM.IntervalLink(Float64(lo), Float64(hi))

_unlink(l::SPSM.IntervalLink, θ) = log((θ - l.a) / (l.b - θ))
_unlink(::_FixedLink, θ) = 0.0

# the spec of the six parameters: the basis of `season` and the link onto `[lower, upper]`
_field_spec(season::Integer, lower, upper) = SPSM.ParamSpec(;
    (n => (Blocks.season_basis(season) => _bounded_link(lower[j], upper[j])) for (j, n) in enumerate(_GM_NAMES))...)

# the coefficients that make each parameter the constant θ[j], moved inside its bounds by 1e-3 of their width; the first
# column of a trigonometric basis is the constant
function _constant_coefficients(spec, θ, lower, upper)
    β = zeros(SPSM.ncoef(spec))
    for j in eachindex(_GM_NAMES)
        w = upper[j] - lower[j]
        β[first(SPSM.blockrange(spec, j))] = _unlink(spec.links[j], clamp(θ[j], lower[j] + 1e-3w, upper[j] - 1e-3w))
    end
    return β
end

# the structures of the coefficients β at the rows of the design matrices `design` (one per parameter)
function _structures_at(spec, design, β::AbstractVector)
    η = map(j -> design[j] * view(β, SPSM.blockrange(spec, j)), Tuple(eachindex(_GM_NAMES)))
    return [GneitingMatern(1.0, ntuple(j -> SPSM.apply_link(spec.links[j], η[j][i]), length(_GM_NAMES))...)
            for i in axes(design[1], 1)]
end

# ---------------------------------------------------------------- the pairwise likelihood of a group

# one fit: the structures at the days of the year `ts` of the later days `later`, and the index `group[n]` in `ts` of day n
struct _FieldProblem{S}
    spec::S
    ts::Vector{Int}
    design::Vector{Matrix{Float64}}
    group::Vector{Int}
    later::BitVector
end

function _FieldProblem(spec, n2t::AbstractVector{<:Integer}, later::BitVector)
    constant = all(b -> SPSM.nbasis(b) == 1, spec.bases)
    ts = constant ? [1] : sort!(unique(n2t[later]))
    position = zeros(Int, 366)
    position[ts] .= eachindex(ts)
    group = constant ? ones(Int, length(n2t)) : [later[n] ? position[n2t[n]] : 1 for n in eachindex(n2t)]
    return _FieldProblem(spec, ts, [Matrix{Float64}(SPSM.design_matrix(b, ts)) for b in spec.bases], group, later)
end

# the pairs of days whose later day is scored and has its structure in lo:hi
struct _InBatch
    later::BitVector
    group::Vector{Int}
    lo::Int
    hi::Int
end
(k::_InBatch)(n₁, n₂) = (@inbounds k.later[n₂] && k.lo <= k.group[n₂] <= k.hi)::Bool

# the index of the structure of day n in a batch that starts after `offset`
struct _Shifted
    group::Vector{Int}
    offset::Int
end
Base.getindex(g::_Shifted, n::Integer) = @inbounds g.group[n] - g.offset

# at most this many (structure, pair, lag) pair parameters are alive at once
const _BATCH_PAIRS = 2^16

# the field of a fit and what its likelihood computes once: the latent values, the clamped thresholds with their Φ and
# erf(·/√2), the site pairs, the pairs with a wet value, the lags, the chunks and the constants of Φ₂
struct _FieldData{A,F}
    X::Matrix{Float64}
    c::Matrix{Float64}
    Φc::Matrix{Float64}
    erf_c::Matrix{Float64}
    pairs_u0::Vector{Tuple{Int,Int,Float64}}
    pairs_u::Vector{Tuple{Int,Int,Float64}}
    active::A
    maxlag::Int
    nchunks::Int
    constants::F
end

function _FieldData(X, threshold, distances; maxdist, maxlag, threshold_clamp, nchunks, bivariate_cdf)
    c = clamp.(threshold, -threshold_clamp, threshold_clamp)
    pairs_u0, pairs_u = _near_pairs(distances, maxdist)
    active = _active_pair_indices(X, pairs_u0, pairs_u, maxlag)
    return _FieldData(Matrix{Float64}(X), c, cdf.(Normal(), c), erf.(c ./ sqrt(2)), pairs_u0, pairs_u, active, maxlag, nchunks,
        _cdf_constants(bivariate_cdf))
end

_pair_params(m::GneitingMatern, F::_FieldData, u) =
    _lag_pair_params(m, u == 0 ? F.pairs_u0 : F.pairs_u, u, 2^(1 - m.ν) / gamma(m.ν), F.constants)

function _batch_loglikelihood(models, F::_FieldData, keep, group)
    tasks = [Threads.@spawn(_pair_params(m, F, u)) for u in 0:F.maxlag, m in models]
    params = map(fetch, tasks)
    return _chunked_loglikelihood(params[1, :], [params[u+1, :] for u in 1:F.maxlag], F.X, F.c, F.Φc, F.erf_c, F.nchunks,
        zero(first(models).c); active_indices=F.active, group, keep)
end

# the pairwise loglikelihood given the occurrence of the pairs of days of P, with the coefficients β
function _field_loglikelihood(P::_FieldProblem, F::_FieldData, β::AbstractVector)
    models = _structures_at(P.spec, P.design, β)
    S = length(models)
    B = max(1, _BATCH_PAIRS ÷ (length(F.pairs_u0) + F.maxlag * length(F.pairs_u)))
    ℓ = zero(eltype(β))
    for lo in 1:B:S
        hi = min(lo + B - 1, S)
        ℓ += _batch_loglikelihood(view(models, lo:hi), F, _InBatch(P.later, P.group, lo, hi), _Shifted(P.group, lo - 1))
    end
    return ℓ
end

# ℓ(x), or -Inf where x leaves the domain of the special functions (a far step of the solver)
function _guarded(ℓ, x::AbstractVector{T}) where {T}
    v = try
        ℓ(x)
    catch e
        cause = e isa TaskFailedException ? e.task.exception : e
        cause isa Union{DomainError,InexactError,OverflowError} || rethrow()
        return T(-Inf)
    end
    return isfinite(v) ? v : oftype(v, -Inf)
end

# maximize the loglikelihood of P from β0 in link space; returns (β, loglik, converged, iterations)
function _fit_field_problem(P::_FieldProblem, F::_FieldData, β0::Vector{Float64}; solver, adtype, maxiters, reltol)
    ℓ(x) = _guarded(x -> _field_loglikelihood(P, F, x), x)
    l0 = ℓ(β0)
    isfinite(l0) || throw(ArgumentError("the pairwise loglikelihood is $l0 at the start of the fit of the seasonal field"))
    s = iszero(l0) ? 1.0 : abs(l0)   # the objective is about 1 at the start
    problem = OptimizationProblem(OptimizationFunction((x, _) -> -ℓ(x) / s, adtype), β0)
    sol = solve(problem, solver; maxiters, reltol)
    x, l = Vector{Float64}(sol.u), -Float64(sol.objective) * s
    iterations = Int(sol.stats.iterations)
    # a solver that ends on a worse or non-finite point leaves the start
    (isfinite(l) && l >= l0) || return (β=β0, loglik=l0, converged=false, iterations)
    return (β=x, loglik=l, converged=successful_retcode(sol), iterations)
end

# the fit of each group from the stationary structure `m0`: the regimes 1:K with `by = :regime` (a regime without days
# takes the fit of all the days), else one group of all the days
function _fit_seasonal_field(c::ConditionalField, F::_FieldData, z, n2t, K, m0::GneitingMatern, lower, upper, h,
    npairs; solver, adtype, maxiters, reltol)
    spec = _field_spec(c.season, lower, upper)
    β0 = _constant_coefficients(spec, [m0.c, m0.a, m0.α, m0.β, m0.δ, m0.ν], lower, upper)
    fit_group(later) = _fit_field_problem(_FieldProblem(spec, n2t, later), F, β0; solver, adtype, maxiters, reltol)
    G = c.by === :regime ? K : 1
    later = [c.by === :regime ? BitVector(z .== g) : trues(length(z)) for g in 1:G]
    fits = Vector{Any}(nothing, G)
    for g in 1:G
        any(later[g]) && (fits[g] = fit_group(later[g]))
    end
    if any(isnothing, fits)
        pooled = fit_group(trues(length(z)))
        for g in findall(isnothing, fits)
            fits[g] = (β=pooled.β, loglik=0.0, converged=pooled.converged, iterations=pooled.iterations)
        end
    end
    return SeasonalFieldParams(c.season, c.by, lower, upper, reduce(hcat, [f.β for f in fits]), h, c.lag;
        loglik=[f.loglik for f in fits], converged=[f.converged for f in fits], iterations=[f.iterations for f in fits],
        days=count.(later), npairs, stationary=m0)
end

# ---------------------------------------------------------------- the fitted field

# the regressions of the days of each (group, day of the year), built at their first use and shared by the threads: the
# forward regression on m previous days, the regressions on both sides, and the transport maps between the groups
struct _CellCache
    lock::ReentrantLock
    forward::Dict{Tuple{Int,Int,Int},Tuple{Matrix{Float64},Matrix{Float64}}}
    two_sided::Dict{Tuple{Int,Int},_TwoSidedCache{Float64}}
    maps::Dict{NTuple{4,Int},Matrix{Float64}}
end
_CellCache() = _CellCache(ReentrantLock(), Dict{Tuple{Int,Int,Int},Tuple{Matrix{Float64},Matrix{Float64}}}(),
    Dict{Tuple{Int,Int},_TwoSidedCache{Float64}}(), Dict{NTuple{4,Int},Matrix{Float64}}())

# the fields that define a fitted field: the others are built from them
const _SEASONAL_FIELDS = (:season, :by, :lower, :upper, :β, :distances, :lag, :loglik, :converged, :iterations, :days,
    :npairs, :stationary)

"""
    SeasonalFieldParams

The fitted field of a [`ConditionalField`](@ref) whose covariance changes with the regime (`by = :regime`) or the day of
the year (`season > 0`).

`β[:, g]` are the coefficients of group `g` (a regime, or the only group with `by = :pooled`) on the basis of `season` with
the links onto `[lower, upper]` (`[c, a, α, β, δ, ν]`); `structure(θ, k, t)` is the covariance of regime `k` on the day of
the year `t`. `loglik[g]`, `converged[g]`, `iterations[g]` and `days[g]` record the fit of group `g` on the pairs whose later
day is in it (a regime without days takes the fit of all the days, with `days[g] = 0`), `npairs` the numbers of pairs at
lag 0 and at the other lags, and `stationary` the stationary fit of all the days that started them.
"""
struct SeasonalFieldParams{S}
    season::Int
    by::Symbol
    lower::Vector{Float64}
    upper::Vector{Float64}
    β::Matrix{Float64}
    distances::Matrix{Float64}
    lag::Int
    loglik::Vector{Float64}
    converged::Vector{Bool}
    iterations::Vector{Int}
    days::Vector{Int}
    npairs::NTuple{2,Int}
    stationary::GneitingMatern{Float64,Float64}
    spec::S
    structures::Matrix{GneitingMatern{Float64,Float64}}
    cache::_CellCache
end

function SeasonalFieldParams(season::Integer, by::Symbol, lower::AbstractVector, upper::AbstractVector, β::AbstractMatrix,
    distances::AbstractMatrix, lag::Integer; loglik=fill(NaN, size(β, 2)), converged=fill(true, size(β, 2)),
    iterations=zeros(Int, size(β, 2)), days=zeros(Int, size(β, 2)), npairs=(0, 0), stationary)
    spec = _field_spec(season, lower, upper)
    size(β, 1) == SPSM.ncoef(spec) || throw(DimensionMismatch(
        "a field of season $season has $(SPSM.ncoef(spec)) coefficients per group, got $(size(β, 1))"))
    all(x -> length(x) == size(β, 2), (loglik, converged, iterations, days)) ||
        throw(DimensionMismatch("loglik, converged, iterations and days need one value per group ($(size(β, 2)))"))
    design = [Matrix{Float64}(SPSM.design_matrix(b, 1:366)) for b in spec.bases]
    B = Matrix{Float64}(β)
    structures = permutedims(reduce(hcat, [_structures_at(spec, design, view(B, :, g)) for g in axes(B, 2)]))
    return SeasonalFieldParams(Int(season), by, Vector{Float64}(lower), Vector{Float64}(upper), B, Matrix{Float64}(distances),
        Int(lag), Vector{Float64}(loglik), Vector{Bool}(converged), Vector{Int}(iterations), Vector{Int}(days),
        (Int(npairs[1]), Int(npairs[2])), GneitingMatern(1.0, (Float64(getfield(stationary, n)) for n in _GM_NAMES)...), spec,
        structures, _CellCache())
end

# the group of regime k
_group(θ::SeasonalFieldParams, k::Integer) = θ.by === :regime ? Int(k) : 1

"""
    structure(θ::SeasonalFieldParams, k, t) -> GneitingMatern

Return the covariance of the field in regime `k` on the day of the year `t`.
"""
function structure(θ::SeasonalFieldParams, k::Integer, t::Integer)
    1 <= t <= 366 || throw(ArgumentError("the day of the year must be in 1:366, got $t"))
    g = _group(θ, k)
    1 <= g <= size(θ.structures, 1) || throw(ArgumentError("the regime must be in 1:$(size(θ.structures, 1)), got $k"))
    return θ.structures[g, t]
end

"""
    parameters_at(θ::SeasonalFieldParams, k, t) -> NamedTuple

Return the parameters `(c, a, α, β, δ, ν)` of the field in regime `k` on the day of the year `t`.
"""
parameters_at(θ::SeasonalFieldParams, k::Integer, t::Integer) =
    (m = structure(θ, k, t); NamedTuple{_GM_NAMES}((m.c, m.a, m.α, m.β, m.δ, m.ν)))

# the forward regression of a day of group g and day of the year t on its m previous days
function _forward(θ::SeasonalFieldParams, g::Int, t::Int, m::Int)
    return lock(θ.cache.lock) do
        get!(θ.cache.forward, (g, t, m)) do
            _forward_regression([covariance(θ.structures[g, t], θ.distances, u) for u in 0:m], m)
        end
    end
end

# the regression of a day of group g and day of the year t on its p days before and f days after
function _two_sided_cell(θ::SeasonalFieldParams, g::Int, t::Int, p::Int, f::Int)
    cache = lock(θ.cache.lock) do
        get!(() -> _TwoSidedCache(Matrix{Float64}[]), θ.cache.two_sided, (g, t))
    end
    return _two_sided(cache, θ.structures[g, t], θ.distances, θ.lag, p, f)
end

# the node of the day of the year t: the nearest of TRANSPORT_NODES evenly spaced days on the cyclic calendar
const _TRANSPORT_DAYS = [floor(Int, 366 * (j - 0.5) / TRANSPORT_NODES) + 1 for j in 1:TRANSPORT_NODES]
_node(t) = argmin(j -> (d = abs(t - _TRANSPORT_DAYS[j]); min(d, 366 - d)), 1:TRANSPORT_NODES)

# the covariance of `lag` consecutive days of a structure, the most recent first
function _stacked_covariance(m::GneitingMatern, distances, lag::Int)
    C = [covariance(m, distances, u) for u in 0:lag-1]
    D = size(distances, 1)
    Γ = zeros(lag * D, lag * D)
    for i in 1:lag, j in 1:lag
        Γ[(i-1)*D+1:i*D, (j-1)*D+1:j*D] = C[abs(i - j)+1]
    end
    return (Γ + Γ') / 2
end

# the optimal transport map A from N(0, Γo) to N(0, Γn), A Γo A = Γn, the eigenvalues of Γo floored at 1e-10 times the
# largest one (as `transport_map` of MSTWeatherGen)
function _transport_map(Γo::AbstractMatrix, Γn::AbstractMatrix)
    E = eigen(Symmetric(Γo))
    λ = max.(E.values, 1e-10 * max(maximum(E.values), floatmin(Float64)))
    R = E.vectors * Diagonal(sqrt.(λ)) * E.vectors'
    Ri = E.vectors * Diagonal(1 ./ sqrt.(λ)) * E.vectors'
    F = eigen(Symmetric(R * Γn * R))
    A = Ri * (F.vectors * Diagonal(sqrt.(max.(F.values, 0.0))) * F.vectors') * Ri
    return (A + A') / 2
end

# the map of the state of the last `lag` days from group a on the day of the year s to group b on the day t, at their nodes
function _map(θ::SeasonalFieldParams, a::Int, s::Int, b::Int, t::Int)
    key = (a, _node(s), b, _node(t))
    return lock(θ.cache.lock) do
        get!(θ.cache.maps, key) do
            Γo = _stacked_covariance(θ.structures[a, _TRANSPORT_DAYS[key[2]]], θ.distances, θ.lag)
            Γn = _stacked_covariance(θ.structures[b, _TRANSPORT_DAYS[key[4]]], θ.distances, θ.lag)
            _transport_map(Γo, Γn)
        end
    end
end

# ---------------------------------------------------------------- the samplers

"""
    simulate_seasonal_field([rng,] θ::SeasonalFieldParams, Y, pdry, z, n2t; switch = :carryover) -> Matrix

Simulate the latent field `X` (`D × N`) of the regimes `z` and the days of the year `n2t`, with `X[s, n] ≥ Φ⁻¹(pdry[s, n])`
exactly where `Y[s, n]` is wet.

Day `n` is drawn from its truncated normal law given the `θ.lag` previous days, with the covariance of its regime and day of
the year. With `switch = :transport`, at a change of regime the last `θ.lag` days are first moved by the optimal transport
map between the stationary laws of the two regimes (taken at the nearest of $TRANSPORT_NODES days of the year); with
`:carryover` they are kept.
"""
function simulate_seasonal_field(rng::AbstractRNG, θ::SeasonalFieldParams, Y, pdry, z, n2t; switch::Symbol=:carryover)
    D, N = size(Y)
    size(pdry) == (D, N) || throw(ArgumentError("pdry is $(size(pdry)) but Y is $(size(Y))"))
    length(z) == length(n2t) == N || throw(ArgumentError("z and n2t need one value per day ($N)"))
    size(θ.distances, 1) == D || throw(ArgumentError("the field has $(size(θ.distances, 1)) sites but Y has $D"))
    switch in (:carryover, :transport) || throw(ArgumentError("switch must be :carryover or :transport, got $(repr(switch))"))
    lag = θ.lag
    lower, upper = _truncation_bounds(Y, pdry)
    X = zeros(D, N)
    S = zeros(D, lag)   # the state: the last `lag` days, the most recent first
    for n in 1:N
        g, t = _group(θ, z[n]), Int(n2t[n])
        m = min(n - 1, lag)
        if switch === :transport && n > lag && g != _group(θ, z[n-1])
            S .= reshape(_map(θ, _group(θ, z[n-1]), Int(n2t[n-1]), g, t) * vec(S), D, lag)
        end
        W, Σ = _forward(θ, g, t, m)
        μ = W * vec(S[:, 1:m])
        x = vec(TruncatedMVN.sample(rng, TruncatedMVNormal(μ, Σ, lower[:, n], upper[:, n]), 1))
        X[:, n] = x
        if lag > 0
            S[:, 2:end] = S[:, 1:end-1]
            S[:, 1] = x
        end
    end
    return X
end
simulate_seasonal_field(θ::SeasonalFieldParams, Y, pdry, z, n2t; kw...) =
    simulate_seasonal_field(Random.default_rng(), θ, Y, pdry, z, n2t; kw...)

"""
    simulate_seasonal_field_gibbs([rng,] θ::SeasonalFieldParams, Y, pdry, z, n2t; sweeps = 10, switch = :carryover) -> Matrix

Simulate the latent field of [`simulate_seasonal_field`](@ref), then redraw each day `sweeps` times given the `θ.lag` days
before and after it, with the covariance of its regime and day of the year.

The sweeps are an approximation: each uses the stationary law of its day, not the full conditional of the forward process.
"""
function simulate_seasonal_field_gibbs(rng::AbstractRNG, θ::SeasonalFieldParams, Y, pdry, z, n2t; sweeps=10,
    switch::Symbol=:carryover)
    SWGC.check_count(sweeps, "sweeps", 0)
    X = simulate_seasonal_field(rng, θ, Y, pdry, z, n2t; switch)
    N, lag = size(Y, 2), θ.lag
    lower, upper = _truncation_bounds(Y, pdry)
    for _ in 1:sweeps, n in 1:N
        p, f = min(n - 1, lag), min(N - n, lag)
        W, Σ = _two_sided_cell(θ, _group(θ, z[n]), Int(n2t[n]), p, f)
        μ = W * [vec(X[:, n-1:-1:n-p]); vec(X[:, n+1:n+f])]
        X[:, n] = vec(TruncatedMVN.sample(rng, TruncatedMVNormal(μ, Σ, lower[:, n], upper[:, n]), 1))
    end
    return X
end
simulate_seasonal_field_gibbs(θ::SeasonalFieldParams, Y, pdry, z, n2t; kw...) =
    simulate_seasonal_field_gibbs(Random.default_rng(), θ, Y, pdry, z, n2t; kw...)

_draw_field(rng, c::ConditionalField, θ::SeasonalFieldParams, Y, s::Blocks.AmountSimData) =
    c.sampler isa GibbsSampler ?
    simulate_seasonal_field_gibbs(rng, θ, Y, s.pdry, s.z, s.n2t; sweeps=c.sampler.sweeps, switch=c.switch) :
    simulate_seasonal_field(rng, θ, Y, s.pdry, s.z, s.n2t; switch=c.switch)

# ---------------------------------------------------------------- the read-outs

# the day of the year of the 15th of month m in a leap year
const _MID_MONTH = [15, 46, 75, 106, 136, 167, 197, 228, 259, 289, 320, 350]

function Blocks.dependence_correlation(θ::SeasonalFieldParams; lag=0, regime=nothing, month=nothing, kw...)
    if θ.by === :regime
        regime === nothing && throw(ArgumentError(
            "the field is fitted per regime: pass `regime = k` in 1:$(size(θ.structures, 1))"))
    end
    if θ.season > 0
        (month isa Integer && 1 <= month <= 12) || throw(ArgumentError(
            "the field changes with the day of the year: pass `month = m` in 1:12 (its 15th day is taken)"))
    end
    return covariance(structure(θ, something(regime, 1), θ.season > 0 ? _MID_MONTH[month] : 1), θ.distances, lag)
end

# one step of the sampler: the day `x` of regime `regime` and day of the year `t`, given the `past` days (columns, the most
# recent first) within `lower` and `upper`
function Blocks.draw!(rng::AbstractRNG, x::AbstractVector{<:Real}, θ::SeasonalFieldParams; regime::Integer = 1,
    t::Integer = 1, past = nothing, lower = nothing, upper = nothing)
    P = _past(past, x)
    m = min(size(P, 2), θ.lag)
    W, Σ = _forward(θ, _group(θ, regime), Int(t), m)
    μ = W * vec(P[:, 1:m])
    x .= vec(TruncatedMVN.sample(rng, TruncatedMVNormal(μ, Σ, _bound(lower, x, -Inf), _bound(upper, x, Inf)), 1))
    return x
end
