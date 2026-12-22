# Mirrors david_proj/gaussian_field.jl (HMM_Spatial_codepaper d025421, sha256 73f318f4…): names, signatures and arithmetic
# kept. Deviations from it are marked `# SWG:`.
#
# Site `s` is wet on day `n` when `X[s, n] ≥ Φ⁻¹(pdry[s, n])`, and its amount is the quantile of its margin at the
# level `X[s, n]` has above that threshold.

"""
    GneitingMatern(σ², c, a, α, β, δ, ν)

Gneiting space-time covariance with a Matérn spatial part of smoothness `ν`.

`C(h, u) = σ² ψ(u)^-(δ + β) M(h / (c ψ(u)^(β/2)))` at distance `h` (km) and lag `u` (days), with
`ψ(u) = 1 + (u / a)^(2α)` and `M` the Matérn correlation.
"""
struct GneitingMatern{T1,T<:Real} <: Blocks.AbstractStructure   # SWG: subtype of the Blocks structures
    σ²::T1
    c::T
    a::T
    α::T
    β::T
    δ::T
    ν::T
end

matern_scaled(h, c, ν, scale) = iszero(h) ? one(c * ν) : scale * adbesselkxv(ν, h / c)
matern(h, c, ν) = matern_scaled(h, c, ν, 2^(1 - ν) / gamma(ν))

"""
    covariance(model::GneitingMatern, h, u)

Covariance of two sites at distance `h`, a number or an array, and `u` days apart.
"""
function covariance(m::GneitingMatern, h, u)
    ψ = _ψ(u, m.a, m.α)   # SWG: exactly 1 at u = 0, with zero derivatives
    return m.σ² .* matern.(h, m.c * ψ^(m.β / 2), m.ν) ./ ψ^(m.δ + m.β)
end

# SWG: the regression of a day on its m previous days, most recent first, and its residual covariance, for m = 0:lag
# (the `map(0:lag)` block of `simulate_latent_field`, taken out so that a fitted field caches it), from the lag
# covariances `C = [C(0), …, C(lag)]`.
_regressions(model, distances, lag) = _regressions([covariance(model, distances, u) for u in 0:lag])

function _regressions(C::Vector{<:AbstractMatrix})::Vector{Tuple{Matrix{Float64},Matrix{Float64}}}
    isempty(C) && return Tuple{Matrix{Float64},Matrix{Float64}}[]
    return map(m -> _forward_regression(C, m), 0:length(C)-1)
end

# the regression of a day on its m previous days, most recent first, from the lag covariances `C = [C(0), …, C(m), …]`
function _forward_regression(C, m)
    D = size(C[1], 1)
    m == 0 && return zeros(D, 0), Matrix(Symmetric(C[1]))
    past = zeros(m * D, m * D)
    for i in 1:m, j in 1:m
        past[(i-1)*D+1:i*D, (j-1)*D+1:j*D] = C[abs(i - j)+1]
    end
    cross = reduce(hcat, C[2:m+1])
    W = cross / past
    return W, Matrix(Symmetric(C[1] - W * cross'))
end

# SWG: truncation bounds of the latent field, `[threshold, ∞)` where wet and `(-∞, threshold]` where dry. A site whose
# bounds are empty (wet with `pdry = 1`, dry with `pdry = 0`) gets its threshold clamped to ±6, where DP throws.
function _truncation_bounds(Y, pdry)
    threshold = quantile.(Normal(), pdry)
    lower, upper = ifelse.(Y, threshold, -Inf), ifelse.(Y, Inf, threshold)
    for i in eachindex(lower, upper)
        if upper[i] ≤ lower[i]
            t = clamp(threshold[i], -6, 6)
            lower[i], upper[i] = Y[i] ? (t, Inf) : (-Inf, t)
        end
    end
    return lower, upper
end

"""
    simulate_latent_field([rng,] model, distances, Y, pdry; lag = 10) -> Matrix

Simulate the latent field `X` (`D × N`) with `X[s, n] ≥ Φ⁻¹(pdry[s, n])` exactly where `Y[s, n]` is wet.

Day `n` is drawn from its truncated normal law given the `lag` previous days.
"""
function simulate_latent_field(rng::AbstractRNG, model, distances, Y, pdry; lag=10,
    regressions=_regressions(model, distances, lag))   # SWG: `rng`, `regressions`
    D, N = size(Y)
    size(pdry) == (D, N) || throw(ArgumentError("pdry is $(size(pdry)) but Y is $(size(Y))"))   # SWG
    size(distances) == (D, D) || throw(ArgumentError("distances is $(size(distances)) but Y has $D sites"))   # SWG
    length(regressions) == lag + 1 || throw(ArgumentError("regressions has $(length(regressions)) entries, lag + 1 = $(lag + 1) expected"))   # SWG
    lower, upper = _truncation_bounds(Y, pdry)   # SWG
    X = zeros(D, N)
    for n in 1:N
        m = min(n - 1, lag)
        W, Σ = regressions[m+1]
        μ = W * vec(X[:, n-1:-1:n-m])
        X[:, n] = vec(TruncatedMVN.sample(rng, TruncatedMVNormal(μ, Σ, lower[:, n], upper[:, n]), 1))   # SWG: `rng`
    end
    return X
end
simulate_latent_field(model, distances, Y, pdry; kw...) =
    simulate_latent_field(Random.default_rng(), model, distances, Y, pdry; kw...)   # SWG

"""
    simulate_latent_field_gibbs([rng,] model, distances, Y, pdry; lag = 10, sweeps = 10) -> Matrix

Latent field `X` (`D × N`) drawn from the Gaussian field given that `X[s, n] ≥ Φ⁻¹(pdry[s, n])` exactly where `Y[s, n]` is wet.

Starts from [`simulate_latent_field`](@ref); each of the `sweeps` Gibbs sweeps then redraws day
`n` from its truncated normal law given the `lag` days before and the `lag` days after it.
"""
function simulate_latent_field_gibbs(rng::AbstractRNG, model, distances, Y, pdry; lag=10, sweeps=10,
    regressions=_regressions(model, distances, lag), two_sided=nothing)   # SWG: `rng`, `regressions` of the forward draw, `two_sided`
    SWGC.check_count(sweeps, "sweeps", 0)   # SWG
    X = simulate_latent_field(rng, model, distances, Y, pdry; lag, regressions)   # SWG: `rng`, `regressions`
    N = size(Y, 2)
    # SWG: the regressions on both sides come from a cache shared by the calls, or one of this call
    shared = two_sided === nothing ? _TwoSidedCache([covariance(model, distances, u) for u in 0:2lag]) : two_sided
    lower, upper = _truncation_bounds(Y, pdry)   # SWG
    neighbor_regressions = Dict{Tuple{Int,Int},valtype(shared.regressions)}()   # SWG: renamed from `regressions`
    regression(p, f) = get!(() -> _two_sided(shared, model, distances, lag, p, f), neighbor_regressions, (p, f))   # SWG
    for _ in 1:sweeps, n in 1:N
        p, f = min(n - 1, lag), min(N - n, lag)
        W, Σ = regression(p, f)
        μ = W * [vec(X[:, n-1:-1:n-p]); vec(X[:, n+1:n+f])]
        X[:, n] = vec(TruncatedMVN.sample(rng, TruncatedMVNormal(μ, Σ, lower[:, n], upper[:, n]), 1))   # SWG: `rng`
    end
    return X
end
simulate_latent_field_gibbs(model, distances, Y, pdry; kw...) =
    simulate_latent_field_gibbs(Random.default_rng(), model, distances, Y, pdry; kw...)   # SWG

# the regressions of a day on its p days before and f days after, built at their first use from the lag covariances
# C(0), …, C(2lag) (also built then when `C` is empty) and shared by the threads
struct _TwoSidedCache{T}
    lock::ReentrantLock
    C::Vector{Matrix{T}}
    regressions::Dict{Tuple{Int,Int},Tuple{Matrix{T},Matrix{T}}}
end
_TwoSidedCache(C::AbstractVector{<:AbstractMatrix{T}}) where {T} =
    _TwoSidedCache{T}(ReentrantLock(), Vector{Matrix{T}}(C), Dict{Tuple{Int,Int},Tuple{Matrix{T},Matrix{T}}}())

function _two_sided(cache::_TwoSidedCache, model, distances, lag, p, f)
    return lock(cache.lock) do
        get!(cache.regressions, (p, f)) do
            isempty(cache.C) && append!(cache.C, [covariance(model, distances, u) for u in 0:2lag])
            p + f < length(cache.C) || throw(ArgumentError(
                "the cache holds the lag covariances up to $(length(cache.C) - 1), not $(p + f)"))
            _two_sided_regression(cache.C, p, f)
        end
    end
end

# the regression of a day on its p days before and f days after, and its residual covariance, from the lag covariances
# `C = [C(0), C(1), …]` (SWG: taken out of `simulate_latent_field_gibbs`)
function _two_sided_regression(C, p, f)
    D = size(C[1], 1)
    offsets = [-1:-1:-p; 1:f]
    isempty(offsets) && return zeros(eltype(C[1]), D, 0), Matrix(Symmetric(C[1]))
    neighbors = reduce(vcat, [reduce(hcat, [C[abs(i - j)+1] for j in offsets]) for i in offsets])
    cross = reduce(hcat, [C[abs(j)+1] for j in offsets])
    W = cross / neighbors
    return W, Matrix(Symmetric(C[1] - W * cross'))
end

"""
    censored_latent(u, p₀; clamp = 1e-6)

Return the latent standard normal value `Φ⁻¹(p₀ + (1 - p₀) u)` of a value at level `u` of its margin above an atom `p₀`.

`u` is clamped to `[clamp, 1 - clamp]`; the latent value is then above the threshold `Φ⁻¹(p₀)`. [`censored_level`](@ref)
is the inverse.
"""
censored_latent(u, p₀; clamp=1e-6) = quantile(Normal(), p₀ + (1 - p₀) * Base.clamp(u, clamp, 1 - clamp))

"""
    censored_level(z, p₀)

Return the level `(Φ(z) - p₀) / (1 - p₀)` that the latent value `z` has above the threshold `Φ⁻¹(p₀)`.

It is the inverse of [`censored_latent`](@ref).
"""
censored_level(z, p₀) = (cdf(Normal(), z) - p₀) / (1 - p₀)

"""
    rain_amounts(X, Y, z, n2t, pdry, margins) -> Matrix

Amount of the margin `margins[z[n], s, n2t[n]]` at the level of `X[s, n]` above its threshold, `0` where dry.
"""
rain_amounts(X, Y, z, n2t, pdry, margins) =
    [Y[s, n] ? quantile(margins[z[n], s, n2t[n]], censored_level(X[s, n], pdry[s, n])) : 0.0
     for s in axes(Y, 1), n in axes(Y, 2)]   # SWG: `censored_level`

"""
    latent_field(R, Y, z, n2t, pdry, margins) -> Matrix

The inverse of [`rain_amounts`](@ref): the latent value of each wet amount, `NaN` where dry.

The level of the amount in its margin is clamped to `[1e-6, 1 - 1e-6]`.
"""
latent_field(R, Y, z, n2t, pdry, margins) =
    [Y[s, n] ? censored_latent(cdf(margins[z[n], s, n2t[n]], R[s, n]), pdry[s, n]) : NaN
     for s in axes(Y, 1), n in axes(Y, 2)]   # SWG: `censored_latent`

function _near_pairs(distances, maxdist)
    D = size(distances, 1)
    pairs_u0 = Tuple{Int,Int,Float64}[]
    pairs_u = Tuple{Int,Int,Float64}[]
    for i in 1:D, j in 1:D
        h = Float64(distances[i, j])
        if h ≤ maxdist
            push!(pairs_u, (i, j, h))
            i < j && push!(pairs_u0, (i, j, h))
        end
    end
    return pairs_u0, pairs_u
end

function _active_pair_indices(X, pairs_u0, pairs_u, maxlag)
    # Pairs with two dry values contribute exactly zero to the likelihood.
    index_type = max(length(pairs_u0), length(pairs_u)) ≤ typemax(UInt16) ? UInt16 : UInt32
    active(pairs, n₁, n₂) = begin
        indices = index_type[]
        @inbounds for k in eachindex(pairs)
            i, j, _ = pairs[k]
            !(isnan(X[i, n₁]) && isnan(X[j, n₂])) && push!(indices, index_type(k))
        end
        indices
    end
    N = size(X, 2)
    active0 = [active(pairs_u0, n, n) for n in 1:N]
    active_u = [[active(pairs_u, n, n + u) for n in 1:(N - u)] for u in 1:min(maxlag, N - 1)]
    return active0, active_u
end

function _lag_pair_params(m::GneitingMatern, pairs, u, scale, constants::F=_bivariate_cdf_constants) where {F}   # SWG: `constants`
    ψ = _ψ(u, m.a, m.α)   # SWG: 0^(2α) has a NaN derivative for α < 1/2
    c_u = m.c * ψ^(m.β / 2)
    amp = m.σ² / ψ^(m.δ + m.β)
    return map(pairs) do (i, j, h)
        r = clamp(amp * matern_scaled(h, c_u, m.ν, scale), -0.9999, 0.9999)
        omr2 = 1 - r^2
        (i, j, r, sqrt(omr2), inv(2 * omr2), log(omr2) / 2, constants(r))   # SWG: `constants`
    end
end

# The constants of the Tsay and Ke (2021) approximation in `norm_cdf_2d_vfast`.
const TSAY_KE_C₁ = -1.0950081470333
const TSAY_KE_C₂ = -0.75651138383854

# The subexpressions of `norm_cdf_2d_vfast(x₁, x₂, ρ)` that depend on `ρ` alone, computed as there.
function _bivariate_cdf_constants(ρ)
    denom = sqrt(1 - ρ^2)
    a = -ρ / denom
    a² = a^2
    a²c₂ = a² * TSAY_KE_C₂
    sqrt_recpr_a²c₂ = sqrt(1 - a²c₂)
    a²c₁ = a² * TSAY_KE_C₁
    a_c₁ = a * TSAY_KE_C₁
    return (; small=abs(ρ) ≤ eps(ρ), denom, a, a²c₂, a²c₁, a_c₁,
        temp=1 / (4 * sqrt_recpr_a²c₂),
        a²c₁c₁=a²c₁ * TSAY_KE_C₁,
        a_c₁²=a_c₁^2,
        a_a_c₁=a * a_c₁,
        sqrt2a=sqrt(2) * a,
        twicea_sqrt=2a * sqrt_recpr_a²c₂,
        twice_sqrt=2 * sqrt_recpr_a²c₂,
        t₃₊=4 - 4a²c₂,
        t₃=4 * (1 - a²c₂))
end

# `norm_cdf_2d_vfast(x₁, x₂, ρ)`, bit for bit for finite `x₁, x₂`, from `P = _bivariate_cdf_constants(ρ)` and `erf_x₂ = erf(x₂ / √2)`.
@inline function _norm_cdf_2d(x₁, x₂, erf_x₂, P)
    P.small && return cdf(Normal(), x₁) * cdf(Normal(), x₂)
    (; a, a²c₂, a_c₁, temp, twicea_sqrt, twice_sqrt) = P
    b = x₁ / P.denom
    sqrt2 = sqrt(2)
    sqrt2b = sqrt2 * b
    sqrt2x₂ = sqrt2 * x₂
    if a > 0
        if a * x₂ + b ≥ 0
            t₁ = P.a²c₁c₁ + 2b^2 * TSAY_KE_C₂
            t₂ = 2sqrt2b * TSAY_KE_C₁
            return 0.5 * (erf_x₂ + erf(b / P.sqrt2a)) +
                   temp * exp((t₁ - t₂) / P.t₃₊) * (1 - erf((sqrt2b - P.a²c₁) / twicea_sqrt)) -
                   temp * exp((t₁ + t₂) / P.t₃₊) *
                   (erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * TSAY_KE_C₂ - a_c₁) / twice_sqrt) +
                    erf((P.a²c₁ + sqrt2b) / twicea_sqrt))
        else
            return temp * exp((P.a_c₁² - 2sqrt2b * TSAY_KE_C₁ + 2b^2 * TSAY_KE_C₂) / P.t₃) *
                   (1 + erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * TSAY_KE_C₂ + a_c₁) / twice_sqrt))
        end
    else
        if a * x₂ + b ≥ 0
            return 0.5 + 0.5 * erf_x₂ -
                   temp * exp((P.a_c₁² + 2sqrt2b * TSAY_KE_C₁ + 2b^2 * TSAY_KE_C₂) / P.t₃) *
                   (1 + erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * TSAY_KE_C₂ - a_c₁) / twice_sqrt))
        else
            t₁ = P.a_c₁² + 2b^2 * TSAY_KE_C₂
            t₂ = 2sqrt2b * TSAY_KE_C₁
            return 0.5 - 0.5 * erf(b / P.sqrt2a) -
                   temp * exp((t₁ + t₂) / P.t₃) * (1 - erf((sqrt2b + P.a_a_c₁) / twicea_sqrt)) +
                   temp * exp((t₁ - t₂) / P.t₃) *
                   (erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * TSAY_KE_C₂ + a_c₁) / twice_sqrt) +
                    erf((sqrt2b - P.a_a_c₁) / twicea_sqrt))
        end
    end
end

# SWG: `X`, `threshold` and `distances` must agree in size, for the `@inbounds` loops below.
function _check_field_sizes(X, threshold, distances)
    D = size(X, 1)
    size(threshold) == size(X) || throw(ArgumentError("threshold is $(size(threshold)) but X is $(size(X))"))
    size(distances) == (D, D) || throw(ArgumentError("distances is $(size(distances)) but X has $D sites"))
    return nothing
end

"""
    pairwise_loglikelihood(model, X, threshold, distances; maxdist, maxlag = 10, nchunks = 16, bivariate_cdf = :tsay_ke)

Pairwise loglikelihood of the latent field `X` given which sites are wet, `X` being `NaN` where dry.

A dry site is censored below its `threshold`. Pairs are of sites at most `maxdist` apart (by
default two thirds of the largest distance) and at most `maxlag` days apart, in both orders.
The days are summed in `nchunks` chunks. `bivariate_cdf` is the bivariate normal cdf of the pairs: `:tsay_ke`, the
approximation [`norm_cdf_2d_vfast`](@ref) in both orders, or `:genz`, [`norm_cdf_2d_genz`](@ref).
"""
function pairwise_loglikelihood(model, X, threshold, distances; maxdist=2maximum(distances) / 3, maxlag=10, nchunks=16,
    bivariate_cdf=:tsay_ke)   # SWG: `nchunks`, `bivariate_cdf`
    _check_field_sizes(X, threshold, distances)   # SWG
    all(isfinite, threshold) || throw(ArgumentError("the thresholds must be finite: clamp them, e.g. to ±6"))   # SWG
    _cdf_constants(bivariate_cdf)   # SWG
    pairs_u0, pairs_u = _near_pairs(distances, maxdist)
    Φc = cdf.(Normal(), threshold)
    erf_c = erf.(threshold ./ sqrt(2))
    return _pairwise_loglikelihood_precomputed(model, X, threshold, Φc, erf_c, pairs_u0, pairs_u; maxlag, nchunks,
        bivariate_cdf)   # SWG: `bivariate_cdf`
end

function _pairwise_loglikelihood_precomputed(model::GneitingMatern, X, c, Φc, erf_c, pairs_u0, pairs_u; maxlag=10,
    active_indices=nothing, nchunks=16, bivariate_cdf=:tsay_ke)   # SWG: `nchunks`, `bivariate_cdf`
    nchunks ≥ 1 || throw(ArgumentError("nchunks must be at least 1, got $nchunks"))   # SWG
    constants = _cdf_constants(bivariate_cdf)   # SWG
    scale = 2^(1 - model.ν) / gamma(model.ν)
    params_u0 = _lag_pair_params(model, pairs_u0, 0, scale, constants)   # SWG: `constants`
    params_u = [_lag_pair_params(model, pairs_u, u, scale, constants) for u in 1:maxlag]   # SWG: `constants`
    return _chunked_loglikelihood(params_u0, params_u, X, c, Φc, erf_c, nchunks, zero(scale); active_indices)   # SWG
end

# SWG: the sum over the days in a fixed number of chunks (DP: `4Threads.nthreads()`), so that it does not depend on the thread
# count, taken out of `_pairwise_loglikelihood_precomputed`. `kernel` is the loglikelihood of a pair, `group[n]` the index of
# the pair parameters of day `n` in `params_u0` and each `params_u[u]` (`nothing`: one set), and `keep(n₁, n₂)` (a function,
# or a vector of the days kept, `nothing` for all) says whether the pairs of days `n₁ ≤ n₂` are summed.
function _chunked_loglikelihood(params_u0, params_u, X, c, Φc, erf_c, nchunks, ℓ0; active_indices=nothing,
    kernel=pair_loglikelihood_both, group=nothing, keep=nothing)
    N = size(X, 2)
    chunks = Iterators.partition(1:N, max(1, cld(N, nchunks)))
    if active_indices === nothing
        tasks = map(chunks) do days
            Threads.@spawn _pairwise_loglikelihood(params_u0, params_u, X, c, Φc, erf_c, days, ℓ0, kernel, group, keep)
        end
    else
        active0, active_u = active_indices
        tasks = map(chunks) do days
            Threads.@spawn _pairwise_loglikelihood_active(
                params_u0, params_u, X, c, Φc, erf_c, days, active0, active_u, ℓ0, kernel, group, keep)
        end
    end
    return sum(fetch, tasks; init=ℓ0)   # SWG: `init`, for N = 0
end

# SWG: the pair parameters of day `n`, and whether the pairs of days `n₁` and `n₂` are summed
_day_params(params, ::Nothing, n) = params
_day_params(params, group, n) = params[group[n]]
_kept(::Nothing, n₁, n₂) = true
_kept(keep::AbstractVector{Bool}, n₁, n₂) = keep[n₁] & keep[n₂]
_kept(keep, n₁, n₂) = keep(n₁, n₂)::Bool

function _pairwise_loglikelihood(params_u0, params_u, X, c, Φc, erf_c, days, ℓ0, kernel::K=pair_loglikelihood_both,
    group=nothing, keep=nothing) where {K}   # SWG: `kernel`, `group`, `keep`
    N = size(X, 2)
    maxlag = length(params_u)
    ℓ = ℓ0
    @inbounds for n₁ in days
        if _kept(keep, n₁, n₁)   # SWG
            for (i, j, r, sqrt_omr2, inv_2omr2, half_log_omr2, P) in _day_params(params_u0, group, n₁)
                ℓ += kernel(X[i, n₁], X[j, n₁], c[i, n₁], c[j, n₁], Φc[i, n₁], Φc[j, n₁],
                    erf_c[i, n₁], erf_c[j, n₁], r, sqrt_omr2, inv_2omr2, half_log_omr2, P)
            end
        end
        for u in 1:min(maxlag, N - n₁)
            n₂ = n₁ + u
            _kept(keep, n₁, n₂) || continue   # SWG
            for (i, j, r, sqrt_omr2, inv_2omr2, half_log_omr2, P) in _day_params(params_u[u], group, n₂)
                ℓ += kernel(X[i, n₁], X[j, n₂], c[i, n₁], c[j, n₂], Φc[i, n₁], Φc[j, n₂],
                    erf_c[i, n₁], erf_c[j, n₂], r, sqrt_omr2, inv_2omr2, half_log_omr2, P)
            end
        end
    end
    return ℓ
end

function _pairwise_loglikelihood_active(params_u0, params_u, X, c, Φc, erf_c, days, active0, active_u, ℓ0,
    kernel::K=pair_loglikelihood_both, group=nothing, keep=nothing) where {K}   # SWG: `kernel`, `group`, `keep`
    N = size(X, 2)
    maxlag = length(params_u)
    ℓ = ℓ0
    @inbounds for n₁ in days
        if _kept(keep, n₁, n₁)   # SWG
            for k in active0[n₁]
                (i, j, r, sqrt_omr2, inv_2omr2, half_log_omr2, P) = _day_params(params_u0, group, n₁)[k]
                ℓ += kernel(X[i, n₁], X[j, n₁], c[i, n₁], c[j, n₁], Φc[i, n₁], Φc[j, n₁],
                    erf_c[i, n₁], erf_c[j, n₁], r, sqrt_omr2, inv_2omr2, half_log_omr2, P)
            end
        end
        for u in 1:min(maxlag, N - n₁)
            n₂ = n₁ + u
            _kept(keep, n₁, n₂) || continue   # SWG
            for k in active_u[u][n₁]
                (i, j, r, sqrt_omr2, inv_2omr2, half_log_omr2, P) = _day_params(params_u[u], group, n₂)[k]
                ℓ += kernel(X[i, n₁], X[j, n₂], c[i, n₁], c[j, n₂], Φc[i, n₁], Φc[j, n₂],
                    erf_c[i, n₁], erf_c[j, n₂], r, sqrt_omr2, inv_2omr2, half_log_omr2, P)
            end
        end
    end
    return ℓ
end

# Sum of loglikelihoods of two standard latent values in both orders (to symmetrize `norm_cdf_2d_vfast`).
# `erf_c₁ = erf(c₁ / √2)`, `erf_c₂` likewise, and `P = _bivariate_cdf_constants(ρ)` (SWG: or `_genz_constants(ρ)`).
@inline function pair_loglikelihood_both(z₁, z₂, c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, ρ, sqrt_omr2, inv_2omr2, half_log_omr2, P)
    isnan(z₁) && isnan(z₂) && return zero(ρ)
    Φ₂_12, Φ₂_21 = _norm_cdf_2d_orders(c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, P)   # SWG: `_norm_cdf_2d_orders`
    if isnan(z₁)
        return 2 * logcdf(Normal(), (c₁ - ρ * z₂) / sqrt_omr2) -
               log(clamp(Φc₁ - Φ₂_12, 1e-10, 0.9999)) -
               log(clamp(Φc₁ - Φ₂_21, 1e-10, 0.9999))
    elseif isnan(z₂)
        return 2 * logcdf(Normal(), (c₂ - ρ * z₁) / sqrt_omr2) -
               log(clamp(Φc₂ - Φ₂_12, 1e-10, 0.9999)) -
               log(clamp(Φc₂ - Φ₂_21, 1e-10, 0.9999))
    end
    both_wet_12 = 1 - Φc₁ - Φc₂ + Φ₂_12
    both_wet_21 = 1 - Φc₂ - Φc₁ + Φ₂_21
    return 2 * (-log(2π) - half_log_omr2 - (z₁^2 + z₂^2 - 2ρ * z₁ * z₂) * inv_2omr2) -
           log(clamp(both_wet_12, 1e-10, 0.9999)) -
           log(clamp(both_wet_21, 1e-10, 0.9999))
end

# SWG: Φ₂(c₁, c₂; ρ) and Φ₂(c₂, c₁; ρ) from the constants `P` of ρ: Tsay and Ke's in each order, or Genz's once
@inline _norm_cdf_2d_orders(c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, P) =
    (_norm_cdf_2d(c₁, c₂, erf_c₂, P), _norm_cdf_2d(c₂, c₁, erf_c₁, P))
@inline function _norm_cdf_2d_orders(c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, P::GenzConstants)
    Φ₂ = _norm_cdf_2d_genz(c₁, c₂, Φc₁, Φc₂, P)
    return Φ₂, Φ₂
end

# Loglikelihood of two standard latent values of correlation `ρ`, each censored below its
# threshold where `NaN`, given which of the two are wet.
function pair_loglikelihood(z₁, z₂, c₁, c₂, ρ)
    isnan(z₁) && isnan(z₂) && return zero(ρ)
    Φ₂ = norm_cdf_2d_vfast(c₁, c₂, ρ)
    if isnan(z₁)
        return logcdf(Normal(), (c₁ - ρ * z₂) / sqrt(1 - ρ^2)) - log(clamp(cdf(Normal(), c₁) - Φ₂, 1e-10, 0.9999))
    elseif isnan(z₂)
        return logcdf(Normal(), (c₂ - ρ * z₁) / sqrt(1 - ρ^2)) - log(clamp(cdf(Normal(), c₂) - Φ₂, 1e-10, 0.9999))
    end
    both_wet = 1 - cdf(Normal(), c₁) - cdf(Normal(), c₂) + Φ₂
    return -log(2π) - log(1 - ρ^2) / 2 - (z₁^2 + z₂^2 - 2ρ * z₁ * z₂) / (2(1 - ρ^2)) - log(clamp(both_wet, 1e-10, 0.9999))
end

"""
    fit_covariance(X, threshold, distances, θ0; lower, upper, maxiters, solver, reltol = 1e-12, bivariate_cdf = :tsay_ke,
                   return_info = false) -> GneitingMatern

Fit the `GneitingMatern` correlation, `σ² = 1`, by maximizing [`pairwise_loglikelihood`](@ref) with `solver` within the bounds.

`θ0`, `lower` and `upper` are `[c, a, α, β, δ, ν]` (`nothing` for the codepaper's), and `reltol` is the relative tolerance
of the solver on the loglikelihood (`nothing` for the solver's own). The codepaper's solver is
`LBFGS(linesearch = BackTracking())`. The thresholds are clamped to `±threshold_clamp`, so that a dry probability of 0 or
1 leaves the likelihood finite. `bivariate_cdf` is that of [`pairwise_loglikelihood`](@ref). With `return_info = true`,
return `(model, (loglik, converged, iterations))`.
"""
function fit_covariance(X, threshold, distances, θ0; lower, upper, maxiters, maxdist=2maximum(distances) / 3,
    maxlag=10, σ²=1.0, threshold_clamp=6.0, solver, reltol=1e-12, adtype=ADTypes.AutoForwardDiff(), nchunks=16,
    bivariate_cdf=:tsay_ke, return_info=false)   # SWG: `solver` (DP: LBFGS(linesearch=BackTracking())), `reltol`, `adtype`, `nchunks`, `bivariate_cdf`, `return_info`, and the settings made keywords
    _check_field_sizes(X, threshold, distances)   # SWG
    _cdf_constants(bivariate_cdf)   # SWG
    θ0, lower, upper = something(θ0, copy(COV_START)), something(lower, copy(COV_LOWER)), something(upper, copy(COV_UPPER))   # SWG
    all(==(6), (length(θ0), length(lower), length(upper))) ||
        throw(ArgumentError("θ0, lower and upper must have 6 entries [c, a, α, β, δ, ν]"))   # SWG
    c = clamp.(threshold, -threshold_clamp, threshold_clamp)
    Φc = cdf.(Normal(), c)
    erf_c = erf.(c ./ sqrt(2))
    pairs_u0, pairs_u = _near_pairs(distances, maxdist)
    active_indices = _active_pair_indices(X, pairs_u0, pairs_u, maxlag)
    loss(θ, _) = -_pairwise_loglikelihood_precomputed(
        GneitingMatern(σ², θ...), X, c, Φc, erf_c, pairs_u0, pairs_u; maxlag, active_indices, nchunks, bivariate_cdf)   # SWG: `bivariate_cdf`
    problem = OptimizationProblem(OptimizationFunction(loss, adtype), θ0; lb=lower, ub=upper)
    sol = solve(problem, solver; maxiters, reltol)
    model = GneitingMatern(σ², sol.u...)
    return_info || return model
    return model, (loglik=-sol.objective, converged=successful_retcode(sol), iterations=sol.stats.iterations)   # SWG
end
