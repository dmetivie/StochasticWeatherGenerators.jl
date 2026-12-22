# The pairwise censored likelihood of a multivariate latent field: pairs of (variable, site) items, each value censored below
# its threshold where `NaN`, summed by the accumulator of the codepaper's likelihood (`_chunked_loglikelihood`).

# Loglikelihood of two standard latent values of correlation `ρ`, each censored below its threshold where `NaN`: log φ₂ when
# both are observed, log φ(z) + log Φ((c - ρz) / √(1 - ρ²)) when one is censored, and log Φ₂(c₁, c₂; ρ) when both are,
# floored at 1e-10. The arguments are those of `pair_loglikelihood_both`; the constants `P` choose Φ₂.
@inline function pair_loglikelihood_censored(z₁, z₂, c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, ρ, sqrt_omr2, inv_2omr2, half_log_omr2, P)
    if isnan(z₁)
        isnan(z₂) && return log(clamp(_norm_cdf_2d_symmetric(c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, ρ, P), 1e-10, 1.0))
        return -(log(2π) + z₂^2) / 2 + logcdf(Normal(), (c₁ - ρ * z₂) / sqrt_omr2)
    elseif isnan(z₂)
        return -(log(2π) + z₁^2) / 2 + logcdf(Normal(), (c₂ - ρ * z₁) / sqrt_omr2)
    end
    return -log(2π) - half_log_omr2 - (z₁^2 + z₂^2 - 2ρ * z₁ * z₂) * inv_2omr2
end

# Φ₂(c₁, c₂; ρ), the mean of `norm_cdf_2d_vfast` in both orders; to first order in ρ where that is the product of the
# margins (|ρ| ≤ eps), so that the derivative in ρ is kept. `P = _bivariate_cdf_constants(ρ)`.
@inline function _norm_cdf_2d_symmetric(c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, ρ, P)
    P.small && return Φc₁ * Φc₂ + ρ * exp(-(c₁^2 + c₂^2) / 2) / 2π
    return (_norm_cdf_2d(c₁, c₂, erf_c₂, P) + _norm_cdf_2d(c₂, c₁, erf_c₁, P)) / 2
end
# Genz's Φ₂, symmetric as it is; `P = _genz_constants(ρ)`
@inline _norm_cdf_2d_symmetric(c₁, c₂, Φc₁, Φc₂, erf_c₁, erf_c₂, ρ, P::GenzConstants) = _norm_cdf_2d_genz(c₁, c₂, Φc₁, Φc₂, P)

_kernel(given::Symbol) = given === :none ? pair_loglikelihood_censored : given === :occurrence ? pair_loglikelihood_both :
                         throw(ArgumentError("given must be :none or :occurrence, got $(repr(given))"))

_eltype(::MultivariateGneitingMatern{T}) where {T} = T

"""
    pairwise_loglikelihood(model::MultivariateGneitingMatern, X, threshold, distances; pairs = AllPairs(), coords = nothing,
                           crs = :lonlat, rng = nothing, maxlag = 10, keep = nothing, group = nothing, given = :none,
                           bivariate_cdf = :tsay_ke, nchunks = 16)

Pairwise loglikelihood of the latent field `X` of `p` variables at `D` sites, a value being censored below its `threshold`
where it is `NaN`.

`X` and `threshold` are `(pD) × N`, the row of variable `v` at site `s` being `(v - 1) D + s`; a value never censored has
the threshold `-Inf`. `pairs` is a pair design, [`AllPairs`](@ref) or [`SampledPairs`](@ref) (with `coords`, `crs` and
`rng`, see [`site_pairs`](@ref)), or the item pairs of [`item_pairs`](@ref); the pairs are scored up to `maxlag` days
apart. `model` may be a vector of structures with `group[n]` the one of day `n`: a pair of days takes the structure of the
later day. `keep` selects the days: a vector of `Bool` (a pair of days is kept when both are), or a function `keep(n₁, n₂)`
of two days `n₁ ≤ n₂`. `given = :none` is the unconditional likelihood, and `given = :occurrence` the likelihood given which
values are censored, that of [`ConditionalField`](@ref). `bivariate_cdf` is the bivariate normal cdf of the pairs where both
values are censored: `:tsay_ke`, the approximation [`norm_cdf_2d_vfast`](@ref) in both orders, or `:genz`,
[`norm_cdf_2d_genz`](@ref). The days are summed in `nchunks` chunks.
"""
function pairwise_loglikelihood(model::Union{MultivariateGneitingMatern,AbstractVector{<:MultivariateGneitingMatern}}, X,
    threshold, distances; pairs=AllPairs(), coords=nothing, crs=:lonlat, rng=nothing, maxlag=10, keep=nothing,
    group=nothing, given=:none, bivariate_cdf=:tsay_ke, nchunks=16)
    kernel = _kernel(given)
    _cdf_constants(bivariate_cdf)
    SWGC.check_count(maxlag, "maxlag", 0)
    SWGC.check_count(nchunks, "nchunks", 1)
    models = model isa AbstractVector ? model : [model]
    isempty(models) && throw(ArgumentError("give at least one structure"))
    p = nvariables(first(models))
    all(m -> nvariables(m) == p, models) || throw(ArgumentError("the structures must have the same number of variables"))
    D = size(distances, 1)
    size(distances) == (D, D) || throw(ArgumentError("distances must be a square matrix, got $(size(distances))"))
    size(threshold) == size(X) || throw(ArgumentError("threshold is $(size(threshold)) but X is $(size(X))"))
    size(X, 1) == p * D || throw(ArgumentError("X has $(size(X, 1)) rows but $p variables at $D sites make $(p * D)"))
    N = size(X, 2)
    _check_groups(model, group, N)
    if keep isa AbstractVector
        keep isa AbstractVector{Bool} && length(keep) == N ||
            throw(ArgumentError("keep must be $N Bool, one per day, got $(typeof(keep)) of length $(length(keep))"))
    else
        keep === nothing || applicable(keep, 1, 1) ||
            throw(ArgumentError("keep must be nothing, a vector of Bool or a function of two days, got $(repr(keep))"))
    end
    finite(i) = isfinite(threshold[i]) || (given === :none && !isnan(X[i]))
    all(finite, eachindex(X, threshold)) || throw(ArgumentError(given === :none ?
        "a censored (NaN) value needs a finite threshold" : "given = :occurrence needs finite thresholds"))
    items_u0, items_u = pairs isa _PairDesign ? item_pairs(pairs, distances, p; coords, crs, rng) : pairs
    for items in (items_u0, items_u), (i, j, _, vᵢ, vⱼ) in items
        (1 <= i <= p * D && 1 <= j <= p * D && 1 <= vᵢ <= p && 1 <= vⱼ <= p) ||
            throw(ArgumentError("the item pair $((i, j, vᵢ, vⱼ)) is outside the $(p * D) items of $p variables"))
    end
    Φc = cdf.(Normal(), threshold)
    erf_c = erf.(threshold ./ sqrt(2))
    return _pairwise_loglikelihood_items(model, X, threshold, Φc, erf_c, items_u0, items_u; maxlag, keep, group, kernel,
        bivariate_cdf, nchunks)
end

function _check_groups(model, group, N)
    if model isa AbstractVector
        group isa AbstractVector{<:Integer} && length(group) == N ||
            throw(ArgumentError("a vector of structures needs `group`, the index of the structure of each of the $N days"))
        all(g -> 1 <= g <= length(model), group) ||
            throw(ArgumentError("group must index the $(length(model)) structures, got values in $(extrema(group))"))
    else
        group === nothing || throw(ArgumentError("`group` needs a vector of structures, one per group"))
    end
    return nothing
end

# the sum over the days of the item pairs, from the thresholds `c`, their normal cdf `Φc` and `erf_c = erf(c / √2)`, with
# the bivariate normal cdf `bivariate_cdf`; the arguments are checked by `pairwise_loglikelihood`
function _pairwise_loglikelihood_items(model, X, c, Φc, erf_c, items_u0, items_u; maxlag, keep=nothing, group=nothing,
    kernel=pair_loglikelihood_censored, bivariate_cdf=:tsay_ke, nchunks=16)
    constants = _cdf_constants(bivariate_cdf)
    models = model isa AbstractVector ? model : [model]
    T = mapreduce(_eltype, promote_type, models)
    # the pair parameters of each structure (columns) at the lags 0:maxlag (rows), one task each
    tasks = [Threads.@spawn(_lag_pair_params(m, u == 0 ? items_u0 : items_u, u, constants)) for u in 0:maxlag, m in models]
    params_u0, params_u = _lag_params(map(fetch, tasks), Val(model isa AbstractVector))
    return _chunked_loglikelihood(params_u0, params_u, X, c, Φc, erf_c, nchunks, zero(T); kernel, group, keep)
end

# the parameters at lag 0 and at the lags 1:maxlag, of every structure or of the only one
_lag_params(P::Matrix, ::Val{true}) = (P[1, :], [P[u, :] for u in 2:size(P, 1)])
_lag_params(P::Matrix, ::Val{false}) = (P[1, 1], [P[u, 1] for u in 2:size(P, 1)])
