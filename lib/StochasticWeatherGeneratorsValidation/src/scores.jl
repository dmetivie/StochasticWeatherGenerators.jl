# Proper scores of an ensemble (negatively oriented).

"""
    crps(y, x)

Return the continuous ranked probability score of the ensemble `x` for the observation `y`.
"""
function crps(y::Real, x::AbstractVector)
    M = length(x)
    M > 0 || throw(ArgumentError("the ensemble is empty"))
    sorted = sort(x)
    spread = sum((2k - M - 1) * v for (k, v) in enumerate(sorted))   # half the sum of |x - x'|
    return sum(v -> abs(v - y), sorted) / M - spread / M^2
end

_norm(a, b) = sqrt(sum(abs2(u - v) for (u, v) in zip(a, b); init = 0.0))

function _check_ensemble(y, X)
    size(X, 1) == length(y) ||
        throw(DimensionMismatch("the observation has $(length(y)) components, the ensemble $(size(X, 1))"))
    size(X, 2) > 0 || throw(ArgumentError("the ensemble is empty"))
    return nothing
end

"""
    energy_score(y, X)

Return the energy score of the ensemble `X` (components × members) for the observation `y`.
"""
function energy_score(y::AbstractVector, X::AbstractMatrix)
    _check_ensemble(y, X)
    M = size(X, 2)
    spread = 0.0
    for b in 1:M, a in 1:b-1
        spread += _norm(view(X, :, a), view(X, :, b))
    end
    return sum(_norm(view(X, :, m), y) for m in 1:M) / M - spread / M^2
end

# sum over the members of |Xᵢ - Xⱼ|^p, for i < j
function _variogram_sums(X, f::F) where {F}
    n, M = size(X)
    S = zeros(n, n)
    for m in 1:M, j in 1:n
        xj = X[j, m]
        @inbounds for i in 1:j-1
            S[i, j] += f(abs(X[i, m] - xj))
        end
    end
    return S
end

# score of `y` against the sums `S` over `M` members, `y` itself left out of them when `loo`
function _variogram(y, S, M, f::F, weights, loo::Bool) where {F}
    score = 0.0
    for j in eachindex(y), i in 1:j-1
        v = f(abs(y[i] - y[j]))
        mean_v = loo ? (S[i, j] - v) / (M - 1) : S[i, j] / M
        w = weights === nothing ? 2.0 : weights[i, j] + weights[j, i]
        score += w * abs2(v - mean_v)
    end
    return score
end

_power(p) = p == 0.5 ? sqrt : Base.Fix2(^, p)

"""
    variogram_score(y, X; p = 0.5, weights = nothing)

Return the variogram score of order `p` (Scheuerer and Hamill, 2015) of the ensemble `X` (components × members) for `y`.
"""
function variogram_score(y::AbstractVector, X::AbstractMatrix; p::Real = 0.5, weights = nothing)
    _check_ensemble(y, X)
    p > 0 || throw(ArgumentError("`p` must be positive, got $p"))
    n = length(y)
    weights === nothing || size(weights) == (n, n) ||
        throw(DimensionMismatch("`weights` must be $n×$n, got $(size(weights))"))
    f = _power(p)
    return _variogram(y, _variogram_sums(X, f), size(X, 2), f, weights, false)
end
