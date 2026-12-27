# Observed statistics against those of the members of an ensemble.

_interval(x, level) = (median(x), quantile(x, (1 - level) / 2), quantile(x, (1 + level) / 2))

const SCORES = (:rmse, :coverage, :crps, :energy, :variogram)

# median and envelope of the members `X` for each component
function _envelope(X, level)
    q = [_interval(view(X, i, :), level) for i in axes(X, 1)]
    return (median = Float64[t[1] for t in q], lower = Float64[t[2] for t in q], upper = Float64[t[3] for t in q])
end

function _pointwise(y, X, level)
    e = _envelope(X, level)
    covered = e.lower .<= y .<= e.upper
    rmse = sqrt(_mean(abs2.(y .- e.median)))
    cr = _mean(Float64[crps(y[i], view(X, i, :)) for i in eachindex(y)])
    return (; e..., covered = Vector{Bool}(covered), rmse, coverage = _mean(covered), crps = cr)
end

# scores of the members 1:nref, each against the other members
function _reference(X, level, nref)
    n, M = size(X)
    samples = [fill(NaN, nref) for _ in SCORES]
    if nref > 0 && n > 0
        H = zeros(M, M)
        for b in 1:M, a in 1:b-1
            H[a, b] = H[b, a] = _norm(view(X, :, a), view(X, :, b))
        end
        rowsum = vec(sum(H, dims = 2))
        total = sum(rowsum)
        f = _power(0.5)
        S = _variogram_sums(X, f)
        for r in 1:nref
            y = X[:, r]
            others = X[:, [1:r-1; r+1:M]]
            s = _pointwise(y, others, level)
            energy = rowsum[r] / (M - 1) - (total - 2rowsum[r]) / (2 * (M - 1)^2)
            vario = _variogram(y, S, M, f, nothing, true)
            for (v, x) in zip(samples, (s.rmse, s.coverage, s.crps, energy, vario))
                v[r] = x
            end
        end
    end
    return NamedTuple{SCORES}(Tuple(map(samples) do v
        (isempty(v) || any(isnan, v)) && return (median = NaN, lower = NaN, upper = NaN)
        m, lo, hi = _interval(v, level)
        (median = m, lower = lo, upper = hi)
    end))
end

"""
    compare(f, obs, sims; level = 0.95, reference = 100)

Compare the statistic `f` of the data `obs` with that of each member of `sims`, as `(; table, score, reference)`.

`table` gives for each component the median and the `level` envelope of the members, `score` the RMSE of the median,
the coverage of the envelope, the mean CRPS, the energy and variogram scores and the number `n` of components, and
`reference` the `(; median, lower, upper)` of these scores when up to `reference` members replace the observation.
Components not finite in the observation or in a member are dropped.
"""
function compare(f, obs::WeatherData, sims::WeatherSimulation; level::Real = 0.95, reference::Integer = 100)
    0 <= level <= 1 || throw(ArgumentError("`level` must be in [0, 1], got $level"))
    reference >= 0 || throw(ArgumentError("`reference` must be nonnegative, got $reference"))
    stations(obs) == stations(sims) ||
        throw(ArgumentError("`obs` and `sims` must have the same stations in the same order"))
    ms = members(sims)
    isempty(ms) && throw(ArgumentError("`sims` has no member"))
    observed = f(obs)
    y = observed.value
    columns = map(ms) do m
        v = f(member(sims, m)).value
        length(v) == length(y) || throw(DimensionMismatch(
            "the statistic has $(length(y)) components on `obs` and $(length(v)) on member $m"))
        v
    end
    X = reduce(hcat, columns)
    X = reshape(X, length(y), length(ms))
    keep = findall(i -> isfinite(y[i]) && all(isfinite, view(X, i, :)), eachindex(y))
    y, X = y[keep], X[keep, :]
    s = _pointwise(y, X, level)
    labels = map(c -> c[keep], Base.structdiff(observed, NamedTuple{(:value,)}))
    table = merge(labels, (observed = y, median = s.median, lower = s.lower, upper = s.upper, covered = s.covered))
    none = isempty(keep)
    score = (rmse = s.rmse, coverage = s.coverage, crps = s.crps, energy = none ? NaN : energy_score(y, X),
        variogram = none ? NaN : variogram_score(y, X), n = length(keep))
    nref = length(ms) > 1 ? min(reference, length(ms)) : 0
    return (; table, score, reference = _reference(X, level, nref))
end

"""
    split_years(data, last_train_year)

Return `(train, test)`: the data up to the end of `last_train_year`, and after it.
"""
function split_years(data::WeatherData, last_train_year::Integer)
    y = year.(dates(data))
    i = searchsortedlast(y, last_train_year)
    0 < i < length(y) || throw(ArgumentError(
        "`last_train_year` must be in $(first(y)):$(last(y) - 1) to leave days on both sides, got $last_train_year"))
    return SWGC._subset(data, 1:i), SWGC._subset(data, i+1:length(y))
end
