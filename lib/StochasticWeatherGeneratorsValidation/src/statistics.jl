# Statistics of a `WeatherData`, each returned as a column table with label columns and a `value` column.
# Missing values are read as NaN (`WeatherData` holds no NaN of its own).

_values(data, var) = Float64[coalesce(x, NaN) for x in data[var]]

_present(x) = filter(!isnan, x)

_mean(x) = isempty(x) ? NaN : mean(x)
_std(x) = length(x) < 2 ? NaN : std(x)
_quantile(x, p) = isempty(x) ? NaN : quantile(x, p)

# day indices of each group of `by`
function _groups(data, by::Symbol)
    m = month.(dates(data))
    if by === :month
        return collect(1:12), [findall(==(k), m) for k in 1:12]
    elseif by === :season
        seasons = ((12, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
        return [:DJF, :MAM, :JJA, :SON], [findall(in(s), m) for s in seasons]
    elseif by === :all
        return [:all], [collect(eachindex(m))]
    end
    throw(ArgumentError("`by` must be :month, :season or :all, got $(repr(by))"))
end

# station × group table of `f` of the observed values of a station on the days of a group
function _station_table(f, data, var, by)
    R = _values(data, var)
    labels, idx = _groups(data, by)
    st = stations(data)
    D, G = length(st), length(labels)
    value = Float64[f(_present(view(R, s, idx[g]))) for s in 1:D, g in 1:G]
    return NamedTuple{(:station, by, :value)}((repeat(st, G), repeat(labels, inner = D), vec(value)))
end

"""
    wet_probability(data; var = :RR, by = :month)

Return the share of wet days (`> 0`) of each station in each month (or season).
"""
wet_probability(data::WeatherData; var = :RR, by::Symbol = :month) =
    _station_table(x -> _mean(x .> 0), data, var, by)

"""
    mean_wet_amount(data; var = :RR, by = :month)

Return the mean of the positive amounts of each station in each month (or season).
"""
mean_wet_amount(data::WeatherData; var = :RR, by::Symbol = :month) =
    _station_table(x -> _mean(filter(>(0), x)), data, var, by)

"""
    monthly_mean(data; var = :RR)

Return the mean of the daily values of each station in each month.
"""
monthly_mean(data::WeatherData; var = :RR) = _station_table(_mean, data, var, :month)

"""
    monthly_std(data; var = :RR)

Return the standard deviation of the daily values of each station in each month.
"""
monthly_std(data::WeatherData; var = :RR) = _station_table(_std, data, var, :month)

_daysinmonth(::Any, y, m) = Dates.daysinmonth(y, m)
_daysinmonth(::NoLeap365, y, m) = m == 2 ? 28 : Dates.daysinmonth(y, m)
_daysinmonth(::Day360, y, m) = 30

# D × 12 vectors of the totals of the complete months, one value per year
function _monthly_totals(data, var)
    R = _values(data, var)
    d = dates(data)
    cal = SWGC.calendar(data)
    totals = [Float64[] for _ in axes(R, 1), _ in 1:12]
    i = 1
    while i <= length(d)
        y, m = year(d[i]), month(d[i])
        j = i
        while j < length(d) && month(d[j+1]) == m && year(d[j+1]) == y
            j += 1
        end
        if j - i + 1 == _daysinmonth(cal, y, m)
            for s in axes(R, 1)
                total = sum(view(R, s, i:j))
                isnan(total) || push!(totals[s, m], total)
            end
        end
        i = j + 1
    end
    return totals
end

function _totals_table(f, data, var)
    totals = _monthly_totals(data, var)
    st = stations(data)
    return (station = repeat(st, 12), month = repeat(1:12, inner = length(st)), value = Float64[f(x) for x in vec(totals)])
end

"""
    monthly_total_quantile(data; var = :RR, p = 0.9)

Return the `p` quantile over the years of the monthly totals of each station.
"""
monthly_total_quantile(data::WeatherData; var = :RR, p::Real = 0.9) = _totals_table(x -> _quantile(x, p), data, var)

"""
    monthly_total_std(data; var = :RR)

Return the standard deviation over the years of the monthly totals of each station.
"""
monthly_total_std(data::WeatherData; var = :RR) = _totals_table(_std, data, var)

# lengths of the wet (or dry) spells of one station; a missing day ends a spell
_spells(x, wet) = pmf_spell(Int8[isnan(v) ? 2 : v > 0 for v in x], Int(wet))

"""
    mean_spell(data; var = :RR, wet = false)

Return the mean length of the dry (or wet) spells of each station.
"""
function mean_spell(data::WeatherData; var = :RR, wet::Bool = false)
    R = _values(data, var)
    return (station = copy(stations(data)), value = Float64[_mean(_spells(view(R, s, :), wet)) for s in axes(R, 1)])
end

"""
    spell_distribution(data; var = :RR, wet = false, maxlength = 60)

Return the frequency of each length of the dry (or wet) spells of each station, the last length counting the longer ones.
"""
function spell_distribution(data::WeatherData; var = :RR, wet::Bool = false, maxlength::Integer = 60)
    maxlength >= 1 || throw(ArgumentError("`maxlength` must be positive, got $maxlength"))
    R = _values(data, var)
    value = zeros(maxlength, size(R, 1))
    for s in axes(R, 1)
        spells = _spells(view(R, s, :), wet)
        for l in spells
            value[min(l, maxlength), s] += 1
        end
        value[:, s] ./= length(spells)   # NaN without any spell
    end
    st = stations(data)
    return (station = repeat(st, inner = maxlength), length = repeat(1:maxlength, length(st)), value = vec(value))
end

"""
    station_quantile(data; var = :RR, p)

Return the vector of the `p` quantile of all the days of each station.
"""
function station_quantile(data::WeatherData; var = :RR, p::Real)
    R = _values(data, var)
    return Float64[_quantile(_present(view(R, s, :)), p) for s in axes(R, 1)]
end

# pairs of stations i < j, in the order (1,2), (1,3), …, (2,3), …
_pairs(D) = Tuple{Int,Int}[(i, j) for i in 1:D for j in i+1:D]

"""
    pair_probability(data; var = :RR, lag = 0, by = :season)

Return the probability that `station2` is dry and `station1` was dry `lag` days before, for each pair and season (or month).
"""
function pair_probability(data::WeatherData; var = :RR, lag::Integer = 0, by::Symbol = :season)
    lag >= 0 || throw(ArgumentError("`lag` must be nonnegative, got $lag"))
    R = _values(data, var)
    labels, idx = _groups(data, by)
    st = stations(data)
    pairs = _pairs(length(st))
    value = zeros(length(pairs), length(labels))
    inset = falses(size(R, 2))
    for (g, days) in enumerate(idx)
        fill!(inset, false)
        inset[days] .= true
        used = [t for t in days if t > lag && inset[t-lag]]
        for (p, (i, j)) in enumerate(pairs)
            n = dry = 0
            for t in used
                a, b = R[j, t], R[i, t-lag]
                (isnan(a) || isnan(b)) && continue
                n += 1
                dry += !(a > 0) & !(b > 0)
            end
            value[p, g] = dry / n
        end
    end
    s1, s2 = st[first.(pairs)], st[last.(pairs)]
    G = length(labels)
    return NamedTuple{(:station1, :station2, by, :value)}(
        (repeat(s1, G), repeat(s2, G), repeat(labels, inner = length(pairs)), vec(value)))
end

function _correlation(x, y, method, minpairs)
    keep = [!isnan(a) && !isnan(b) for (a, b) in zip(x, y)]
    method === :spearman_wet && (keep .&= (x .> 0) .& (y .> 0))
    a, b = x[keep], y[keep]
    length(a) < (method === :spearman_wet ? max(minpairs, 2) : 2) && return NaN
    (allequal(a) || allequal(b)) && return NaN
    return method === :spearman_wet ? corspearman(a, b) : cor(a, b)
end

"""
    amount_correlation(data; var = :RR, method = :pearson, minpairs = 30)

Return the correlation of each pair of stations: Pearson on all days, or `:spearman_wet` on the days wet at both.
"""
function amount_correlation(data::WeatherData; var = :RR, method::Symbol = :pearson, minpairs::Integer = 30)
    method in (:pearson, :spearman_wet) ||
        throw(ArgumentError("`method` must be :pearson or :spearman_wet, got $(repr(method))"))
    R = _values(data, var)
    rows = [R[s, :] for s in axes(R, 1)]
    st = stations(data)
    pairs = _pairs(length(st))
    value = Float64[_correlation(rows[i], rows[j], method, minpairs) for (i, j) in pairs]
    return (station1 = st[first.(pairs)], station2 = st[last.(pairs)], value = value)
end

"""
    correlation_by_distance(data; var = :RR, bins = 0:50:1000, method = :pearson, minpairs = 30)

Return the mean correlation of the pairs of stations in each distance bin, with their number `n`.
"""
function correlation_by_distance(data::WeatherData; var = :RR, bins::AbstractVector = 0:50:1000,
        method::Symbol = :pearson, minpairs::Integer = 30)
    (length(bins) >= 2 && issorted(bins) && allunique(bins)) ||
        throw(ArgumentError("`bins` must be at least two increasing distances"))
    c = amount_correlation(data; var, method, minpairs).value
    H = distances(data)
    h = Float64[H[i, j] for (i, j) in _pairs(size(H, 1))]
    nb = length(bins) - 1
    value, n = zeros(nb), zeros(Int, nb)
    for (x, d) in zip(c, h)
        (isnan(x) || d < first(bins) || d > last(bins)) && continue
        k = min(searchsortedlast(bins, d), nb)   # the last bin holds its upper edge
        value[k] += x
        n[k] += 1
    end
    value ./= n
    return (distance_lower = Float64.(bins[begin:end-1]), distance_upper = Float64.(bins[begin+1:end]), value = value, n = n)
end

# daily share of stations above `threshold`, NaN on the days with a missing station
function _region_share(data, var, threshold)
    R = _values(data, var)
    D = size(R, 1)
    threshold isa Real || length(threshold) == D ||
        throw(DimensionMismatch("`threshold` has $(length(threshold)) values for $D stations"))
    any(isnan, threshold) && throw(ArgumentError("`threshold` has NaN values"))
    share = map(axes(R, 2)) do t
        r = view(R, :, t)
        any(isnan, r) ? NaN : count(r .> threshold) / D
    end
    return share, D
end

"""
    region_share_pmf(data; var = :RR, threshold = 0, by = :season)

Return the frequency in each season of each share `k/D` of the stations above `threshold` on a day.
"""
function region_share_pmf(data::WeatherData; var = :RR, threshold = 0, by::Symbol = :season)
    share, D = _region_share(data, var, threshold)
    labels, idx = _groups(data, by)
    value = zeros(D + 1, length(labels))
    for (g, days) in enumerate(idx)
        for t in days
            isnan(share[t]) || (value[round(Int, D * share[t])+1, g] += 1)
        end
        value[:, g] ./= sum(view(value, :, g))
    end
    return NamedTuple{(by, :share, :value)}((repeat(labels, inner = D + 1), repeat((0:D) ./ D, length(labels)), vec(value)))
end

"""
    region_share_autocor(data; var = :RR, threshold = 0, lag = 1, by = :season)

Return the autocorrelation in each season of the daily share of the stations above `threshold`.
"""
function region_share_autocor(data::WeatherData; var = :RR, threshold = 0, lag::Integer = 1, by::Symbol = :season)
    lag >= 0 || throw(ArgumentError("`lag` must be nonnegative, got $lag"))
    share, _ = _region_share(data, var, threshold)
    labels, idx = _groups(data, by)
    value = map(idx) do days
        x = _present(share[days])
        (length(x) <= lag || allequal(x)) ? NaN : autocor(x, [Int(lag)])[1]
    end
    return NamedTuple{(by, :value)}((labels, Float64.(value)))
end
