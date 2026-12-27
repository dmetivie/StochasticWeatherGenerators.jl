# Multisite nearest-neighbour resampling of Buishand and Brandsma (2001), one draw per day for all stations and variables.

"""
    KNNResampler(; window = 30, k = 5, threshold = 0.1, variables = nothing)

Generator that resamples observed days, each one the successor of a nearest neighbour of the previous simulated day.

The method is the unconditional multisite nearest-neighbour resampling of Buishand and Brandsma (2001), model UE of
Beersma, Buishand and Wójcik (2001), which extends the lag-1 bootstrap of Rajagopalan and Lall (1999):

- Each station is standardized by smooth calendar-day statistics: rain (`RR`, `PRCP`, `RO`) is divided by the mean
  wet-day amount, other variables are centred by the mean and divided by the standard deviation. The statistics of each
  calendar day are smoothed over the year with Friedman's supersmoother.
- The feature vector of a day holds, for each variable, the mean of the standardized values over stations and, for
  rain, the fraction of stations with at least `threshold` (mm). The distance is Euclidean with weights 2 for the rain
  means, 4 for the wet fractions and 1 for the other variables.
- The candidates of a calendar day are the training days within ±`window` days of it, cyclically over the year, whose
  day and next day are complete.
- Neighbour `j` of `k` is drawn with probability proportional to `1/j`, ties in distance being broken at random; a
  larger `k` than the number of candidates takes all. The observed values of its successor, at every station and
  variable, are the simulated day.
- `variables = nothing` takes every variable of the data.

Without `past` the chain starts from a random candidate of the first simulated day; `given` is not supported.
"""
struct KNNResampler <: SWGC.AbstractGenerator
    window::Int
    k::Int
    threshold::Float64
    variables::Union{Vector{Symbol},Nothing}
    function KNNResampler(window, k, threshold, variables)
        (window isa Integer && !(window isa Bool) && window >= 0) ||
            throw(ArgumentError("`window` must be a non-negative integer, got $(repr(window))"))
        (k isa Integer && !(k isa Bool) && k >= 1) ||
            throw(ArgumentError("`k` must be a positive integer, got $(repr(k))"))
        (threshold isa Real && !(threshold isa Bool) && isfinite(threshold) && threshold > 0) ||
            throw(ArgumentError("`threshold` must be a positive number, got $(repr(threshold))"))
        vars = variables === nothing ? nothing :
               variables isa Union{Symbol,AbstractString} ? [Symbol(variables)] : Symbol[Symbol(v) for v in variables]
        vars === nothing || !isempty(vars) || throw(ArgumentError("`variables` is empty; use `nothing` to take all"))
        return new(window, k, threshold, vars)
    end
end
KNNResampler(; window = 30, k = 5, threshold = 0.1, variables = nothing) =
    KNNResampler(window, k, threshold, variables)

"""
    KNNFit()

Fitting algorithm of [`KNNResampler`](@ref), which has nothing to choose.
"""
struct KNNFit <: SWGC.AbstractFitAlgorithm end

SWGC.default_algorithm(::KNNResampler) = KNNFit()
SWGC.capabilities(::Type{KNNResampler}) = (handles_missing = true,)
SWGC.requested_variables(gen::KNNResampler) = gen.variables

"""
    KNNModel(values, days, window, k, threshold, rain)

Fitted parameters of a [`KNNResampler`](@ref).

- `values`: D×N×V training values, `NaN` where missing.
- `days`: the calendar day of each training day.
- `rain`: the variables standardized as rain, whose fraction of wet stations is a feature.
- `center`, `scale`: D×366×V smooth calendar-day statistics; a station value `x` is standardized as
  `(x - center) / scale`.
- `features`: F×N mean standardized value of each variable, followed by the wet fraction of each rain variable.
- `weights`: the weight of each feature in the distance.
- `states`: F×N `features` multiplied by the square root of `weights`.
- `candidates`: the training days that can be drawn from each calendar day.
- `ks`: the number of neighbours of each calendar day.
"""
struct KNNModel{T<:KDTree}
    values::Array{Float64,3}
    days::Vector{Int}
    window::Int
    k::Int
    threshold::Float64
    rain::Vector{Bool}
    center::Array{Float64,3}
    scale::Array{Float64,3}
    features::Matrix{Float64}
    weights::Vector{Float64}
    states::Matrix{Float64}
    candidates::Vector{Vector{Int}}
    ks::Vector{Int}
    trees::Vector{Union{Nothing,T}}    # one per calendar day with candidates
end

_circdist(a, b, T) = (d = abs(a - b); min(d, T - d))

const _RAIN = (:RR, :PRCP, :RO)
const _PERIOD = 366
const _PAD = 30           # calendar days wrapped at each end of the year before smoothing
const _WEIGHT_AMOUNT = 2.0
const _WEIGHT_WET = 4.0
const _WEIGHT_OTHER = 1.0

# Running-lines smooth of `y` on sorted `x` over the `h` nearest indices on each side, and the absolute
# leave-one-out residuals.
function _runlines(x, y, h)
    n = length(x)
    fit, cv = similar(y, Float64), similar(y, Float64)
    for i in 1:n
        lo, hi = max(1, i - h), min(n, i + h)
        m = hi - lo + 1
        xm = sum(view(x, lo:hi)) / m
        ym = sum(view(y, lo:hi)) / m
        sxx = sum(j -> abs2(x[j] - xm), lo:hi)
        sxy = sum(j -> (x[j] - xm) * (y[j] - ym), lo:hi)
        b = sxx > 0 ? sxy / sxx : 0.0
        fit[i] = ym + b * (x[i] - xm)
        hii = 1 / m + (sxx > 0 ? abs2(x[i] - xm) / sxx : 0.0)
        cv[i] = hii < 1 - 1e-10 ? abs(y[i] - fit[i]) / (1 - hii) : abs(y[i] - fit[i])
    end
    return fit, cv
end

"""
    supersmoother(x, y)

Friedman's (1984) supersmoother of `y` on sorted `x`, with spans 0.05, 0.2 and 0.5 and no bass enhancement.
"""
function supersmoother(x::AbstractVector, y::AbstractVector)
    n = length(x)
    length(y) == n || throw(DimensionMismatch("`x` has $n points and `y` has $(length(y))"))
    n < 5 && return fill(sum(y) / max(n, 1), n)
    spans = (0.05, 0.2, 0.5)
    h(s) = max(2, round(Int, s * n / 2))
    fits = [_runlines(x, y, h(s)) for s in spans]
    resid = [first(_runlines(x, last(f), h(spans[2]))) for f in fits]
    best = [spans[argmin(ntuple(s -> resid[s][i], 3))] for i in 1:n]
    span = clamp.(first(_runlines(x, best, h(spans[2]))), spans[1], spans[3])
    mixed = map(1:n) do i
        s = span[i]
        a, b = s <= spans[2] ? (1, 2) : (2, 3)
        f = (s - spans[a]) / (spans[b] - spans[a])
        return (1 - f) * first(fits[a])[i] + f * first(fits[b])[i]
    end
    return first(_runlines(x, mixed, h(spans[1])))
end

# Smooth of the calendar-day statistic `s` (NaN where unknown) over the cyclic year, `_PAD` days wrapped at each end.
function _smooth_cyclic(s::AbstractVector)
    T = length(s)
    pos = [(d - T, s[d]) for d in T-_PAD+1:T]
    append!(pos, [(d, s[d]) for d in 1:T])
    append!(pos, [(d + T, s[d]) for d in 1:_PAD])
    filter!(p -> isfinite(p[2]), pos)
    isempty(pos) && return fill(NaN, T)
    x, y = Float64[first(p) for p in pos], Float64[last(p) for p in pos]
    sm = supersmoother(x, y)
    # linear interpolation at each calendar day, including those without a statistic
    return map(1:T) do d
        j = searchsortedfirst(x, d)
        j > length(x) && return sm[end]
        (x[j] == d || j == 1) && return sm[j]
        f = (d - x[j-1]) / (x[j] - x[j-1])
        return (1 - f) * sm[j-1] + f * sm[j]
    end
end

# D×T×V centre and scale of each station, calendar day and variable
function _calendar_scales(values, days, rain, threshold)
    D, _, V = size(values)
    T = _PERIOD
    center, scale = zeros(D, T, V), ones(D, T, V)
    bydays = [findall(==(t), days) for t in 1:T]
    for v in 1:V, i in 1:D
        x = view(values, i, :, v)
        if rain[v]
            raw = [(w = filter(y -> y >= threshold, x[bydays[t]]); isempty(w) ? NaN : mean(w)) for t in 1:T]
            fallback = (w = filter(y -> y >= threshold, x); isempty(w) ? 1.0 : mean(w))
            sm = _smooth_cyclic(raw)
            scale[i, :, v] .= [isfinite(s) && s > 1e-3 * fallback ? s : fallback for s in sm]
        else
            obs = [filter(!isnan, x[bydays[t]]) for t in 1:T]
            all_x = filter(!isnan, x)
            total = length(all_x) > 1 ? std(all_x) : 0.0
            fallback = total > 0 ? total : 1.0
            m = _smooth_cyclic([isempty(o) ? NaN : mean(o) for o in obs])
            s = _smooth_cyclic([length(o) > 1 ? std(o) : NaN for o in obs])
            center[i, :, v] .= [isfinite(c) ? c : (isempty(all_x) ? 0.0 : mean(all_x)) for c in m]
            scale[i, :, v] .= [isfinite(σ) && σ > 1e-6 * fallback ? σ : fallback for σ in s]
        end
    end
    return center, scale
end

# features of the day values `x` (D×V) on calendar day `t`
function _features(x, t, center, scale, rain, threshold)
    D, V = size(x)
    f = Float64[]
    for v in 1:V
        s, n = 0.0, 0
        for i in 1:D
            isnan(x[i, v]) && continue
            s += (x[i, v] - center[i, t, v]) / scale[i, t, v]
            n += 1
        end
        push!(f, n == 0 ? NaN : s / n)
    end
    for v in 1:V
        rain[v] || continue
        w, n = 0, 0
        for i in 1:D
            isnan(x[i, v]) && continue
            w += x[i, v] >= threshold
            n += 1
        end
        push!(f, n == 0 ? NaN : w / n)
    end
    return f
end

_weights(rain) = vcat([r ? _WEIGHT_AMOUNT : _WEIGHT_OTHER for r in rain], fill(_WEIGHT_WET, count(rain)))

function KNNModel(values::Array{Float64,3}, days::Vector{Int}, window::Int, k::Int, threshold::Real,
                  rain::AbstractVector{Bool})
    _, N, V = size(values)
    length(rain) == V || throw(DimensionMismatch("`rain` has $(length(rain)) entries for $V variables"))
    T = _PERIOD
    center, scale = _calendar_scales(values, days, rain, threshold)
    features = reduce(hcat, [_features(view(values, :, n, :), days[n], center, scale, rain, threshold) for n in 1:N])
    weights = _weights(rain)
    states = sqrt.(weights) .* features
    pools = [findall(d -> _circdist(d, t, T) <= window, days) for t in 1:T]
    complete = [!any(isnan, view(values, :, n, :)) for n in 1:N]
    candidates = [Int[n for n in pools[t] if n < N && complete[n] && complete[n+1]] for t in 1:T]
    all(isempty, candidates) && throw(ArgumentError(
        "no candidate day: KNNResampler needs two consecutive days complete at every station and variable"))
    ks = Int[min(k, length(c)) for c in candidates]
    built = [isempty(c) ? nothing : KDTree(states[:, c]) for c in candidates]
    Tree = typeof(something(built...))
    return KNNModel{Tree}(values, days, window, k, Float64(threshold), collect(Bool, rain), center, scale, features,
        weights, states, candidates, ks, convert(Vector{Union{Nothing,Tree}}, built))
end

# everything else is derived again on loading
SWGC.to_plain(m::KNNModel) = SWGC.to_plain(m, (values = m.values, days = m.days, window = m.window, k = m.k,
                                                threshold = m.threshold, rain = m.rain))
SWGC.from_plain(::Type{KNNModel}, f::NamedTuple, ::VersionNumber) =
    KNNModel(f.values, f.days, f.window, f.k, f.threshold, Bool.(f.rain))

function SWGC.fit_generator(gen::KNNResampler, data, ::KNNFit; kw...)
    vars = variables(data)
    cal = SWGC.calendar(data)
    values = Array{Float64,3}(undef, length(stations(data)), length(dates(data)), length(vars))
    for (v, var) in enumerate(vars)
        values[:, :, v] .= coalesce.(data[var], NaN)
    end
    days = Int[SWGC.period_index(cal, d) for d in dates(data)]
    rain = Bool[var in _RAIN for var in vars]
    return FittedGenerator(gen, KNNModel(values, days, gen.window, gen.k, gen.threshold, rain), SWGC.FitInfo(data))
end

# the weighted features of the last day of `past`, of calendar day `t`
function _past_state(m::KNNModel, past, vars, t)
    x = Matrix{Float64}(undef, length(stations(past)), length(vars))
    size(x, 1) == size(m.values, 1) || throw(DimensionMismatch(
        "`past` has $(size(x, 1)) stations and the training data $(size(m.values, 1))"))
    for (v, var) in enumerate(vars)
        var in variables(past) || throw(ArgumentError("`past` has no variable $var"))
        x[:, v] .= coalesce.(view(past[var], :, size(past[var], 2)), NaN)
        all(isnan, view(x, :, v)) && throw(ArgumentError(
            "$var is missing at every station on the last day of `past` ($(last(dates(past))))"))
    end
    return sqrt.(m.weights) .* _features(x, t, m.center, m.scale, m.rain, m.threshold)
end

function _candidates(m::KNNModel, t)
    c = m.candidates[t]
    isempty(c) && throw(ArgumentError(
        "no training day to draw from for calendar day $t within ±$(m.window) days; " *
        "use a larger `window` or more data"))
    return c
end

# index in the training data of a neighbour of state `z` among the candidates of calendar day `t`
function _neighbour(rng, m::KNNModel, z, t)
    cands = _candidates(m, t)
    tree = m.trees[t]
    k = m.ks[t]
    dist = sort!(last(knn(tree, z, k)))
    # rank j with probability ∝ 1/j
    u = rand(rng) * sum(inv, 1:k)
    j, acc = 1, 1.0
    while j < k && u > acc
        j += 1
        acc += 1 / j
    end
    # a uniform draw among the candidates at the distance of rank j, so that ties do not favour some years
    r = dist[j]
    tol = 1e-10 * (1 + r)
    ties = sort!(inrange(tree, z, r + tol))
    filter!(ties) do i
        d = sqrt(sum(abs2(z[v] - m.states[v, cands[i]]) for v in eachindex(z)))
        return d >= r - tol
    end
    return cands[rand(rng, ties)]
end

function SWGC.simulate_member!(rng, buf, g::FittedGenerator{KNNResampler}, ctx)
    isempty(SWGC.given(ctx)) || throw(ArgumentError("KNNResampler does not support `given`"))
    m = params(g)
    vars = variables(g)
    outs = [buf[v] for v in vars]
    days = SWGC.period_indices(ctx)
    past = SWGC.past(ctx)
    z = zeros(size(m.states, 1))    # state of the current day
    t = 0                           # its calendar day
    if past !== nothing
        t = SWGC.period_index(SWGC.calendar(ctx), last(dates(past)))
        z .= _past_state(m, past, vars, t)
    end
    for l in 1:SWGC.nsteps(ctx)
        n = t == 0 ? rand(rng, _candidates(m, days[l])) : _neighbour(rng, m, z, t) + 1
        for (v, out) in enumerate(outs)
            out[:, l] .= view(m.values, :, n, v)
        end
        z .= view(m.states, :, n)
        t = days[l]
    end
    return nothing
end
