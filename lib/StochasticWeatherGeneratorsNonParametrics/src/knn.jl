# Lag-1 k-nearest-neighbour bootstrap, one draw per day for all stations and variables.

"""
    KNNResampler(; window = 7, k = nothing, variables = nothing)

Generator that resamples observed days, each one the successor of a nearest neighbour of the current day.

The method is the lag-1 k-nearest-neighbour bootstrap of Rajagopalan and Lall (1999), multisite as in Buishand and
Brandsma (2001): all stations and variables of a day are copied together.

- The state of a day is, for each variable, the mean over stations and, for rain (`RR`, `PRCP`, `RO`), the fraction
  of wet stations, each standardized by its calendar-day mean and standard deviation, pooled over ±`window` days.
- The candidates of a calendar day are the training days within ±`window` days of it, cyclically over the year, whose
  day and next day are complete.
- Neighbour `j` of `k` is drawn with probability proportional to `1/j`, ties in distance being broken at random.
  `k = nothing` takes the rounded square root of the number of candidates; a larger `k` than that number takes all.
- `variables = nothing` takes every variable of the data.

Without `past` the chain starts from a random candidate of the first simulated day; `given` is not supported.
"""
struct KNNResampler <: SWGC.AbstractGenerator
    window::Int
    k::Union{Int,Nothing}
    variables::Union{Vector{Symbol},Nothing}
    function KNNResampler(window, k, variables)
        (window isa Integer && !(window isa Bool) && window >= 0) ||
            throw(ArgumentError("`window` must be a non-negative integer, got $(repr(window))"))
        (k === nothing || (k isa Integer && !(k isa Bool) && k >= 1)) ||
            throw(ArgumentError("`k` must be a positive integer or `nothing`, got $(repr(k))"))
        vars = variables === nothing ? nothing :
               variables isa Union{Symbol,AbstractString} ? [Symbol(variables)] : Symbol[Symbol(v) for v in variables]
        vars === nothing || !isempty(vars) || throw(ArgumentError("`variables` is empty; use `nothing` to take all"))
        return new(window, k, vars)
    end
end
KNNResampler(; window = 7, k = nothing, variables = nothing) = KNNResampler(window, k, variables)

"""
    KNNFit()

Fitting algorithm of [`KNNResampler`](@ref), which has nothing to choose.
"""
struct KNNFit <: SWGC.AbstractFitAlgorithm end

SWGC.default_algorithm(::KNNResampler) = KNNFit()
SWGC.capabilities(::Type{KNNResampler}) = (handles_missing = true,)
SWGC.requested_variables(gen::KNNResampler) = gen.variables

"""
    KNNModel(values, days, window, k, wet)

Fitted parameters of a [`KNNResampler`](@ref).

- `values`: D×N×V training values, `NaN` where missing.
- `days`: the calendar day of each training day.
- `wet`: the variables whose fraction of wet stations is a feature.
- `features`: F×N means over stations, followed for each variable of `wet` by its fraction of wet stations.
- `μ`, `σ`: F×366 mean and standard deviation of `features` by calendar day.
- `states`: F×N standardized `features`.
- `candidates`: the training days that can be drawn from each calendar day.
- `ks`: the number of neighbours of each calendar day.
"""
struct KNNModel{T<:KDTree}
    values::Array{Float64,3}
    days::Vector{Int}
    window::Int
    k::Union{Int,Nothing}
    wet::Vector{Bool}
    features::Matrix{Float64}
    μ::Matrix{Float64}
    σ::Matrix{Float64}
    states::Matrix{Float64}
    candidates::Vector{Vector{Int}}
    ks::Vector{Int}
    trees::Vector{Union{Nothing,T}}    # one per calendar day with candidates
end

_circdist(a, b, T) = (d = abs(a - b); min(d, T - d))

const _RAIN = (:RR, :PRCP, :RO)

# mean over the non-missing (non-NaN) values, NaN without any
function _nanmean(x)
    s, n = 0.0, 0
    for v in x
        isnan(v) && continue
        s += v
        n += 1
    end
    return n == 0 ? NaN : s / n
end

# fraction of positive values among the non-missing (non-NaN) ones, NaN without any
function _wetfraction(x)
    w, n = 0, 0
    for v in x
        isnan(v) && continue
        w += v > 0
        n += 1
    end
    return n == 0 ? NaN : w / n
end

# features of the day values `x` (D×V): the means over stations, then the fractions of wet stations of `wet`
_features(x, wet) = vcat([_nanmean(view(x, :, v)) for v in axes(x, 2)],
                         [_wetfraction(view(x, :, v)) for v in axes(x, 2) if wet[v]])

function KNNModel(values::Array{Float64,3}, days::Vector{Int}, window::Int, k::Union{Int,Nothing},
                  wet::AbstractVector{Bool})
    _, N, V = size(values)
    length(wet) == V || throw(DimensionMismatch("`wet` has $(length(wet)) entries for $V variables"))
    T = 366
    means = reduce(hcat, [_features(view(values, :, n, :), wet) for n in 1:N])
    V = size(means, 1)
    pools = [findall(d -> _circdist(d, t, T) <= window, days) for t in 1:T]
    μ, σ = zeros(V, T), ones(V, T)
    for v in 1:V
        all_v = filter(!isnan, means[v, :])
        total = length(all_v) > 1 ? std(all_v) : 0.0
        fallback = total > 0 ? total : 1.0
        for t in 1:T
            x = filter(!isnan, means[v, pools[t]])
            isempty(x) && continue
            μ[v, t] = mean(x)
            s = length(x) > 1 ? std(x) : 0.0
            σ[v, t] = s > 1e-6 * total ? s : fallback    # a constant window, e.g. always dry
        end
    end
    states = Float64[(means[v, n] - μ[v, days[n]]) / σ[v, days[n]] for v in 1:V, n in 1:N]
    complete = [!any(isnan, view(values, :, n, :)) for n in 1:N]
    candidates = [Int[n for n in pools[t] if n < N && complete[n] && complete[n+1]] for t in 1:T]
    all(isempty, candidates) && throw(ArgumentError(
        "no candidate day: KNNResampler needs two consecutive days complete at every station and variable"))
    ks = Int[isempty(c) ? 0 : k === nothing ? max(1, round(Int, sqrt(length(c)))) : min(k, length(c))
             for c in candidates]
    built = [isempty(c) ? nothing : KDTree(states[:, c]) for c in candidates]
    Tree = typeof(something(built...))
    return KNNModel{Tree}(values, days, window, k, collect(Bool, wet), means, μ, σ, states, candidates, ks,
        convert(Vector{Union{Nothing,Tree}}, built))
end

# everything else is derived again on loading
SWGC.to_plain(m::KNNModel) = SWGC.to_plain(m, (values = m.values, days = m.days, window = m.window, k = m.k,
                                                wet = m.wet))
SWGC.from_plain(::Type{KNNModel}, f::NamedTuple, ::VersionNumber) =
    KNNModel(f.values, f.days, f.window, f.k, Bool.(f.wet))

function SWGC.fit_generator(gen::KNNResampler, data, ::KNNFit; kw...)
    vars = variables(data)
    cal = SWGC.calendar(data)
    values = Array{Float64,3}(undef, length(stations(data)), length(dates(data)), length(vars))
    for (v, var) in enumerate(vars)
        values[:, :, v] .= coalesce.(data[var], NaN)
    end
    days = Int[SWGC.period_index(cal, d) for d in dates(data)]
    wet = Bool[var in _RAIN for var in vars]
    return FittedGenerator(gen, KNNModel(values, days, gen.window, gen.k, wet), SWGC.FitInfo(data))
end

# the features of the last day of `past`
function _past_features(past, vars, wet)
    x = Matrix{Float64}(undef, length(stations(past)), length(vars))
    for (v, var) in enumerate(vars)
        var in variables(past) || throw(ArgumentError("`past` has no variable $var"))
        x[:, v] .= coalesce.(view(past[var], :, size(past[var], 2)), NaN)
        all(isnan, view(x, :, v)) && throw(ArgumentError(
            "$var is missing at every station on the last day of `past` ($(last(dates(past))))"))
    end
    return _features(x, wet)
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
    x = zeros(size(m.features, 1))    # features of the current day
    t = 0                             # its calendar day
    if past !== nothing
        x .= _past_features(past, vars, m.wet)
        t = SWGC.period_index(SWGC.calendar(ctx), last(dates(past)))
    end
    z = similar(x)
    for l in 1:SWGC.nsteps(ctx)
        n = if t == 0
            rand(rng, _candidates(m, days[l]))
        else
            z .= (x .- view(m.μ, :, t)) ./ view(m.σ, :, t)
            _neighbour(rng, m, z, t) + 1
        end
        for (v, out) in enumerate(outs)
            out[:, l] .= view(m.values, :, n, v)
        end
        x .= view(m.features, :, n)
        t = days[l]
    end
    return nothing
end
