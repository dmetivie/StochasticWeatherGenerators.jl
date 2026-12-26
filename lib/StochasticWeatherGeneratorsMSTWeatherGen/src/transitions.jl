# Transitions of the weather-type labels: window counts (the paper's estimator), counts per season level, or a seasonal
# multinomial logit, as a K×K×366 array and as the FittedRegimes that Blocks simulates.

"""
    WeatherTypes(transitions, K)

The regime source of an [`MSTWeatherGen`](@ref): `K` given weather types whose transitions are estimated by
`transitions`, a [`Window`](@ref) or a season value.
"""
struct WeatherTypes{T} <: SWGC.AbstractRegimeSource
    transitions::T
    K::Int
end

"""
    transition_counts(lab::Labels) -> Array{Int,3}

Return the K×K×366 transition counts: `C[i, j, t]` is the number of days of period index `t` with label `i` followed,
the next calendar day, by label `j`.
"""
function transition_counts(lab::Labels)
    C = zeros(Int, lab.K, lab.K, _PERIOD)
    for n in 1:length(lab.z)-1
        lab.dates[n+1] - lab.dates[n] == Day(1) || continue
        C[lab.z[n], lab.z[n+1], lab.n2t[n]] += 1
    end
    return C
end

"""
    fit_transitions(spec, lab::Labels; solver = nothing) -> Array{Float64,3}

Return the K×K×366 transition probabilities of the labels: `A[i, j, t]` is the probability that label `i` on a day of
period index `t` is followed by label `j`.

`spec` is a [`Window`](@ref), or a season value: counts per level for an indicator or constant basis, a seasonal
multinomial logit otherwise. A row without transitions takes the frequencies of the next-day labels of its window or
level.
"""
function fit_transitions(w::Window, lab::Labels; solver = nothing)
    C = transition_counts(lab)
    return _normalize(_window_counts(C, w.L), C)
end

function fit_transitions(season, lab::Labels; solver = nothing)
    C = transition_counts(lab)
    b = season_basis(season)
    b isa NamedTuple && throw(ArgumentError("the transitions take one season value, not a NamedTuple"))
    lv = _levels(b)
    lv === nothing && return _logit_transitions(C, b; solver = _solver(solver))
    lev, L = lv
    W = zeros(lab.K, lab.K, L)
    for t in 1:_PERIOD
        W[:, :, lev[t]] .+= view(C, :, :, t)
    end
    return _normalize(W[:, :, lev], C)
end

_solver(solver) = solver === nothing ? SWGC.default_solver() : solver

# the distance between two period indices on the cyclic 366-day calendar
_cyclic_distance(a, b) = (δ = mod(a - b, _PERIOD); min(δ, _PERIOD - δ))

# the counts of the days within L days of each period index
function _window_counts(C::Array{Int,3}, L::Integer)
    W = zeros(size(C, 1), size(C, 2), _PERIOD)
    for t in 1:_PERIOD, τ in 1:_PERIOD
        _cyclic_distance(t, τ) <= L && (view(W, :, :, t) .+= view(C, :, :, τ))
    end
    return W
end

# the rows of counts as probabilities; an empty row takes the next-day label frequencies of its period index, or of
# all the days when there are none
function _normalize(W::Array{Float64,3}, C::Array{Int,3})
    K = size(W, 1)
    overall = vec(sum(C; dims = (1, 3)))
    sum(overall) > 0 || throw(ArgumentError(
        "the labels have no transition: the path needs two consecutive days with a label"))
    A = similar(W)
    for t in 1:_PERIOD
        next = vec(sum(view(W, :, :, t); dims = 1))
        sum(next) > 0 || (next = overall)
        for i in 1:K
            row = view(W, i, :, t)
            s = sum(row)
            A[i, :, t] .= s > 0 ? row ./ s : next ./ sum(next)
        end
    end
    return A
end

# a multinomial logit of the next label per origin label; an origin without transitions takes the logit of all the
# next labels
function _logit_transitions(C::Array{Int,3}, basis; solver)
    K = size(C, 1)
    B = SPSM.design_matrix(basis, 1:_PERIOD)
    A = zeros(K, K, _PERIOD)
    pooled = nothing
    for i in 1:K
        s = Matrix{Float64}(transpose(view(C, i, :, :)))               # 366 × K
        if sum(s) > 0
            A[i, :, :] .= _logit_probabilities(s, B; solver)
        else
            pooled === nothing && (pooled = _logit_probabilities(
                Matrix{Float64}(transpose(dropdims(sum(C; dims = 1); dims = 1))), B; solver))
            A[i, :, :] .= pooled
        end
    end
    return A
end

# K×366 probabilities of the categories of the counts `s` (366×K) by the multinomial logit of SmoothPeriodicStatsModels on
# the design `B`; categories never seen have probability 0, and the most frequent is the reference
function _logit_probabilities(s::Matrix{Float64}, B::AbstractMatrix; solver)
    K = size(s, 2)
    total = vec(sum(s; dims = 1))
    seen = findall(>(0), total)
    P = zeros(K, _PERIOD)
    if length(seen) == 1
        P[only(seen), :] .= 1
        return P
    end
    ref = seen[argmax(total[seen])]
    cats = [filter(!=(ref), seen); ref]
    Kc = length(cats)
    # the start: the constant log-odds of each category against the reference
    η0 = [log(total[c] / total[ref]) for c in cats[1:Kc-1]]
    β0 = B \ repeat(transpose(η0), size(B, 1))                       # nbasis × (Kc - 1)
    θ = SPSM.solve_unconstrained(SPSM.multinomial_logit_nll, vec(permutedims(β0)), (s[:, cats], B, Kc); solver)
    η = B * transpose(reshape(θ, Kc - 1, :))                         # 366 × (Kc - 1)
    for t in 1:_PERIOD
        m = max(0.0, maximum(view(η, t, :)))
        den = exp(-m) + sum(e -> exp(e - m), view(η, t, :))
        for (l, c) in enumerate(cats)
            P[c, t] = exp((l < Kc ? η[t, l] : 0.0) - m) / den
        end
    end
    return P
end

"""
    fitted_regimes(spec, lab::Labels; solver = nothing) -> FittedRegimes

Return the `Blocks.FittedRegimes` of the labels, with the transitions of [`fit_transitions`](@ref) and the label
climatology, so that `Blocks.simulate_regimes!` draws label paths.
"""
function fitted_regimes(spec, lab::Labels; solver = nothing)
    K = lab.K
    A = K == 1 ? ones(1, 1, _PERIOD) : fit_transitions(spec, lab; solver)
    clim, freq = Blocks._climatology(lab.z, lab.dates, K, _PERIOD)
    return Blocks.FittedRegimes(WeatherTypes(spec, K), nothing, K, A, copy(lab.z), copy(lab.dates), copy(lab.z),
        copy(lab.dates), clim, freq, _path_loglikelihood(A, lab), _transition_dof(spec, K), false)
end

# the loglikelihood of the label path under the transitions
function _path_loglikelihood(A, lab::Labels)
    ll = 0.0
    for n in 1:length(lab.z)-1
        lab.dates[n+1] - lab.dates[n] == Day(1) && (ll += log(A[lab.z[n], lab.z[n+1], lab.n2t[n]]))
    end
    return ll
end

# the number of free transition parameters: 0 for the nonparametric window
_transition_dof(::Window, K) = 0
function _transition_dof(season, K)
    b = season_basis(season)
    lv = _levels(b)
    return K * (K - 1) * (lv === nothing ? SPSM.nbasis(b) : lv[2])
end
