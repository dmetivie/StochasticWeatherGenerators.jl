# Monthly occurrence tables: closed-form wet frequencies by regime, station, previous days and month.

"""
    _fit_monthly_table(Y, Ypast, z, K, n2t, memory, counting) -> (P, total)

Return the wet frequencies `P` and the day counts `total`, both K×D×H×12 with H = 2^memory, of the D×N occurrences `Y`.

The state `h = 1 + Σᵢ Y[s, n-i] 2^(memory-i)` is read from the days before `n`; `Ypast` holds the days before the
first column, and without it the first `memory` days only serve as lags. `counting = :legacy` (K = 1) counts the days of
each month of `[Ypast Y]` as one sequence, as the legacy `fit_markov_chain` does on a window without `Ypast`.
"""
function _fit_monthly_table(Y::AbstractMatrix{Bool}, Ypast::Union{Nothing,AbstractMatrix{Bool}},
        z::AbstractVector{<:Integer}, K::Integer, n2t::AbstractVector{<:Integer}, memory::Integer, counting::Symbol)
    D, N = size(Y)
    memory >= 0 || throw(ArgumentError("memory must be at least 0, got $memory"))
    counting in (:calendar, :legacy) ||
        throw(ArgumentError("counting must be :calendar or :legacy, got $(repr(counting))"))
    (length(z) == N && length(n2t) == N) || throw(DimensionMismatch(
        "Y has $N days, but z has $(length(z)) and n2t has $(length(n2t)) entries"))
    all(k -> 1 <= k <= K, z) || throw(ArgumentError("the regimes must lie in 1:$K"))
    all(t -> 1 <= t <= _PERIOD, n2t) || throw(ArgumentError("the period indices must lie in 1:$_PERIOD"))
    H = 1 << memory
    wet = zeros(Int, K, D, H, 12)
    total = zeros(Int, K, D, H, 12)
    if counting === :legacy
        K == 1 || throw(ArgumentError("counting = :legacy needs a single regime, got K = $K"))
        _count_legacy!(wet, total, Y, Ypast, n2t, memory)
    else
        _count_calendar!(wet, total, Y, Ypast, z, n2t, memory)
    end
    P = zeros(Float64, size(wet))
    for I in eachindex(P)
        total[I] > 0 && (P[I] = wet[I] / total[I])
    end
    _warn_unobserved(total, memory)
    return P, total
end

# every day with `memory` days before it in the series or in `Ypast`; the lags are the true previous days
function _count_calendar!(wet, total, Y, Ypast, z, n2t, M)
    D, N = size(Y)
    Mp = 0
    if Ypast !== nothing
        size(Ypast, 1) == D || throw(DimensionMismatch("Ypast has $(size(Ypast, 1)) stations, Y has $D"))
        Mp = size(Ypast, 2)
        Mp >= M || throw(ArgumentError("Ypast has $Mp days, but the memory is $M"))
    end
    for n in (Ypast === nothing ? M + 1 : 1):N
        m = month_of_index(n2t[n])
        k = z[n]
        for s in 1:D
            h = 1
            for i in 1:M
                lag = n - i >= 1 ? Y[s, n-i] : Ypast[s, Mp+n-i]
                h += Int(lag) << (M - i)
            end
            total[k, s, h, m] += 1
            wet[k, s, h, m] += Y[s, n]
        end
    end
    return nothing
end

# the days of each month in date order as one sequence, state = the `memory` days before the outcome (oldest first);
# the last `memory` days of `Ypast` precede `Y` and belong to the month of their period index
function _count_legacy!(wet, total, Y0, Ypast, n2t0, M)
    D = size(Y0, 1)
    if Ypast !== nothing && M > 0
        size(Ypast, 1) == D || throw(DimensionMismatch("Ypast has $(size(Ypast, 1)) stations, Y has $D"))
        size(Ypast, 2) >= M || throw(ArgumentError("Ypast has $(size(Ypast, 2)) days, but the memory is $M"))
        Y = hcat(Ypast[:, end-M+1:end], Y0)
        n2t = vcat([mod1(first(n2t0) - (M - k + 1), _PERIOD) for k in 1:M], n2t0)
    else
        Y, n2t = Y0, n2t0
    end
    months = [month_of_index(t) for t in n2t]
    for m in 1:12
        idx = findall(==(m), months)
        for s in 1:D
            seq = Y[s, idx]
            for i in 1:length(seq)-M
                h = 1
                for j in 1:M
                    h += Int(seq[i+j-1]) << (j - 1)
                end
                total[1, s, h, m] += 1
                wet[1, s, h, m] += seq[i+M]
            end
        end
    end
    return nothing
end

function _warn_unobserved(total, memory)
    cells = findall(iszero, total)
    isempty(cells) && return nothing
    shown = join(("regime $(c[1]), station $(c[2]), previous days $(_lags_text(c[3] - 1, memory)), month $(c[4])"
                  for c in first(cells, 3)), "; ")
    @warn "Monthly occurrence tables: $(length(cells)) of $(length(total)) cells were never observed and get the wet " *
          "probability 0. First: $shown" * (length(cells) > 3 ? "; …" : "")
    return nothing
end

# the previous days of state index `h - 1`, oldest first, as a 0/1 string
_lags_text(h0::Integer, M::Integer) = M == 0 ? "none" : join((h0 >> (i - 1)) & 1 for i in 1:M)

"""
    _monthly_loglik(P, total) -> (loglik, dof)

Return the log-likelihood of the monthly tables `P` with day counts `total`, and the number of observed cells.
"""
function _monthly_loglik(P::AbstractArray{<:Real,4}, total::AbstractArray{<:Integer,4})
    size(P) == size(total) || throw(DimensionMismatch("P is $(size(P)), total is $(size(total))"))
    loglik = 0.0
    dof = 0
    for I in eachindex(P)
        n = total[I]
        n == 0 && continue
        dof += 1
        p = P[I]
        wet = round(Int, p * n)
        wet > 0 && (loglik += wet * log(p))
        n > wet && (loglik += (n - wet) * log1p(-p))
    end
    return loglik, dof
end
