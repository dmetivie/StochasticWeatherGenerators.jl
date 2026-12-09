# The Empirical margin: one table per (season level, label, site), a piecewise-linear cdf through the plotting
# positions of the values and logistic tails beyond them, stored in flat typed arrays.

"""
    EmpiricalTables

The tables of an `Empirical` margin, one per cell (season level, label, site), stored end to end: cell `c` holds the
sorted distinct values `x[offsets[c]+1:offsets[c+1]]` and the cdf `F` at them, the coefficients `a[c]`, `b[c]` of its
logistic tails, the `floor` below which no value goes, and the number of sites `npooled[c]` whose values it holds.
`level[t]` is the season level of period index `t`, and `dims` is (levels, labels, sites).
"""
struct EmpiricalTables
    level::Vector{Int}
    dims::NTuple{3,Int}
    offsets::Vector{Int}
    x::Vector{Float64}
    F::Vector{Float64}
    a::Vector{Float64}
    b::Vector{Float64}
    floor::Vector{Float64}
    npooled::Vector{Int}
end

# the cell of (level l, label k, site s)
@inline _cell(T::EmpiricalTables, l, k, s) = l + T.dims[1] * ((k - 1) + T.dims[2] * (s - 1))
@inline _cellrange(T::EmpiricalTables, c) = (T.offsets[c] + 1):T.offsets[c+1]

# ---------------------------------------------------------------- one table

# the distinct sorted values of `v`, the cdf at them (the plotting positions (r - 1/2)/n of their mid-ranks) and the
# logistic fit (a, b) of that cdf; NaN coefficients with fewer than two distinct values
function _table(v::Vector{Float64})
    n = length(v)
    n == 0 && return Float64[], Float64[], NaN, NaN
    sort!(v)
    x, F, w = Float64[], Float64[], Float64[]
    i = 1
    while i <= n
        j = i
        while j < n && v[j+1] == v[i]
            j += 1
        end
        push!(x, v[i])
        push!(F, ((i + j) / 2 - 0.5) / n)
        push!(w, j - i + 1)
        i = j + 1
    end
    length(x) < 2 && return x, F, NaN, NaN
    a, b = _logistic_fit(x, w, F)
    return x, F, a, b
end

# the maximum-likelihood logistic curve logistic(a + b x) of the fractions `q` at `x` with weights `w`, by Newton's
# method (iteratively reweighted least squares) with step halving, on standardized x
function _logistic_fit(x, w, q)
    W = sum(w)
    m = sum(w .* x) / W
    sd = sqrt(sum(w .* (x .- m) .^ 2) / W)
    u = (x .- m) ./ sd
    ℓ(β0, β1) = -sum(w[j] * (q[j] * log1pexp(-(β0 + β1 * u[j])) + (1 - q[j]) * log1pexp(β0 + β1 * u[j]))
                     for j in eachindex(u))
    # start: the weighted least squares of logit(q) on u
    y = logit.(q)
    ȳ = sum(w .* y) / W
    β1 = sum(w .* u .* (y .- ȳ)) / sum(w .* u .^ 2)
    β0 = ȳ
    cur = ℓ(β0, β1)
    for _ in 1:100
        g0 = g1 = h00 = h01 = h11 = 0.0
        for j in eachindex(u)
            p = logistic(β0 + β1 * u[j])
            r, h = w[j] * (q[j] - p), w[j] * p * (1 - p)
            g0 += r
            g1 += r * u[j]
            h00 += h
            h01 += h * u[j]
            h11 += h * u[j]^2
        end
        det = h00 * h11 - h01^2
        Δ0, Δ1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        step = 1.0
        new = ℓ(β0 + Δ0, β1 + Δ1)
        while !(new >= cur) && step > 1e-12
            step /= 2
            new = ℓ(β0 + step * Δ0, β1 + step * Δ1)
        end
        β0, β1 = β0 + step * Δ0, β1 + step * Δ1
        cur = new
        max(abs(step * Δ0), abs(step * Δ1)) < 1e-12 && break
    end
    return β0 - β1 * m / sd, β1 / sd
end

# log of logistic(a + b y) and of its complement
@inline _logF(a, b, y) = -log1pexp(-(a + b * y))
@inline _logS(a, b, y) = -log1pexp(a + b * y)

# log of logistic(a + b y) - logistic(a + b floor), the logistic mass between the floor and y
@inline _logG(a, b, f, y) = f == -Inf ? _logF(a, b, y) : _logF(a, b, y) + log1mexp(min(_logF(a, b, f) - _logF(a, b, y), 0.0))

# the cdf of the cell at y
function _cell_cdf(T::EmpiricalTables, c::Int, y::Float64)
    r = _cellrange(T, c)
    n = length(r)
    n == 0 && return 0.5
    x, F = view(T.x, r), view(T.F, r)
    n == 1 && return F[1]
    a, b, f = T.a[c], T.b[c], T.floor[c]
    if y < x[1]
        (y <= f || f >= x[1]) && return 0.0
        return F[1] * exp(_logG(a, b, f, y) - _logG(a, b, f, x[1]))
    elseif y > x[n]
        return 1 - (1 - F[n]) * exp(_logS(a, b, y) - _logS(a, b, x[n]))
    end
    j = searchsortedlast(x, y)
    j == n && return F[n]
    return F[j] + (F[j+1] - F[j]) * (y - x[j]) / (x[j+1] - x[j])
end

# the inverse of the cdf of the cell at u in (0, 1)
function _cell_quantile(T::EmpiricalTables, c::Int, u::Float64)
    r = _cellrange(T, c)
    n = length(r)
    n == 0 && return T.floor[c]
    x, F = view(T.x, r), view(T.F, r)
    n == 1 && return x[1]
    a, b, f = T.a[c], T.b[c], T.floor[c]
    if u < F[1]
        f >= x[1] && return x[1]
        logG = log(u / F[1]) + _logG(a, b, f, x[1])
        logF = f == -Inf ? logG : logaddexp(_logF(a, b, f), logG)
        return clamp((logF - log1mexp(min(logF, -eps())) - a) / b, f, x[1])
    elseif u > F[n]
        logS = log((1 - u) / (1 - F[n])) + _logS(a, b, x[n])
        return max((log1mexp(min(logS, -eps())) - logS - a) / b, x[n])
    end
    j = searchsortedlast(view(F, 1:n), u)
    j == n && return x[n]
    return x[j] + (x[j+1] - x[j]) * (u - F[j]) / (F[j+1] - F[j])
end

# ---------------------------------------------------------------- the tables of a variable

"""
    empirical_tables(X, lab::Labels, lev, L; lower = -Inf, distances = nothing) -> EmpiricalTables

Build the tables of the D×N values `X` for the season levels `lev[t]` (1 to `L`) and the labels `lab`.

With `lower` finite (a censored variable), the tables hold the values above `lower`, and a cell where at least 80 % of
the values are at or below it adds the values of its nearest sites (by `distances`) until it holds 50 values above
it. A cell without days takes the days of its label in the whole year.
"""
function empirical_tables(X::AbstractMatrix, lab::Labels, lev::Vector{Int}, L::Int; lower::Float64 = -Inf,
        distances = nothing)
    D, N = size(X)
    K = lab.K
    censored = lower > -Inf
    days = [Int[] for _ in 1:L, _ in 1:K]
    year = [Int[] for _ in 1:K]
    for n in 1:N
        push!(days[lev[lab.n2t[n]], lab.z[n]], n)
        push!(year[lab.z[n]], n)
    end
    ncell = L * K * D
    offsets = zeros(Int, ncell + 1)
    xs, Fs = Float64[], Float64[]
    a, b, fl = fill(NaN, ncell), fill(NaN, ncell), fill(-Inf, ncell)
    npooled = zeros(Int, ncell)
    c = 0
    for s in 1:D, k in 1:K, l in 1:L               # the order of `_cell`
        c += 1
        idx = isempty(days[l, k]) ? year[k] : days[l, k]
        if censored
            vals, _, _, npooled[c] = _pooled_values(X, s, idx, lower, distances)
        else
            vals, npooled[c] = Float64[X[s, n] for n in idx], 1
        end
        x, F, a[c], b[c] = _table(vals)
        fl[c] = censored ? lower : (!isempty(x) && x[1] >= 0 ? 0.0 : -Inf)
        append!(xs, x)
        append!(Fs, F)
        offsets[c+1] = length(xs)
    end
    return EmpiricalTables(lev, (L, K, D), offsets, xs, Fs, a, b, fl, npooled)
end

# the values above `lower` of site `s` on the days `idx` and their days, the site's own first: pooled with those of the
# nearest sites when at least 80 % are at or below it, until there are 50 (R's rule); with the number of the site's own
# and the number of sites used. The pooling of the censored Empirical and Parametric margins.
function _pooled_values(X, s, idx, lower, distances)
    vals, days = Float64[], Int[]
    _push_above!(vals, days, X, s, idx, lower)
    own = length(vals)
    1 - own / length(idx) >= 0.8 && own < 50 && size(X, 1) > 1 || return vals, days, own, 1
    distances === nothing && throw(ArgumentError(
        "a censored cell with few values pools its nearest sites, which needs the distances between the sites: add " *
        "LAT and LON (or X and Y) to the data"))
    np = 1
    for s2 in sortperm(view(distances, s, :))
        s2 == s && continue
        length(vals) >= 50 && break
        _push_above!(vals, days, X, s2, idx, lower)
        np += 1
    end
    return vals, days, own, np
end

function _push_above!(vals, days, X, s, idx, lower)
    for n in idx
        y = X[s, n]
        y > lower || continue
        push!(vals, y)
        push!(days, n)
    end
    return nothing
end
