# The simulation: the label path, the latent field by a regime-switching vector autoregression of order M on the
# factors of the (label, node) cells, then the margins.

"""
    LatentFactors

The factors of the vector autoregression of the latent field, per (label, node) cell that the labels can visit.

`node[t]` is the node of period index `t` and `nodes[ν]` the period index where the covariance of node `ν` is taken;
`cell[k, ν]` is the index in `factors` of the cell of label `k` and node `ν` (0 when it is never visited); and
`factors[c][m + 1] = (W, L)` holds the regression `W` of a day on its `m` previous days (the most recent first) and a
factor `L` with `L Lᵀ` its residual covariance, for `m = 0, …, order`.
"""
struct LatentFactors
    order::Int
    nodes::Vector{Int}
    node::Vector{Int}
    cell::Matrix{Int}
    factors::Vector{Vector{Tuple{Matrix{Float64},Matrix{Float64}}}}
end

"""
    factor_bytes(F::LatentFactors) -> Int

Return the memory of the cached factors, in bytes.
"""
factor_bytes(F::LatentFactors) = sum((sizeof(W) + sizeof(L) for f in F.factors for (W, L) in f); init = 0)

# the nodes of a season: the levels of an indicator or constant season (the first period index of each), else `n`
# evenly spaced period indices, each period index taking its nearest node on the cyclic calendar
function _nodes(season, n::Integer)
    lv = season isa NamedTuple ? nothing : _levels(season_basis(season))
    if lv !== nothing
        lev, L = lv
        return Int[something(findfirst(==(l), lev), 0) for l in 1:L], lev
    end
    n = min(Int(n), 366)
    τ = [floor(Int, 366 * (j - 0.5) / n) + 1 for j in 1:n]
    return τ, [argmin(j -> _cyclic_distance(t, τ[j]), 1:n) for t in 1:366]
end

# the period indices of the day before a day of period index t: 29 February (60) is skipped by the years without it
_previous(t) = t == 1 ? (366,) : t == 61 ? (60, 59) : (t - 1,)

"""
    visited_labels(R::FittedRegimes) -> BitMatrix

Return the K×366 matrix of the labels that a simulated path can take at each period index: a first day from the label
climatology, then the transitions with a positive probability.
"""
function visited_labels(R)
    K = R.K
    reach = BitMatrix(R.clim .> 0)
    changed = true
    while changed
        changed = false
        for t in 1:366, k in 1:K
            reach[k, t] && continue
            if any(reach[j, s] && R.A[j, k, s] > 0 for s in _previous(t) for j in 1:K)
                reach[k, t] = true
                changed = true
            end
        end
    end
    return reach
end

# a factor L with L Lᵀ = Σ: the Cholesky factor, or the square root of the nonnegative part of the spectrum when Σ is
# singular in floating point
function _lower_factor(Σ::AbstractMatrix)
    S = Symmetric(Matrix{Float64}(Σ))
    F = cholesky(S; check = false)
    issuccess(F) && return Matrix(F.L)
    E = eigen(S)
    return E.vectors * Diagonal(sqrt.(max.(E.values, 0.0)))
end

"""
    latent_factors(c::CovarianceFit, R::FittedRegimes, distances, order, nodes) -> LatentFactors

Build the factors of the vector autoregression of order `order` of the latent field for each (label, node) cell that
the labels of `R` can visit, from the covariance `c` at the period index of the node.
"""
function latent_factors(c::CovarianceFit, R, distances::AbstractMatrix, order::Integer, nodes::Integer)
    τ, node = _nodes(c.season, nodes)
    K, nn = _nlabels(c), length(τ)
    R.K == K || throw(DimensionMismatch("the regimes have $(R.K) labels and the covariance $K"))
    reach = visited_labels(R)
    cell = zeros(Int, K, nn)
    for t in 1:366, k in 1:K
        reach[k, t] && (cell[k, node[t]] = 1)
    end
    todo = [(k, ν) for ν in 1:nn for k in 1:K if cell[k, ν] == 1]
    factors = Vector{Vector{Tuple{Matrix{Float64},Matrix{Float64}}}}(undef, length(todo))
    h = Matrix{Float64}(distances)
    Threads.@threads for i in eachindex(todo)
        k, ν = todo[i]
        factors[i] = _cell_factors(c, k, τ[ν], h, order)
    end
    for (i, (k, ν)) in enumerate(todo)
        cell[k, ν] = i
    end
    return LatentFactors(Int(order), τ, node, cell, factors)
end

# the regressions of label k at period index t on 0, …, order previous days, with the factors of their residuals
function _cell_factors(c::CovarianceFit, k, t, h, order)
    regs = ST._regressions(ST.lag_covariances(structure(c, k, t), h, order))
    return [(W, _lower_factor(Σ)) for (W, Σ) in regs]
end

# F with the cells that the labels z at the period indices t visit and F lacks (a given label path may go where the
# transitions never do), built for this path only: F itself is not changed
function _with_cells(F::LatentFactors, c::CovarianceFit, h, z, t)
    absent(n) = F.cell[z[n], F.node[t[n]]] == 0
    any(absent, eachindex(z)) || return F
    cell, factors = copy(F.cell), copy(F.factors)
    for n in eachindex(z)
        k, ν = z[n], F.node[t[n]]
        cell[k, ν] == 0 || continue
        push!(factors, _cell_factors(c, k, F.nodes[ν], h, F.order))
        cell[k, ν] = length(factors)
    end
    return LatentFactors(F.order, F.nodes, F.node, cell, factors)
end

# one day x = Σⱼ Wⱼ Z[:, n - j] + L ε over the m previous days
function _draw_day!(rng, x, W, L, Z, n, m, ε)
    Random.randn!(rng, ε)
    mul!(x, L, ε)
    d = length(x)
    for j in 1:m
        mul!(x, view(W, :, (j-1)*d+1:j*d), view(Z, :, n - j), 1.0, 1.0)
    end
    return x
end

"""
    simulate_latent!(rng, Z, F::LatentFactors, z, t) -> Z

Fill the latent field `Z` ((p·D)×N) of the labels `z` at the period indices `t`: the first `order` days from the
stationary law of the cell of the first day, then each day from its `order` previous days by the factors of its cell.
"""
function simulate_latent!(rng::AbstractRNG, Z::AbstractMatrix{Float64}, F::LatentFactors, z::AbstractVector{<:Integer},
        t::AbstractVector{<:Integer})
    N, M = size(Z, 2), F.order
    length(z) == length(t) == N || throw(DimensionMismatch("$(length(z)) labels and $(length(t)) period indices for $N days"))
    N == 0 && return Z
    cellof(n) = (c = F.cell[z[n], F.node[t[n]]];
        c == 0 ? throw(ArgumentError("label $(z[n]) at period index $(t[n]) has no factors: its cell is never visited " *
                                     "by the transitions")) : c)
    ε = Vector{Float64}(undef, size(Z, 1))
    start = F.factors[cellof(1)]
    for n in 1:min(M, N)
        W, L = start[n]
        _draw_day!(rng, view(Z, :, n), W, L, Z, n, n - 1, ε)
    end
    for n in M+1:N
        W, L = F.factors[cellof(n)][M+1]
        _draw_day!(rng, view(Z, :, n), W, L, Z, n, M, ε)
    end
    return Z
end

"""
    simulate_member!(rng, buf, g::FittedGenerator{<:MSTWeatherGen}, ctx)

Simulate one member: the labels (`given.regime`, or drawn from the transitions), the latent field by the vector
autoregression of the visited (label, node) cells, then the values of the variables through their margins.

`past` may be a date of the label path, from whose label the first label is drawn; the latent field starts from the
stationary law of the first cell.
"""
function SWGC.simulate_member!(rng, buf, g::_MSTFit, ctx)
    prm = SWGC.params(g)
    pst, gv = SWGC.past(ctx), SWGC.given(ctx)
    (pst === nothing || pst isa Dates.AbstractTime) || throw(ArgumentError(
        "past as data is not available in this version of MSTWeatherGen: the latent field starts from its stationary " *
        "law; pass past as a date (the day before the first simulated day), or simulate without past"))
    others = [k for k in keys(gv) if k !== :regime]
    isempty(others) || throw(ArgumentError(
        "conditioning MSTWeatherGen on $(join(others, ", ")) is not available in this version; `given` imposes the " *
        "label path only: given = (regime = z,)"))
    t = SWGC.period_indices(ctx)
    z = SWGC.nregimes(g) === nothing ? ones(Int, length(t)) : SWGC.regimes(buf)
    if haskey(gv, :regime)
        copyto!(z, gv.regime)
    else
        pst === nothing || _check_past_date(prm.regimes, Date(pst))
        Blocks.simulate_regimes!(SWGC.stream(ctx, "regimes"), z, prm.regimes, ctx)
    end
    F = _with_cells(prm.factors, prm.covariance, prm.distances, z, t)
    Z = Matrix{Float64}(undef, length(prm.margins) * size(prm.distances, 1), length(t))
    simulate_latent!(SWGC.stream(ctx, "field"), Z, F, z, t)
    from_latent!(map(v -> buf[v], Tuple(keys(prm.margins))), prm.margins, Z, z, t)
    return nothing
end

function _check_past_date(R, d::Date)
    (R.K == 1 || insorted(d, R.fulldates)) && return nothing
    throw(ArgumentError("past = $d is not a date of the label path ($(first(R.fulldates)) … $(last(R.fulldates))); " *
                        "pass a date of the path, or simulate without past"))
end

function Base.show(io::IO, ::MIME"text/plain", g::_MSTFit)
    invoke(show, Tuple{IO,MIME"text/plain",SWGC.FittedGenerator}, io, MIME"text/plain"(), g)
    F = SWGC.params(g).factors
    print(io, "\n  latent factors: ", length(F.factors), " (label, node) cells of order ", F.order, ", ",
        round(factor_bytes(F) / 2^20; digits = 2), " MiB")
end
