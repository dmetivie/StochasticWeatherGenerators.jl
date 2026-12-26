# The simulation: the label path, the latent field by a regime-switching vector autoregression of order M on the
# factors of the (label, node) cells, with the state of the last M days transported at each change of cell, then the
# margins.

"""
    LatentFactors

The factors of the vector autoregression of the latent field, per (label, node) cell that the labels can visit.

`node[t]` is the node of period index `t` and `nodes[ν]` the period index where the covariance of node `ν` is taken;
`cell[k, ν]` is the index in `factors` of the cell of label `k` and node `ν` (0 when it is never visited);
`factors[c][m + 1] = (W, L)` holds the regression `W` of a day on its `m` previous days (the most recent first) and a
factor `L` with `L Lᵀ` its residual covariance, for `m = 0, …, order`; and `maps[(a, b)]` is the
[`transport_map`](@ref) of the state of the last `order` days from the stationary law of cell `a` to that of cell `b`,
for each change of cell that a simulated path can make (an empty matrix when the two laws are equal). With
`switch = :carryover`, `maps` is empty and the state is kept at a change of cell.
"""
struct LatentFactors
    order::Int
    nodes::Vector{Int}
    node::Vector{Int}
    cell::Matrix{Int}
    factors::Vector{Vector{Tuple{Matrix{Float64},Matrix{Float64}}}}
    maps::Dict{Tuple{Int,Int},Matrix{Float64}}
    switch::Symbol
end
LatentFactors(order, nodes, node, cell, factors, maps) = LatentFactors(order, nodes, node, cell, factors, maps, :transport)

"""
    factor_bytes(F::LatentFactors) -> Int

Return the memory of the cached factors and maps, in bytes.
"""
factor_bytes(F::LatentFactors) = sum((sizeof(W) + sizeof(L) for f in F.factors for (W, L) in f); init = 0) +
                                 sum((sizeof(A) for A in values(F.maps)); init = 0)

# the nodes of a season: the levels of an indicator or constant season (the first period index of each), the common
# levels of a NamedTuple of them, else `n` evenly spaced period indices, each period index taking its nearest node on the
# cyclic calendar
function _nodes(season, n::Integer)
    lv = if season isa NamedTuple
        bs = map(season_basis, season)
        all(b -> _levels(b) !== nothing, bs) ? _pool_levels(bs) : nothing
    else
        _levels(season_basis(season))
    end
    if lv !== nothing
        lev, L = lv
        return Int[something(findfirst(==(l), lev), 0) for l in 1:L], lev
    end
    n = min(Int(n), _PERIOD)
    τ = [floor(Int, _PERIOD * (j - 0.5) / n) + 1 for j in 1:n]
    return τ, [argmin(j -> _cyclic_distance(t, τ[j]), 1:n) for t in 1:_PERIOD]
end

# the period indices of the day before and the day after a day of period index t: 29 February (60) is skipped by the
# years without it
_previous(t) = t == 1 ? (_PERIOD,) : t == 61 ? (60, 59) : (t - 1,)
_next(t) = t == _PERIOD ? (1,) : t == 59 ? (60, 61) : (t + 1,)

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
        for t in 1:_PERIOD, k in 1:K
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

# the floor of the eigenvalues of Γ_old in `transport_map`, relative to the largest one
const EIGEN_FLOOR = 1e-10

# Γ^{1/2} and Γ^{-1/2} of the symmetric positive semidefinite Γ, its eigenvalues floored at EIGEN_FLOOR times the largest
function _sqrt_pair(Γ::AbstractMatrix)
    E = eigen(Symmetric(Matrix{Float64}(Γ)))
    λ = max.(E.values, EIGEN_FLOOR * max(maximum(E.values), floatmin(Float64)))
    V = E.vectors
    return V * Diagonal(sqrt.(λ)) * V', V * Diagonal(1 ./ sqrt.(λ)) * V'
end

"""
    transport_map(Γold, Γnew) -> Matrix

Return the optimal transport map `A` from N(0, `Γold`) to N(0, `Γnew`): `A Γold A = Γnew`, with `A` symmetric
positive semidefinite.

`A = Γold^{-1/2} (Γold^{1/2} Γnew Γold^{1/2})^{1/2} Γold^{-1/2}`, the eigenvalues of `Γold` floored at `1e-10` times
the largest one, so that `A` maps the law with the floored `Γold` exactly.
"""
function transport_map(Γo::AbstractMatrix, Γn::AbstractMatrix)
    size(Γo) == size(Γn) && size(Γo, 1) == size(Γo, 2) ||
        throw(DimensionMismatch("the covariances are $(join(size(Γo), "×")) and $(join(size(Γn), "×"))"))
    return _transport(_sqrt_pair(Γo), Matrix{Float64}(Γn))
end

# the covariance of `order` consecutive days of a cell, the most recent first, from its lag covariances C(0), C(1), …
function _stacked_covariance(C::AbstractVector{<:AbstractMatrix}, order::Integer)
    d = size(C[1], 1)
    Γ = zeros(order * d, order * d)
    for i in 1:order, j in 1:order
        Γ[(i-1)*d+1:i*d, (j-1)*d+1:j*d] = C[abs(i - j)+1]
    end
    return (Γ + Γ') / 2
end

# the maps of the changes of cell `pairs`, from the stacked covariances `Γ` of the cells: empty for equal laws
function _maps(pairs, Γ)
    olds = unique(first.(pairs))
    roots = Dict(a => _sqrt_pair(Γ[a]) for a in olds)
    out = Vector{Matrix{Float64}}(undef, length(pairs))
    Threads.@threads for i in eachindex(pairs)
        a, b = pairs[i]
        out[i] = Γ[a] == Γ[b] ? zeros(0, 0) : _transport(roots[a], Γ[b])
    end
    return Dict(zip(pairs, out))
end

function _transport((R, Ri), Γn)
    E = eigen(Symmetric(R * Γn * R))
    A = Ri * (E.vectors * Diagonal(sqrt.(max.(E.values, 0.0))) * E.vectors') * Ri
    return (A + A') / 2
end

# the ordered pairs of distinct cells between which a path that follows the transitions moves the state of the last
# `order` days: the cells of two consecutive days, and the cell of the first day with the cell `order` days later (the
# first `order` days follow the law of the first cell)
function _reachable_pairs(R, reach::BitMatrix, cell::Matrix{Int}, node::Vector{Int}, order::Int)
    K = R.K
    pairs = Set{Tuple{Int,Int}}()
    for t in 1:_PERIOD, s in _previous(t), j in 1:K, k in 1:K
        (reach[j, s] && reach[k, t] && R.A[j, k, s] > 0) || continue
        a, b = cell[j, node[s]], cell[k, node[t]]
        a != b && a > 0 && b > 0 && push!(pairs, (a, b))
    end
    order >= 2 || return sort!(collect(pairs))
    for t1 in 1:_PERIOD, k1 in 1:K
        R.clim[k1, t1] > 0 || continue
        a = cell[k1, node[t1]]
        front = Set([(k1, t1)])
        for _ in 1:order
            front = Set((k, u) for (j, t) in front for u in _next(t) for k in 1:K if R.A[j, k, t] > 0)
        end
        for (k, u) in front
            b = cell[k, node[u]]
            a != b && a > 0 && b > 0 && push!(pairs, (a, b))
        end
    end
    return sort!(collect(pairs))
end

"""
    latent_factors(c::CovarianceFit, R::FittedRegimes, distances, order, nodes; switch = :transport) -> LatentFactors

Build the factors of the vector autoregression of order `order` of the latent field for each (label, node) cell that
the labels of `R` can visit, from the covariance `c` at the period index of the node, and the transport maps of the
changes of cell that they can make (none with `switch = :carryover`).

The lag-0 covariance gets `1e-8` on its diagonal, so that a covariance singular in floating point simulates
accurately.
"""
function latent_factors(c::CovarianceFit, R, distances::AbstractMatrix, order::Integer, nodes::Integer;
        switch::Symbol = :transport)
    _check_switch(switch)
    τ, node = _nodes(c.season, nodes)
    K, nn = _nlabels(c), length(τ)
    R.K == K || throw(DimensionMismatch("the regimes have $(R.K) labels and the covariance $K"))
    reach = visited_labels(R)
    cell = zeros(Int, K, nn)
    for t in 1:_PERIOD, k in 1:K
        reach[k, t] && (cell[k, node[t]] = 1)
    end
    todo = [(k, ν) for ν in 1:nn for k in 1:K if cell[k, ν] == 1]
    factors = Vector{Vector{Tuple{Matrix{Float64},Matrix{Float64}}}}(undef, length(todo))
    Γ = Vector{Matrix{Float64}}(undef, length(todo))
    h = Matrix{Float64}(distances)
    Threads.@threads for i in eachindex(todo)
        k, ν = todo[i]
        factors[i], Γ[i] = _cell_factors(c, k, τ[ν], h, order)
    end
    for (i, (k, ν)) in enumerate(todo)
        cell[k, ν] = i
    end
    maps = switch === :carryover ? Dict{Tuple{Int,Int},Matrix{Float64}}() :
           _maps(_reachable_pairs(R, reach, cell, node, Int(order)), Γ)
    return LatentFactors(Int(order), τ, node, cell, factors, maps, switch)
end

# the variance added to the diagonal of C(0) in the simulation, so that a covariance singular in floating point (a
# smooth Matérn on a dense grid, two sites at one place) gives accurate factors and maps
const NUGGET = 1e-8

# the lag covariances C(0), …, C(order) of label k at period index t, with NUGGET on the diagonal of C(0)
function _lag_covariances(c::CovarianceFit, k, t, h, order)
    C = ST.lag_covariances(structure(c, k, t), h, order)
    C[1] = C[1] + NUGGET * I
    return C
end

# the regressions of label k at period index t on 0, …, order previous days, with the factors of their residuals, and
# the covariance of `order` consecutive days
function _cell_factors(c::CovarianceFit, k, t, h, order)
    C = _lag_covariances(c, k, t, h, order)
    return [(W, _lower_factor(Σ)) for (W, Σ) in ST._regressions(C)], _stacked_covariance(C, order)
end

# the changes of cell of the labels z at the period indices t: the cell of the first day holds for the first `order`
# days, then each day whose cell differs from the current one
function _path_pairs(F::LatentFactors, z, t)
    pairs = Tuple{Int,Int}[]
    isempty(z) && return pairs
    cur = F.cell[z[1], F.node[t[1]]]
    for n in F.order+1:length(z)
        c = F.cell[z[n], F.node[t[n]]]
        c == cur && continue
        push!(pairs, (cur, c))
        cur = c
    end
    return pairs
end

# F with the cells and the maps of the changes of cell that the labels z at the period indices t need and F lacks (a
# given label path may go where the transitions never do), built for this path only: F itself is not changed
function _with_cells(F::LatentFactors, c::CovarianceFit, h, z, t)
    absent(n) = F.cell[z[n], F.node[t[n]]] == 0
    if any(absent, eachindex(z))
        cell, factors = copy(F.cell), copy(F.factors)
        for n in eachindex(z)
            k, ν = z[n], F.node[t[n]]
            cell[k, ν] == 0 || continue
            push!(factors, first(_cell_factors(c, k, F.nodes[ν], h, F.order)))
            cell[k, ν] = length(factors)
        end
        F = LatentFactors(F.order, F.nodes, F.node, cell, factors, F.maps, F.switch)
    end
    F.switch === :carryover && return F
    missing_pairs = unique!(filter(p -> !haskey(F.maps, p), _path_pairs(F, z, t)))
    isempty(missing_pairs) && return F
    cells = unique!(vcat(first.(missing_pairs), last.(missing_pairs)))
    Γ = Dict(map(cells) do i
        k, ν = Tuple(findfirst(==(i), F.cell))
        i => _stacked_covariance(_lag_covariances(c, k, F.nodes[ν], h, F.order), F.order)
    end)
    return LatentFactors(F.order, F.nodes, F.node, F.cell, F.factors, merge(F.maps, _maps(missing_pairs, Γ)), F.switch)
end

# one day x = Σⱼ Wⱼ S[:, j] + L ε over the m previous days, S[:, j] the state of the day j days back
function _draw_day!(rng, x, W, L, S, m, ε)
    Random.randn!(rng, ε)
    mul!(x, L, ε)
    d = length(x)
    for j in 1:m
        mul!(x, view(W, :, (j-1)*d+1:j*d), view(S, :, j), 1.0, 1.0)
    end
    return x
end

# the state S of the last days after the day x: each column moves one day back
function _push_day!(S, x)
    for j in size(S, 2):-1:2
        copyto!(view(S, :, j), view(S, :, j - 1))
    end
    size(S, 2) >= 1 && copyto!(view(S, :, 1), x)
    return S
end

"""
    simulate_latent!(rng, Z, F::LatentFactors, z, t) -> Z

Fill the latent field `Z` ((p·D)×N) of the labels `z` at the period indices `t`: the first `order` days from the
stationary law of the cell of the first day, then each day from its `order` previous days by the factors of its cell.

At each change of cell, the state of the last `order` days is first moved by the [`transport_map`](@ref) of the two
cells, so that it follows the stationary law of the new cell; `Z` keeps the days as drawn. With `F.switch =
:carryover`, the state is kept.
"""
function simulate_latent!(rng::AbstractRNG, Z::AbstractMatrix{Float64}, F::LatentFactors, z::AbstractVector{<:Integer},
        t::AbstractVector{<:Integer})
    N = size(Z, 2)
    length(z) == length(t) == N || throw(DimensionMismatch("$(length(z)) labels and $(length(t)) period indices for $N days"))
    return _latent_days!(rng, Z, F, z, t, _LatentState(size(Z, 1), F.order))
end

# the state of the autoregression between two calls of `_latent_days!`: the last `order` days, the current cell and the
# next day
mutable struct _LatentState
    S::Matrix{Float64}
    ε::Vector{Float64}
    s::Vector{Float64}
    cur::Int
    n::Int
end
_LatentState(d::Integer, M::Integer) =
    _LatentState(Matrix{Float64}(undef, d, M), Vector{Float64}(undef, d), Vector{Float64}(undef, d * M), 0, 1)

# the columns of Z: the days st.n, st.n + 1, … of the labels z at the period indices t, continuing from the state st
function _latent_days!(rng::AbstractRNG, Z::AbstractMatrix{Float64}, F::LatentFactors, z::AbstractVector{<:Integer},
        t::AbstractVector{<:Integer}, st::_LatentState)
    M, d = F.order, length(st.ε)
    size(Z, 1) == d || throw(DimensionMismatch("the latent field has $(size(Z, 1)) rows for a state of $d"))
    length(z) == length(t) || throw(DimensionMismatch("$(length(z)) labels and $(length(t)) period indices"))
    st.n + size(Z, 2) - 1 <= length(z) || throw(DimensionMismatch(
        "days $(st.n) to $(st.n + size(Z, 2) - 1) asked for $(length(z)) labels"))
    cellof(n) = (c = F.cell[z[n], F.node[t[n]]];
        c == 0 ? throw(ArgumentError("label $(z[n]) at period index $(t[n]) has no factors: its cell is never visited " *
                                     "by the transitions")) : c)
    S = st.S
    for j in axes(Z, 2)
        n, x = st.n, view(Z, :, j)
        if n <= M
            n == 1 && (st.cur = cellof(1))
            W, L = F.factors[st.cur][n]
            _draw_day!(rng, x, W, L, S, n - 1, st.ε)
        else
            c = cellof(n)
            if c != st.cur
                if F.switch === :transport
                    A = get(F.maps, (st.cur, c), nothing)
                    A === nothing && throw(ArgumentError("the change from cell $(st.cur) to cell $c on day $n has no " *
                                                         "transport map in these factors"))
                    if !isempty(A)
                        mul!(st.s, A, vec(S))
                        copyto!(S, st.s)
                    end
                end
                st.cur = c
            end
            W, L = F.factors[c][M+1]
            _draw_day!(rng, x, W, L, S, M, st.ε)
        end
        _push_day!(S, x)
        st.n = n + 1
    end
    return Z
end

# the number of days of the latent field held at once by `simulate_member!`
const SIM_BLOCK = 365

const _NO_PAST = "MSTWeatherGen does not use `past`: its first day is drawn from its law on day 1"

# Core's `simulate`, with `past` refused before Core reads it, whether data or a date
function SWGC.simulate(rng::AbstractRNG, g::_MSTFit, when; past = nothing, kw...)
    past === nothing || throw(ArgumentError(_NO_PAST))
    return @invoke SWGC.simulate(rng::AbstractRNG, g::SWGC.FittedGenerator, when::Any; kw...)
end

"""
    simulate_member!(rng, buf, g::FittedGenerator{<:MSTWeatherGen}, ctx)

Simulate one member: the labels (`given.regime`, or drawn from the transitions, the first one from the label
climatology of the first day), the latent field by the vector autoregression of the visited (label, node) cells, then
the values of the variables through their margins.
"""
function SWGC.simulate_member!(rng, buf, g::_MSTFit, ctx)
    prm = SWGC.params(g)
    gv = SWGC.given(ctx)
    SWGC.past(ctx) === nothing || throw(ArgumentError(_NO_PAST))
    others = [k for k in keys(gv) if k !== :regime]
    isempty(others) || throw(ArgumentError(
        "conditioning MSTWeatherGen on $(join(others, ", ")) is not available in this version; `given` imposes the " *
        "label path only: given = (regime = z,)"))
    t = SWGC.period_indices(ctx)
    z = SWGC.nregimes(g) === nothing ? ones(Int, length(t)) : SWGC.regimes(buf)
    if haskey(gv, :regime)
        copyto!(z, gv.regime)
    else
        Blocks.simulate_regimes!(SWGC.stream(ctx, "regimes"), z, prm.regimes, ctx)
    end
    F = _with_cells(prm.factors, prm.covariance, prm.distances, z, t)
    _field_values!(SWGC.stream(ctx, "field"), map(v -> buf[v], Tuple(keys(prm.margins))), prm.margins, F, z, t)
    return nothing
end

# the values Y of the variables: the latent field drawn and transformed `block` days at a time, the state of the
# autoregression carried from one block to the next
function _field_values!(rng, Y::Tuple, margins, F::LatentFactors, z, t; block::Integer = SIM_BLOCK)
    block >= 1 || throw(ArgumentError("block must be at least 1 day, got $block"))
    N = length(t)
    length(z) == N || throw(DimensionMismatch("$(length(z)) labels and $N period indices"))
    st = _LatentState(length(margins) * _nsites(margins), F.order)
    Z = Matrix{Float64}(undef, length(st.ε), min(N, block))
    for a in 1:block:N
        days = a:min(a + block - 1, N)
        Zb = view(Z, :, 1:length(days))
        _latent_days!(rng, Zb, F, z, t, st)
        from_latent!(map(y -> view(y, :, days), Y), margins, Zb, view(z, days), view(t, days))
    end
    return Y
end

function Base.show(io::IO, ::MIME"text/plain", g::_MSTFit)
    invoke(show, Tuple{IO,MIME"text/plain",SWGC.FittedGenerator}, io, MIME"text/plain"(), g)
    F = SWGC.params(g).factors
    print(io, "\n  latent factors: ", length(F.factors), " (label, node) cells of order ", F.order, " and ",
        F.switch === :carryover ? "the state carried over at the changes of cell" :
        string(length(F.maps), " maps of the changes of cell"), ", ", round(factor_bytes(F) / 2^20; digits = 2), " MiB")
end
