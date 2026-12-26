# The margins of the variables and the latent Gaussian field: forward from the data, inverse for simulation.

# ---------------------------------------------------------------- fitted margins

"""
    ParametricCurves

The fitted `Parametric` margin of a variable: `dists[k, t, s]` is the law of `y - shift` for label `k`, period index
`t` and site `s`, `models[s]` the seasonal distribution fitted at site `s`, and `npooled[l, k, s]` the number of sites
whose values the fit of label `k` at site `s` holds in the level `l = level[t]` of the margin's season (one level
unless that season is an indicator).
"""
struct ParametricCurves{D,M}
    dists::Array{D,3}
    shift::Float64
    models::Vector{M}
    level::Vector{Int}
    npooled::Array{Int,3}
end

"""
    FittedMargin

The fitted margin of one variable at D sites, for label `k`, period index `t` and site `s`: the probability
`p0[k, t, s]` of the atom at `lower` and its latent threshold `threshold[k, t, s]` = Φ⁻¹(p₀) (0 and -Inf, with
`lower = -Inf`, for a variable that is not [`ZeroInflated`](@ref)), the `body` above it (an [`EmpiricalTables`](@ref) or a
[`ParametricCurves`](@ref)), the `scale` of a standardized variable or `nothing`, and the `spec`.
"""
struct FittedMargin{S<:AbstractMargin,B,Z}
    spec::S
    lower::Float64
    p0::Array{Float64,3}
    threshold::Array{Float64,3}
    body::B
    scale::Z
end

@inline _cdf(T::EmpiricalTables, y, k, t, s) = _cell_cdf(T, _cell(T, T.level[t], k, s), y)
@inline _quantile(T::EmpiricalTables, u, k, t, s) = _cell_quantile(T, _cell(T, T.level[t], k, s), u)
@inline _cdf(P::ParametricCurves, y, k, t, s) = cdf(P.dists[k, t, s], y - P.shift)
@inline _quantile(P::ParametricCurves, u, k, t, s) = P.shift + quantile(P.dists[k, t, s], u)

@inline _censored(m::FittedMargin) = m.lower > -Inf

# the latent value of y: NaN at or below `lower` for a censored variable
@inline function _latent(m::FittedMargin, y::Float64, k, t, s)
    _censored(m) && y <= m.lower && return NaN
    return censored_latent(_cdf(m.body, _scaled(m.scale, y, t, s), k, t, s), m.p0[k, t, s])
end

# the value of the latent value z: `lower` at or below the threshold (or NaN) for a censored variable
@inline function _value(m::FittedMargin, z::Float64, k, t, s)
    _censored(m) && (isnan(z) || z <= m.threshold[k, t, s]) && return m.lower
    u = clamp(censored_level(z, m.p0[k, t, s]), floatmin(Float64), prevfloat(1.0))
    return _unscaled(m.scale, _quantile(m.body, u, k, t, s), t, s)
end

# ---------------------------------------------------------------- fit

"""
    fit_margins(model::MSTWeatherGen, data::WeatherData, lab::Labels; solver = nothing, shrinkage = (;)) -> NamedTuple
    fit_margins(model::MSTWeatherGen, Y::NamedTuple, lab::Labels; distances = nothing, solver = nothing, shrinkage = (;))

Return the [`FittedMargin`](@ref) of each variable of `model`, fitted to its D×N values given the labels `lab`.

`distances` (D×D, in km; from the coordinates of `data`) orders the sites that a censored cell with few values pools,
and `solver` fits the seasonal curves (`nothing` is `default_solver()`); `shrinkage` is that of [`MSTFit`](@ref).
"""
function fit_margins(model::MSTWeatherGen, data::SWGC.WeatherData, lab::Labels; solver = nothing, shrinkage = (;))
    distances = SWGC.coords(data) === nothing ? nothing : SWGC.distances(data)
    return fit_margins(model, _value_matrices(data, keys(model.variables)), lab; distances, solver, shrinkage)
end

function fit_margins(model::MSTWeatherGen, Y::NamedTuple, lab::Labels; distances = nothing, solver = nothing,
        shrinkage = (;))
    names = keys(model.variables)
    _ordered(Y, model.variables)
    return NamedTuple{names}(map(v -> fit_margin(model.variables[v], Y[v], lab; season = model.season, distances,
        solver, shrinkage = Blocks._λ(get(shrinkage, v, nothing))), names))
end

"""
    fit_margin(spec::AbstractMargin, Y, lab::Labels; season, distances = nothing, solver = nothing, shrinkage = 0.0)
        -> FittedMargin

Fit the margin `spec` to the D×N values `Y` of one variable given the labels `lab`; `season` is the model's season,
which the parts of `spec` without their own take, and `shrinkage` the λ of a `Parametric` margin.
"""
function fit_margin(e::Empirical, Y::AbstractMatrix, lab::Labels; season, distances = nothing, solver = nothing,
        shrinkage = 0.0)
    _check_size(Y, lab)
    scale = e.standardize === nothing ? nothing : fit_standardization(Y, lab.n2t, e.standardize; solver)
    X = scale === nothing ? Matrix{Float64}(Y) : _standardized(scale, Y, lab.n2t)
    D = size(Y, 1)
    return FittedMargin(e, -Inf, zeros(lab.K, _PERIOD, D), fill(-Inf, lab.K, _PERIOD, D),
        empirical_tables(X, lab, _table_levels(season)...), scale)
end

function fit_margin(p::Parametric, Y::AbstractMatrix, lab::Labels; season, distances = nothing, solver = nothing,
        shrinkage = 0.0)
    _check_size(Y, lab)
    D = size(Y, 1)
    body = _parametric_curves(p.family, Matrix{Float64}(Y), lab, something(p.season, season), -Inf, 0.0; solver,
        shrinkage = Float64(shrinkage))
    return FittedMargin(p, -Inf, zeros(lab.K, _PERIOD, D), fill(-Inf, lab.K, _PERIOD, D), body, nothing)
end

function fit_margin(c::ZeroInflated, Y::AbstractMatrix, lab::Labels; season, distances = nothing, solver = nothing,
        shrinkage = 0.0)
    _check_size(Y, lab)
    X = Matrix{Float64}(Y)
    p0 = _atom(X, lab, c.lower, something(c.season, season); solver)
    body = if c.margin isa Empirical
        empirical_tables(X, lab, _table_levels(season)...; lower = c.lower, distances, pool = c.pool)
    else
        _parametric_curves(c.margin.family, X, lab, something(c.margin.season, season), c.lower, c.lower; solver,
            distances, pool = c.pool, shrinkage = Float64(shrinkage))
    end
    return FittedMargin(c, c.lower, p0, quantile.(Normal(), p0), body, nothing)
end

function _check_size(Y::AbstractMatrix, lab::Labels)
    size(Y, 2) == length(lab.z) || throw(DimensionMismatch(
        "the values cover $(size(Y, 2)) days and the labels $(length(lab.z))"))
    all(isfinite, Y) || throw(ArgumentError("the values must be finite; MSTWeatherGen needs complete data"))
    return nothing
end

# the levels of an indicator or constant season, for the tables of an Empirical margin
function _table_levels(season)
    lv = season isa NamedTuple ? nothing : _levels(season_basis(season))
    lv === nothing && throw(ArgumentError(
        "an Empirical margin has one table per season level, so it needs an indicator or constant season " *
        "(Seasons(…), Monthly() or 0), got $(repr(season)); use Empirical(standardize = d) with season = 0"))
    return lv
end

# p₀[k, t, s], the probability of a value at or below `lower`: closed-form frequencies per (label, level) for an
# indicator or constant season (the label's frequency over the year for a level without its days), a seasonal
# Bernoulli per site given the labels otherwise
function _atom(X::Matrix{Float64}, lab::Labels, lower::Float64, season; solver)
    D, N = size(X)
    K = lab.K
    p0 = zeros(K, _PERIOD, D)
    b = season_basis(season)
    lv = _levels(b)
    if lv !== nothing
        lev, L = lv
        for s in 1:D
            n, n0 = zeros(Int, K, L), zeros(Int, K, L)
            for j in 1:N
                k, l = lab.z[j], lev[lab.n2t[j]]
                n[k, l] += 1
                n0[k, l] += X[s, j] <= lower
            end
            for k in 1:K, t in 1:_PERIOD
                l = lev[t]
                p0[k, t, s] = n[k, l] > 0 ? n0[k, l] / n[k, l] : sum(view(n0, k, :)) / sum(view(n, k, :))
            end
        end
        return p0
    end
    solver = _solver(solver)
    for s in 1:D
        y = Bool[X[s, j] <= lower for j in 1:N]
        m0 = _with_starts(SPSM.SmoothDistribution(Bernoulli, _PERIOD; K, season = b), Bernoulli, y, lab.z, K)
        m = _model(SPSM.fit_mle(m0, y, SPSM.OneHot(lab.z, K); n2t = lab.n2t, solver))
        for k in 1:K
            p0[k, :, s] = _curve(m, :p, k)
        end
    end
    return p0
end

# the seasonal law of family F of `y - shift` per site, given the labels, on the values above `lower`; with `lower`
# finite, a dry (level, label) cell adds the values of the nearest sites by the rule of `pool`, each at the period index
# of its day; `shrinkage` pulls each label toward the fit of the site's own values over all labels
function _parametric_curves(F, X::Matrix{Float64}, lab::Labels, season, lower::Float64, shift::Float64; solver,
        distances = nothing, pool = nothing, shrinkage::Float64 = 0.0)
    solver = _solver(solver)
    b = season_basis(season)
    D, N = size(X)
    K = lab.K
    lev, L = _pool_levels(b)
    days = [Int[] for _ in 1:L, _ in 1:K]
    for n in 1:N
        push!(days[lev[lab.n2t[n]], lab.z[n]], n)
    end
    npooled = ones(Int, L, K, D)
    models = map(1:D) do s
        keep = [j for j in 1:N if X[s, j] > lower]
        y = Float64[X[s, j] - shift for j in keep]
        z = lab.z[keep]
        n2t = lab.n2t[keep]
        own = length(y)
        # the values of the other sites come after the site's own, so that the cells that do not pool see the same data
        for k in 1:K, l in 1:L
            (lower > -Inf && pool !== nothing) || break
            vals, from, nown, npooled[l, k, s] = Blocks.pooled_values(pool, X, s, days[l, k], >(lower), distances)
            for i in nown+1:length(vals)
                push!(y, vals[i] - shift)
                push!(z, k)
                push!(n2t, lab.n2t[from[i]])
            end
        end
        m0 = _with_starts(SPSM.SmoothDistribution(F, _PERIOD; K, season = b), F, y, z, K; all = y[1:own])
        isempty(y) && return m0
        loss = nothing
        if shrinkage > 0 && length(y) >= 2
            # the target is the site's fit on its own values, or on the values it pools when it has fewer than two
            own >= 2 || @warn "MSTWeatherGen: site $s has $own value$(own == 1 ? "" : "s") above $lower; the target of " *
                              "its shrinkage is fitted on the $(length(y)) values it pools"
            n = own >= 2 ? own : length(y)
            θ0 = _site_coefficients(F, b, y[1:n], n2t[1:n], s, solver)
            m0 = SPSM.SmoothDistribution(m0.family, m0.nT; K, init = [copy(θ0) for _ in 1:K])
            loss = Blocks._Shrinkage(fill(shrinkage, length(θ0)), θ0)
        end
        _fit_site(m0, F, b, y, z, n2t, K, s, solver; all = y[1:own], loss)
    end
    first_law = models[1](1; state = 1)
    dists = Array{typeof(first_law),3}(undef, K, _PERIOD, D)
    for s in 1:D
        _site_laws!(dists, models[s], F, s, K)
    end
    return ParametricCurves(dists, shift, models, lev, npooled)
end

# the levels of the pooling cells of a margin's season: those of an indicator or constant basis, the common refinement
# of a NamedTuple of them, and one level when a basis is smooth
function _pool_levels(b)
    b isa NamedTuple || return something(_levels(b), (ones(Int, _PERIOD), 1))
    lvs = map(_levels, values(b))
    any(isnothing, lvs) && return ones(Int, _PERIOD), 1
    key = [map(lv -> lv[1][t], lvs) for t in 1:_PERIOD]
    groups = unique(key)
    return [findfirst(==(g), groups) for g in key], length(groups)
end

# the coefficients of the fit of site s over all its labels, on its values `y` at the period indices `n2t`
function _site_coefficients(F, b, y, n2t, s, solver)
    m1 = _with_starts(SPSM.SmoothDistribution(F, _PERIOD; K = 1, season = b), F, y, ones(Int, length(y)), 1)
    m = try
        _model(SPSM.fit_mle(m1, y; n2t, solver))
    catch e
        e isa DomainError || rethrow()
        throw(_fit_error(F, nothing, s, e))
    end
    return SPSM.column(m.family.spec, m.ps, 1)
end

# the fit of the seasonal law of one site, with the additional `loss` of each label, or the error that names the label
# whose fit fails: each label alone, from its start in the fit of the site (that of the values `all` for a label with
# fewer than two values, the reference of the shrinkage `loss` when there is one)
function _fit_site(m0, F, b, y, z, n2t, K, s, solver; all = y, loss = nothing)
    try
        return _model(SPSM.fit_mle(m0, y, SPSM.OneHot(z, K); n2t, solver, additional_loss = loss))
    catch e
        e isa DomainError || rethrow()
        k = findfirst(1:K) do k
            sel = z .== k
            any(sel) || return false
            m1 = SPSM.SmoothDistribution(F, _PERIOD; K = 1, season = b)
            m1 = loss === nothing ? _with_starts(m1, F, y[sel], ones(Int, count(sel)), 1; all) :
                 SPSM.SmoothDistribution(m1.family, m1.nT; K = 1, init = [copy(loss.ref)])
            try
                _model(SPSM.fit_mle(m1, y[sel]; n2t = n2t[sel], solver, additional_loss = loss))
                return false
            catch e1
                e1 isa DomainError || rethrow()
                return true
            end
        end
        throw(_fit_error(F, k === nothing ? nothing : (k, count(==(k), z)), s, e))
    end
end

# the laws of site s at each label and period index, or the error of a fit whose parameters leave the family's domain
function _site_laws!(dists, m, F, s, K)
    for t in 1:_PERIOD, k in 1:K
        dists[k, t, s] = try
            m(t; state = k)
        catch e
            e isa DomainError || rethrow()
            throw(_fit_error(F, (k, nothing), s, e))
        end
    end
    return dists
end

function _fit_error(F, cell, s, e)
    what = cell === nothing ? "of site $s fails" :
           "of label $(cell[1]) at site $s fails" *
           (cell[2] === nothing ? "" : ", on its $(cell[2]) value" * (cell[2] == 1 ? "" : "s"))
    return ArgumentError("the Parametric($(nameof(F))) fit $what, pooled sites included ($(e.msg)); " *
                         "give the margin a smaller season, such as Seasons(…) or a lower degree, or another family, " *
                         "such as LogNormal")
end

# ---------------------------------------------------------------- latent field and its inverse

"""
    latent_field(margins::NamedTuple, Y, lab::Labels) -> (Z, T)
    latent_field(margins::NamedTuple, Y, z, n2t) -> (Z, T)

Return the latent Gaussian values `Z` of the values `Y` (a NamedTuple of D×N matrices, or a `WeatherData`) under the
fitted `margins`, with labels `z` and period indices `n2t`, and the latent thresholds `T`.

`Z` is a (p·D)×N matrix whose row `(v - 1)D + s` is variable `v` at site `s`, NaN where a censored variable is at or
below its `lower`; `T` has the same shape, -Inf for a variable that is not censored.
"""
function latent_field(margins::NamedTuple, Y::NamedTuple, z::AbstractVector{<:Integer}, n2t::AbstractVector{<:Integer})
    ys = _ordered(Y, margins)
    D, N = _nsites(margins), length(z)
    _check_days(ys, D, N, n2t)
    Z = Matrix{Float64}(undef, length(margins) * D, N)
    T = similar(Z)
    _latent_vars!(Z, T, values(margins), ys, z, n2t, 0)
    return Z, T
end
latent_field(margins::NamedTuple, Y::NamedTuple, lab::Labels) = latent_field(margins, Y, lab.z, lab.n2t)
latent_field(margins::NamedTuple, data::SWGC.WeatherData, lab::Labels) =
    latent_field(margins, _value_matrices(data, keys(margins)), lab.z, lab.n2t)

_latent_vars!(Z, T, ::Tuple{}, ::Tuple{}, z, n2t, off) = nothing
function _latent_vars!(Z, T, ms::Tuple, ys::Tuple, z, n2t, off)
    _latent_var!(Z, T, first(ms), first(ys), z, n2t, off)
    return _latent_vars!(Z, T, Base.tail(ms), Base.tail(ys), z, n2t, off + size(first(ys), 1))
end
function _latent_var!(Z, T, m::FittedMargin, Y, z, n2t, off)
    for n in axes(Y, 2)
        k, t = z[n], n2t[n]
        for s in axes(Y, 1)
            Z[off+s, n] = _latent(m, Float64(Y[s, n]), k, t, s)
            T[off+s, n] = m.threshold[k, t, s]
        end
    end
    return nothing
end

"""
    from_latent!(Y, margins::NamedTuple, Z, z, n2t, days = axes(Z, 2)) -> Y

Write into the D×N matrices `Y` (a NamedTuple, or a tuple in the order of `margins`) the values of the latent field
`Z` (rows as in [`latent_field`](@ref)) on the columns `days`, with labels `z` and period indices `n2t`: `lower` where
a censored variable is at or below its threshold (or NaN), and the standardization undone.
"""
function from_latent!(Y, margins::NamedTuple, Z::AbstractMatrix, z::AbstractVector{<:Integer},
        n2t::AbstractVector{<:Integer}, days::AbstractUnitRange = axes(Z, 2))
    ys = Y isa NamedTuple ? _ordered(Y, margins) : Tuple(Y)
    D, N = _nsites(margins), size(Z, 2)
    size(Z, 1) == length(margins) * D || throw(DimensionMismatch(
        "the latent field has $(size(Z, 1)) rows for $(length(margins)) variables at $D sites"))
    _check_days(ys, D, N, n2t)
    length(z) == N || throw(DimensionMismatch("$(length(z)) labels for $N days"))
    issubset(days, 1:N) || throw(BoundsError(Z, (:, days)))
    _from_vars!(ys, values(margins), Z, z, n2t, days, 0)
    return Y
end

"""
    from_latent(margins::NamedTuple, Z, z, n2t) -> NamedTuple

Return the values of the latent field `Z`, one D×N matrix per variable; see [`from_latent!`](@ref).
"""
function from_latent(margins::NamedTuple, Z::AbstractMatrix, z, n2t)
    Y = map(m -> Matrix{Float64}(undef, size(m.p0, 3), size(Z, 2)), margins)
    return from_latent!(Y, margins, Z, z, n2t)
end

_from_vars!(::Tuple{}, ::Tuple{}, Z, z, n2t, days, off) = nothing
function _from_vars!(ys::Tuple, ms::Tuple, Z, z, n2t, days, off)
    _from_var!(first(ys), first(ms), Z, z, n2t, days, off)
    return _from_vars!(Base.tail(ys), Base.tail(ms), Z, z, n2t, days, off + size(first(ys), 1))
end
function _from_var!(Y, m::FittedMargin, Z, z, n2t, days, off)
    @inbounds for n in days
        k, t = z[n], n2t[n]
        for s in axes(Y, 1)
            Y[s, n] = _value(m, Float64(Z[off+s, n]), k, t, s)
        end
    end
    return nothing
end

# the number of sites of the margins, the same for all (recursions over the tuple, which allocate nothing)
function _nsites(margins::NamedTuple)
    ms = values(margins)
    D = size(first(ms).p0, 3)
    _same_sites(D, Base.tail(ms)) || throw(DimensionMismatch("the margins are fitted on different numbers of sites"))
    return D
end
_same_sites(D, ::Tuple{}) = true
_same_sites(D, ms::Tuple) = size(first(ms).p0, 3) == D && _same_sites(D, Base.tail(ms))

# the matrices of Y in the order of the margins (selected at compile time, so that nothing allocates)
_ordered(Y::NamedTuple, margins::NamedTuple) = _select(Y, Val(keys(margins)))
_ordered(Y::NamedTuple{names}, ::NamedTuple{names}) where {names} = values(Y)

@generated function _select(Y::NamedTuple{have}, ::Val{names}) where {have,names}
    absent = [v for v in names if !(v in have)]
    isempty(absent) || return :(throw(ArgumentError($("no values for the variables $(join(absent, ", ")); the " *
                                                      "values are $(join(have, ", "))"))))
    return Expr(:tuple, (:(getfield(Y, $(QuoteNode(v)))) for v in names)...)
end

function _check_days(ys::Tuple, D, N, n2t)
    for y in ys
        size(y) == (D, N) || throw(DimensionMismatch("a variable is $(join(size(y), "×")), expected $D×$N (sites × days)"))
    end
    length(n2t) == N || throw(DimensionMismatch("$(length(n2t)) period indices for $N days"))
    return nothing
end

# the D×N Float64 matrices of the variables `names` of complete data
function _value_matrices(data::SWGC.WeatherData, names)
    vars = SWGC.variables(data)
    return NamedTuple{Tuple(names)}(map(Tuple(names)) do v
        v in vars || throw(ArgumentError("the data have no variable $v; they have $(join(vars, ", "))"))
        M = data[v]
        any(ismissing, M) && throw(ArgumentError("$v has missing values; MSTWeatherGen needs complete data"))
        Matrix{Float64}(M)
    end)
end
