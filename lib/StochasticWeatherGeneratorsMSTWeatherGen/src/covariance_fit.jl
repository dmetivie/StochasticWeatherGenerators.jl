# The covariance of the latent field per label: θ_k(t) = link⁻¹(B(t) β_k) through a TimeVaryingParameters `ParamSpec`,
# fitted by the censored pairwise likelihood (SpaceTime, `given = :none`) in link space, by R's stepwise schedule or by
# one joint step.

# ---------------------------------------------------------------- links and the spec

# the link of a parameter bounded below by `a > 0` only
struct _Above{T<:Real}
    a::T
end
(l::_Above)(η) = l.a + exp(η)

# the link of a parameter fixed at `a` (lower = upper)
struct _Fixed{T<:Real}
    a::T
end
(l::_Fixed)(η) = l.a + zero(η)

# the link onto the open interval (lo, hi), or the fixed value lo = hi
_link(lo, hi) = lo == hi ? _Fixed(lo) : isinf(hi) ? (lo == 0 ? SPSM.LogLink() : _Above(lo)) : SPSM.IntervalLink(lo, hi)

# the linear predictor η of a value θ
_unlink(::SPSM.LogLink, θ) = log(θ)
_unlink(l::_Above, θ) = log(θ - l.a)
_unlink(::_Fixed, θ) = 0.0
_unlink(l::SPSM.IntervalLink, θ) = SPSM.TimeVaryingParameters.invert_link(l, θ)

_fixed(l) = l isa _Fixed

# the basis of each covariance parameter of `p` variables: a NamedTuple season names some, the others are constant
function _covariance_bases(season, p::Integer)
    names = _parameter_names(p)
    if season isa NamedTuple
        given = _expand_names(season, p, "the model season")
        return NamedTuple{names}(Tuple(season_basis(get(given, n, 0)) for n in names))
    end
    b = season_basis(season)
    return NamedTuple{names}(ntuple(_ -> b, length(names)))
end

"""
    covariance_spec(season, lower, upper) -> ParamSpec

Return the TimeVaryingParameters spec of the covariance parameters with the bounds `lower` and `upper`: the basis of
`season` and the link onto the bounds of each parameter.
"""
function covariance_spec(season, lower::NamedTuple, upper::NamedTuple)
    names = keys(lower)
    bases = _covariance_bases(season, count(n -> _group(n) === :c, names))
    return SPSM.ParamSpec(; (n => (bases[n] => _link(lower[n], upper[n])) for n in names)...)
end

# the coefficients of a basis that make its expansion the constant η
function _constant_coefficients(b, η::Real)
    β = zeros(SPSM.nbasis(b))
    SPSM.TimeVaryingParameters.set_constant!(β, b, η) && return β
    return SPSM.design_matrix(b, 1:_PERIOD) \ fill(Float64(η), _PERIOD)
end

# ---------------------------------------------------------------- the fitted covariance

"""
    CovarianceFit

The fitted covariance of the latent field: `β[:, k]` are the coefficients of label `k` on the TimeVaryingParameters
`spec` built from `season` and the bounds `lower`, `upper`; `loglik[k]` is the composite loglikelihood of label `k`,
`npairs` the numbers of item pairs at lag 0 and at the other lags, and `history[k]` records the steps of its fits.
"""
struct CovarianceFit{S,P}
    season::S
    lower::NamedTuple
    upper::NamedTuple
    spec::P
    β::Matrix{Float64}
    loglik::Vector{Float64}
    npairs::NTuple{2,Int}
    history::Vector{Any}
end

function CovarianceFit(season, lower::NamedTuple, upper::NamedTuple, β::AbstractMatrix, loglik, npairs, history)
    spec = covariance_spec(season, lower, upper)
    size(β, 1) == SPSM.ncoef(spec) || throw(DimensionMismatch(
        "the covariance has $(SPSM.ncoef(spec)) coefficients per label, got $(size(β, 1))"))
    return CovarianceFit(season, lower, upper, spec, Matrix{Float64}(β), Vector{Float64}(loglik),
        (Int(npairs[1]), Int(npairs[2])), Vector{Any}(history))
end

_nlabels(c::CovarianceFit) = size(c.β, 2)
_nvariables(c::CovarianceFit) = count(n -> _group(n) === :c, keys(c.lower))

"""
    parameters_at(c::CovarianceFit, k, t) -> NamedTuple

Return the covariance parameters θ_k(t) of label `k` at period index `t`.
"""
function parameters_at(c::CovarianceFit, k::Integer, t::Integer)
    1 <= k <= _nlabels(c) || throw(ArgumentError("the label must be in 1:$(_nlabels(c)), got $k"))
    1 <= t <= _PERIOD || throw(ArgumentError("the period index must be in 1:366, got $t"))
    return NamedTuple{SPSM.paramnames(c.spec)}(SPSM.parameters_at(c.spec, view(c.β, :, k), t))
end

"""
    structure(c::CovarianceFit, k, t) -> MultivariateGneitingMatern

Return the covariance of the latent field of label `k` at period index `t`.
"""
structure(c::CovarianceFit, k::Integer, t::Integer) = MultivariateGneitingMatern(parameters_at(c, k, t))

# ---------------------------------------------------------------- the likelihood of one fit

# the pairs of days scored: day n₁ ≤ n₂ with `first[n₁]` and `later[n₂]` (lag 0: `later[n]`)
struct _Keep
    first::BitVector
    later::BitVector
end
(k::_Keep)(n₁, n₂) = (@inbounds k.first[n₁] & k.later[n₂])::Bool

# the field of a fit: the latent values, the clamped thresholds with their Φ and erf(·/√2), and the item pairs
struct _Field{M<:AbstractMatrix{Float64}}
    Z::M
    c::M
    Φc::M
    erf_c::M
    items_u0::Vector{Tuple{Int,Int,Float64,Int,Int}}
    items_u::Vector{Tuple{Int,Int,Float64,Int,Int}}
end

function _Field(Z::AbstractMatrix, T::AbstractMatrix, items_u0, items_u, threshold_clamp)
    c = clamp.(Float64.(T), -threshold_clamp, threshold_clamp)
    return _Field(Matrix{Float64}(Z), c, cdf.(Normal(), c), erf.(c ./ sqrt(2)), items_u0, items_u)
end

# what one fit sees: the spec, the days kept, the period indices `ts` of the later days with distinct design rows, their
# design matrices and the index `group[n]` in `ts` of the structure of day n (one structure when `ts` has one entry)
struct _Problem{P,K,F}
    spec::P
    field::F
    keep::K
    ts::Vector{Int}
    design::Vector{Matrix{Float64}}
    group::Vector{Int}
    p::Int
end

function _Problem(spec, field, keep::_Keep, n2t::AbstractVector{<:Integer})
    p = count(n -> _group(n) === :c, SPSM.paramnames(spec))
    SPSM.paramnames(spec) == _parameter_names(p) || throw(ArgumentError(
        "the covariance spec must have the parameters $(_parameter_names(p)) in this order"))
    ts = sort!(unique(n2t[keep.later]))
    isempty(ts) && (ts = [1])
    full = [Matrix{Float64}(SPSM.design_matrix(b, ts)) for b in spec.bases]
    # the period indices with the same design rows (a constant or indicator spec) share the structure of the first
    index = Dict{Vector{Float64},Int}()
    first = Int[]
    at = map(eachindex(ts)) do i
        get!(index, reduce(vcat, (d[i, :] for d in full))) do
            push!(first, i)
            length(first)
        end
    end
    pos = zeros(Int, _PERIOD)
    pos[ts] .= at
    group = [keep.later[n] ? pos[n2t[n]] : 1 for n in eachindex(n2t)]
    return _Problem(spec, field, keep, ts[first], [d[first, :] for d in full], group, p)
end

# the structures of the coefficients β, one per period index of the problem
function _structures(P::_Problem, β::AbstractVector)
    spec = P.spec
    η = map(j -> P.design[j] * view(β, SPSM.blockrange(spec, j)), Tuple(eachindex(spec.links)))
    return [_structure(map((l, e) -> SPSM.apply_link(l, e[i]), spec.links, η), P.p) for i in eachindex(P.ts)]
end

# the structure of the values `v` of the parameters of `p` variables in the order of `default_start`: the arithmetic of
# SpaceTime's constructor from a NamedTuple, without its lookups by name
function _structure(v::Tuple, p::Int)
    T = float(promote_type(map(typeof, v)...))
    q = p * (p - 1) ÷ 2
    variable(g) = T[v[15+(g-1)*p+i] for i in 1:p]
    π¹ = T[v[15+6p+i] for i in 1:q]
    π² = T[v[15+6p+q+i] for i in 1:q]
    return MultivariateGneitingMatern{T}(ntuple(i -> T(v[i]), 15)..., ntuple(variable, 6)...,
        ST._cvine_correlation(π¹, p), ST._cvine_correlation(π², p))
end

# the largest Matérn smoothness ν that is scored: BesselK takes ⌊ν⌋ recurrence steps, so that a far solver step in link
# space would run for ever
const _MAXNU = 50.0

# the censored pairwise loglikelihood of the structure(s) `model` on the item pairs of the field F, up to `maxlag` days
# apart, with the bivariate normal cdf of `opts`; -Inf beyond `_MAXNU`
function _items_loglikelihood(model, F::_Field, opts; maxlag, keep, group = nothing)
    ms = model isa AbstractVector ? model : (model,)
    any(m -> any(>(_MAXNU), m.ν), ms) && return zero(first(ms).ν[1]) - Inf
    return ST._pairwise_loglikelihood_items(model, F.Z, F.c, F.Φc, F.erf_c, F.items_u0, F.items_u; maxlag, keep, group,
        kernel = ST.pair_loglikelihood_censored, bivariate_cdf = opts.bivariate_cdf, nchunks = opts.nchunks)
end

# the pair constants of at most this many (structure, item pair, lag) are alive at once: the structures of a smooth
# season are scored in batches of consecutive period indices
const _BATCH_ITEMS = 2^15

# the pairs of days of `keep` whose later day has a structure in lo:hi
struct _InBatch
    keep::_Keep
    group::Vector{Int}
    lo::Int
    hi::Int
end
(k::_InBatch)(n₁, n₂) = (k.keep(n₁, n₂) && @inbounds(k.lo <= k.group[n₂] <= k.hi))::Bool

# the index of the structure of day n in its batch, which starts after `offset`
struct _Shifted
    group::Vector{Int}
    offset::Int
end
Base.getindex(g::_Shifted, n::Integer) = @inbounds g.group[n] - g.offset

# the composite loglikelihood of the coefficients β on the pairs up to `maxlag` days apart, in batches of at most
# `batch` (structure, item pair, lag)
function _loglikelihood(P::_Problem, β::AbstractVector, maxlag::Integer, opts; batch::Integer = _BATCH_ITEMS)
    models = _structures(P, β)
    F = P.field
    length(models) == 1 && return _items_loglikelihood(only(models), F, opts; maxlag, keep = P.keep)
    S = length(models)
    B = max(1, batch ÷ max(1, length(F.items_u0) + maxlag * length(F.items_u)))
    return sum(1:B:S) do lo
        hi = min(lo + B - 1, S)
        _items_loglikelihood(view(models, lo:hi), F, opts; maxlag, keep = _InBatch(P.keep, P.group, lo, hi),
            group = _Shifted(P.group, lo - 1))
    end
end

# β with the entries `idx` replaced by x, in the element type of x
function _with(β::Vector{Float64}, idx::Vector{Int}, x::AbstractVector)
    b = similar(x, length(β))
    b .= β
    b[idx] .= x
    return b
end

# the solver settings of an estimator, or the error of a solver that was not saved
function _solver_settings(e::PairwiseCensored)
    solver = e.solver === nothing ? ST.default_covariance_solver() : e.solver
    adtype = e.adtype === nothing ? ADTypes.AutoForwardDiff() : e.adtype
    for (x, what) in ((solver, "solver"), (adtype, "adtype"))
        x isa Blocks.Unsaved && throw(ArgumentError(
            "the $what of the PairwiseCensored estimator was not saved with the generator ($(x.code)); " *
            "pass it again, e.g. `PairwiseCensored(; $what = $(x.code))`"))
    end
    # the exact Φ₂ (Genz) unless the estimator names one
    bivariate_cdf = something(e.bivariate_cdf, :genz)
    schedule = something(e.schedule, DEFAULT_SCHEDULE)
    return (; solver, adtype, maxiters = e.maxiters, reltol = e.reltol, nchunks = e.nchunks, bivariate_cdf, schedule)
end

# ℓ(x), or -Inf where x leaves the domain of the special functions of the structure (a far solver step in link space)
function _guarded(ℓ, x::AbstractVector{T}) where {T}
    v = try
        ℓ(x)
    catch e
        cause = e isa TaskFailedException ? e.task.exception : e
        cause isa Union{DomainError,InexactError,OverflowError} || rethrow()
        return T(-Inf)
    end
    return isfinite(v) ? v : oftype(v, -Inf)
end

# maximize the loglikelihood `ℓ(x)` from x0; returns (x, loglik, converged, iterations)
function _maximize(ℓ, x0::Vector{Float64}, opts, what)
    l0 = ℓ(x0)
    isfinite(l0) || throw(ArgumentError(
        "the composite loglikelihood of $what is $l0 at its start; check the data and the bounds of the estimator"))
    # the objective is about 1 at the start, so that the first quasi-Newton step stays near it in link space
    s = iszero(l0) ? 1.0 : abs(l0)
    problem = OptimizationProblem(OptimizationFunction((x, _) -> -_guarded(ℓ, x) / s, opts.adtype), x0)
    sol = solve(problem, opts.solver; maxiters = opts.maxiters, reltol = opts.reltol)
    x, l = Vector{Float64}(sol.u), -Float64(sol.objective) * s
    # a solver that ends on a worse or non-finite point leaves the start
    (isfinite(l) && l >= l0) || return x0, l0, false, Int(sol.stats.iterations)
    return x, l, successful_retcode(sol), Int(sol.stats.iterations)
end

# ---------------------------------------------------------------- the schedule of the steps

# the schedule of the fit when the estimator's `schedule` is `nothing`: the stepwise schedule of the R package
const DEFAULT_SCHEDULE = :stepwise

const _TEMPORAL = (:a₁, :α₁, :a₂, :α₂, :β, :d₁, :ε₁, :d₂, :ε₂, :δ, :g₁, :λ₁, :g₂, :λ₂, :μ, :A, :B, :C)
const _SPATIAL = (:w, :π¹, :π², :C, :c, :ν)

# the coefficients of the free parameters whose group is in `groups`
function _step_indices(spec, groups)
    idx = Int[]
    for (j, n) in enumerate(SPSM.paramnames(spec))
        _group(n) in groups && !_fixed(spec.links[j]) && append!(idx, SPSM.blockrange(spec, j))
    end
    return idx
end

# the start of each parameter: the estimator's, a fixed value, else R's start (c from the data) moved inside the bounds
function _start_values(lower::NamedTuple, upper::NamedTuple, start::NamedTuple, c0::Real)
    names = keys(lower)
    default = ST.default_start(MultivariateGneitingMatern, count(n -> _group(n) === :c, names))
    inside(x, lo, hi) = lo < x < hi ? x : isfinite(hi) ? (lo + hi) / 2 : lo > 0 ? 2lo : lo + 1
    return NamedTuple{names}(Tuple(begin
        lo, hi = lower[n], upper[n]
        haskey(start, n) ? start[n] : lo == hi ? lo : inside(_group(n) === :c ? c0 : default[n], lo, hi)
    end for n in names))
end

# the coefficients that make every parameter its value in θ
function _constant_β(spec, θ::NamedTuple)
    β = zeros(SPSM.ncoef(spec))
    for (j, n) in enumerate(SPSM.paramnames(spec))
        β[SPSM.blockrange(spec, j)] .= _constant_coefficients(spec.bases[j], _unlink(spec.links[j], θ[n]))
    end
    return β
end

# the Matérn start of variable v: (c_v, ν_v) of the pure Matérn M_ν(h / c) on its same-variable pairs at lag 0
function _matern_start(P::_Problem, v::Integer, D::Integer, c0::Real, ν0::Real, opts)
    spec, F = P.spec, P.field
    jc, jν = SPSM.blockindex(spec, Symbol("c_", v)), SPSM.blockindex(spec, Symbol("ν_", v))
    lc, lν = spec.links[jc], spec.links[jν]
    _fixed(lc) && _fixed(lν) && return (c0, ν0, nothing)
    rows = (v - 1) * D + 1:v * D
    items = [(i - (v - 1) * D, j - (v - 1) * D, h, 1, 1) for (i, j, h, a, b) in F.items_u0 if a == b == v]
    isempty(items) && return (c0, ν0, nothing)
    sub = _Field(view(F.Z, rows, :), view(F.c, rows, :), view(F.Φc, rows, :), view(F.erf_c, rows, :), items,
        Tuple{Int,Int,Float64,Int,Int}[])
    function ℓ(x)
        # w = A = B = C = 0: at lag 0 the structure is M_ν(h / c), whatever the temporal parameters
        m = MultivariateGneitingMatern(1.0, 0.5, 1.0, 0.5, 0.5, 1.0, 0.5, 1.0, 0.5, 0.5, 1.0, 0.5, 1.0, 0.5, 0.5,
            [SPSM.apply_link(lc, x[1])], [SPSM.apply_link(lν, x[2])], [0.0], [0.0], [0.0], [0.0], ones(1, 1), ones(1, 1))
        return _items_loglikelihood(m, sub, opts; maxlag = 0, keep = P.keep)
    end
    x, l, conv, it = _maximize(ℓ, [_unlink(lc, c0), _unlink(lν, ν0)], opts, "the Matérn start of variable $v")
    return (SPSM.apply_link(lc, x[1]), SPSM.apply_link(lν, x[2]), (step = Symbol("matern_", v), loglik = l,
        converged = conv, iterations = it))
end

# one step: the coefficients `idx` of β by the pairs up to `maxlag` days apart
function _step!(β::Vector{Float64}, P::_Problem, idx::Vector{Int}, maxlag::Integer, opts, name::Symbol, what)
    ℓ(x) = _loglikelihood(P, _with(β, idx, x), maxlag, opts)
    isempty(idx) && return (step = name, loglik = ℓ(β[idx]), converged = true, iterations = 0)
    x, l, conv, it = _maximize(ℓ, β[idx], opts, what)
    β[idx] .= x
    return (step = name, loglik = l, converged = conv, iterations = it)
end

# the fit of one problem: a Matérn start per variable at lag 0 and a spatial step at lag 0, then by R's schedule
# (`:stepwise`) twice a temporal step and a spatial step on all the lags, or (`:joint`) one step on all the free
# coefficients on all the lags; returns (β, loglik, steps)
function _fit_problem(P::_Problem, θ0::NamedTuple, p::Integer, D::Integer, maxlag::Integer, opts, what)
    steps = Any[]
    θ = θ0
    for v in 1:p
        c, ν, info = _matern_start(P, v, D, θ[Symbol("c_", v)], θ[Symbol("ν_", v)], opts)
        θ = merge(θ, NamedTuple{(Symbol("c_", v), Symbol("ν_", v))}((c, ν)))
        info === nothing || push!(steps, info)
    end
    β = _constant_β(P.spec, θ)
    spatial, temporal = _step_indices(P.spec, _SPATIAL), _step_indices(P.spec, _TEMPORAL)
    push!(steps, _step!(β, P, spatial, 0, opts, :spatial_lag0, what))
    if opts.schedule === :joint
        push!(steps, _step!(β, P, _step_indices(P.spec, (_TEMPORAL..., _SPATIAL...)), maxlag, opts, :joint, what))
    else
        for _ in 1:2
            push!(steps, _step!(β, P, temporal, maxlag, opts, :temporal, what))
            # R's schedule: the later spatial steps score all the lags, so that both steps maximize the same likelihood
            push!(steps, _step!(β, P, spatial, maxlag, opts, :spatial, what))
        end
    end
    return β, last(steps).loglik, steps
end

# ---------------------------------------------------------------- the fit per label

"""
    fit_covariance(Z, T, lab::Labels, distances; season, estimator, coords = nothing, crs = :lonlat, rng = nothing,
                   verbose = false) -> CovarianceFit

Fit the covariance of each label to the latent field `Z` with thresholds `T` ((p·D)×N, from [`latent_field`](@ref))
by the censored pairwise likelihood of `estimator`, on the item pairs that it draws once from `rng`.

A pair of days is scored when both have the label, with the structure of the later day. With an indicator or constant
`season`, each (label, level) is fitted on the pairs whose later day is in the level, and a level without days of the
label takes the fit of all its days; otherwise the coefficients of each label are fitted at once. After a Matérn start
per variable and a spatial step at lag 0, the `schedule` of `estimator` runs twice a temporal and a spatial step
(`:stepwise`, the default, R's) or one step on all the free coefficients (`:joint`).
"""
function fit_covariance(Z::AbstractMatrix, T::AbstractMatrix, lab::Labels, distances::AbstractMatrix; season,
        estimator::PairwiseCensored, coords = nothing, crs = :lonlat, rng = nothing, verbose::Bool = false)
    D = size(distances, 1)
    size(Z) == size(T) || throw(DimensionMismatch("Z is $(size(Z)) but T is $(size(T))"))
    size(Z, 2) == length(lab.z) || throw(DimensionMismatch("Z has $(size(Z, 2)) days for $(length(lab.z)) labels"))
    size(Z, 1) % D == 0 || throw(DimensionMismatch("Z has $(size(Z, 1)) rows, not a multiple of the $D sites"))
    p = size(Z, 1) ÷ D
    e = estimator
    _check_estimator(e, p)
    opts = _solver_settings(e)
    lower, upper, start = covariance_settings(e, p)
    spec = covariance_spec(season, lower, upper)
    design = something(e.pairs, AllPairs(maxdist = e.maxdist))
    items_u0, items_u = ST.item_pairs(design, distances, p; coords, crs, rng)
    field = _Field(Z, T, items_u0, items_u, e.threshold_clamp)
    # c starts at half the median distance of the site pairs at lag 0 (R's 1 km is far from real ranges)
    hs = [h for (_, _, h, _, _) in items_u0 if h > 0]
    c0 = isempty(hs) ? 1.0 : sort(hs)[cld(length(hs), 2)] / 2
    θ0 = _start_values(lower, upper, start, c0)
    K = lab.K
    β = zeros(SPSM.ncoef(spec), K)
    loglik = zeros(K)
    history = Vector{Any}(undef, K)
    lv = season isa NamedTuple ? nothing : _levels(season_basis(season))
    for k in 1:K
        inlabel = BitVector(lab.z .== k)
        if lv === nothing
            P = _Problem(spec, field, _Keep(inlabel, inlabel), lab.n2t)
            verbose && @info "MSTWeatherGen: covariance of label $k ($(count(inlabel)) days, $(length(P.ts)) structures)"
            β[:, k], loglik[k], steps = _fit_problem(P, θ0, p, D, e.maxlag, opts, "label $k")
            history[k] = (days = count(inlabel), steps = steps)
        else
            lev, L = lv
            cell = covariance_spec(0, lower, upper)
            whole = nothing
            cells = Any[]
            for l in 1:L
                later = inlabel .& BitVector(lev[lab.n2t] .== l)
                if any(later)
                    verbose && @info "MSTWeatherGen: covariance of label $k, level $l ($(count(later)) days)"
                    P = _Problem(cell, field, _Keep(inlabel, later), lab.n2t)
                    η, ℓ, steps = _fit_problem(P, θ0, p, D, e.maxlag, opts, "label $k, level $l")
                    loglik[k] += ℓ
                    push!(cells, (level = l, days = count(later), loglik = ℓ, steps = steps))
                else
                    if whole === nothing
                        verbose && @info "MSTWeatherGen: covariance of label $k over its $(count(inlabel)) days"
                        P = _Problem(cell, field, _Keep(inlabel, inlabel), lab.n2t)
                        ηw, ℓw, stepsw = _fit_problem(P, θ0, p, D, e.maxlag, opts, "label $k")
                        whole = ηw
                        push!(cells, (level = 0, days = count(inlabel), loglik = ℓw, steps = stepsw))
                    end
                    η = whole
                end
                for j in eachindex(spec.bases)
                    β[SPSM.blockrange(spec, j)[l], k] = η[j]
                end
            end
            history[k] = (days = count(inlabel), cells = cells)
        end
    end
    fit = CovarianceFit(season, lower, upper, spec, β, loglik, (length(items_u0), length(items_u)), history)
    n, total = _unconverged(fit)
    n > 0 && @warn "MSTWeatherGen: $n of the $total covariance fit steps stopped before converging (maxiters = " *
                   "$(e.maxiters)); raise maxiters in the estimator, or see the steps in `history`"
    return fit
end

# the number of fit steps that did not converge, and the number of steps
function _unconverged(c::CovarianceFit)
    n = total = 0
    for h in c.history
        steps = haskey(h, :steps) ? h.steps : reduce(vcat, (cell.steps for cell in h.cells); init = Any[])
        for s in steps
            total += 1
            s.converged || (n += 1)
        end
    end
    return n, total
end
