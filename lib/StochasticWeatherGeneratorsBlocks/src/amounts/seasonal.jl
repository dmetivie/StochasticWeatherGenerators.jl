# Seasonal: a distribution family with seasonal parameters, fitted by maximum likelihood, and the estimators of the
# seasonal probability of the body of a spliced amount.

"""
    SeasonalProbability(; season = 1)

The seasonal probability that a wet-day amount falls in the body of a [`Spliced`](@ref) law, a trigonometric curve of
degree `season`, fitted by [`MaximumLikelihood`](@ref) or [`LogitLeastSquares`](@ref).
"""
struct SeasonalProbability <: AbstractPart
    season::Int
end

SeasonalProbability(; season = 1) = SeasonalProbability(_check_degree(season, "season of SeasonalProbability"))

"""
    CurveTarget(name; target = 1.0, scale = 0.1, weights = :data)

The `additional_loss` that adds `Σₜ wₜ (θ(t) - target)² / scale` for the seasonal parameter `name`.

`wₜ` is the share of the observations on period `t` (`weights = :data`) or `1/T` (`weights = :uniform`).
"""
struct CurveTarget
    name::Symbol
    target::Float64
    scale::Float64
    weights::Symbol
end

function CurveTarget(name::Symbol; target::Real = 1.0, scale::Real = 0.1, weights::Symbol = :data)
    isfinite(target) || throw(ArgumentError("target must be finite, got $target"))
    (isfinite(scale) && scale > 0) || throw(ArgumentError("scale must be positive, got $scale"))
    weights in (:data, :uniform) || throw(ArgumentError("weights must be :data or :uniform, got $(repr(weights))"))
    return CurveTarget(name, Float64(target), Float64(scale), weights)
end

function (c::CurveTarget)(phi, θ, p)
    c.weights === :data && throw(ArgumentError("CurveTarget(…; weights = :data) needs `bind_loss(c, n2t, T)` first"))
    return _BoundCurveTarget(c.name, c.target, c.scale, fill(1 / p.T, p.T))(phi, θ, p)
end

# families whose likelihood has no derivative: their fit needs a derivative-free solver
derivative_free(::Type) = false
derivative_free(::Type{<:EGPD}) = true

"""
    Seasonal(F; season = 1)

The distribution family `F` whose parameters are trigonometric curves of degree `season` (an Int or a NamedTuple of
degrees by parameter), fitted by [`MaximumLikelihood`](@ref).
"""
struct Seasonal{F,S} <: AbstractPart
    family::Type{F}
    season::S
end

Seasonal(F::Type{<:Distribution}; season = 1) =
    Seasonal(F, _check_season(season, "Seasonal"; names = _family_names(F)))

# the checks of a maximum-likelihood fit of `m`: the names of `init` and of the extra weights of `shrinkage`, the pooled fit that
# the shrinkage pulls toward, and the solver of a family without derivatives
function check_estimator(m::Seasonal, est::MaximumLikelihood)
    names = _family_names(m.family)
    est.init isa NamedTuple && Set(keys(est.init)) != Set(names) && throw(ArgumentError(
        "init must name exactly $(join(repr.(names), ", ")), got $(join(repr.(keys(est.init)), ", "))"))
    for nm in keys(_extra(est.shrinkage))
        nm in names || throw(ArgumentError(
            "Shrink(extra) names $(repr(nm)), which is not a parameter of $(nameof(m.family)) ($(join(repr.(names), ", ")))"))
    end
    _shrinks(est.shrinkage) && est.pooled_maxiters === nothing &&
        throw(ArgumentError("shrinkage pulls each regime toward the pooled fit of its station: set pooled_maxiters"))
    est.solver === nothing && derivative_free(m.family) && throw(ArgumentError(
        "Seasonal($(nameof(m.family))) has no derivative in its parameters: pass a derivative-free solver, " *
        "e.g. `MaximumLikelihood(solver = NelderMead())`"))
    return nothing
end

# a seasonal probability takes the shrinkage of a maximum-likelihood fit only
function check_estimator(::SeasonalProbability, est::MaximumLikelihood)
    d = MaximumLikelihood()
    isempty(_extra(est.shrinkage)) || throw(ArgumentError(
        "a SeasonalProbability takes a Shrink(λ) without extra, got $(repr(est.shrinkage))"))
    for f in (:init, :solver, :adtype, :maxiters, :pooled_maxiters, :tolerance_scale, :solve_kwargs, :additional_loss,
            :guard)
        _eq(getfield(est, f), getfield(d, f)) || throw(ArgumentError(
            "a SeasonalProbability is fitted by MaximumLikelihood(shrinkage = Shrink(λ)) by Newton's method: " *
            "$f is not used, leave it at its default"))
    end
    return nothing
end

# the parameter names of a family, from its `seasonal_family` declaration
_family_names(F::Type{<:Distribution}) = SPSM.paramnames(SPSM.seasonal_family(F, SPSM.ConstantBasis()).spec)

# a `CurveTarget` with its weights `w` over the period
struct _BoundCurveTarget
    name::Symbol
    target::Float64
    scale::Float64
    w::Vector{Float64}
end

function (b::_BoundCurveTarget)(phi, θ, p)
    v = getproperty(phi(1:p.T, θ), b.name)
    s = zero(eltype(v))
    for t in eachindex(v, b.w)
        s += b.w[t] * (v[t] - b.target)^2
    end
    return s / b.scale
end

"""
    bind_loss(f, n2t, T)

Return the `additional_loss` `f` ready for a fit on the period indices `n2t` over a period `T`.

A [`CurveTarget`](@ref) with `weights = :data` takes the share of the observations on each period as its weights; any
other loss is returned as it is.
"""
bind_loss(f, n2t, T) = f
bind_loss(c::CurveTarget, n2t, T) = _BoundCurveTarget(c.name, c.target, c.scale,
    c.weights === :data ? length.(SPSM.group_by_time(n2t, T)) ./ max(length(n2t), 1) : fill(1 / T, T))

# ---------------------------------------------------------------- fit of a seasonal family

# the number of coefficients of parameter `name` of the family of `m`
_ncoef_of(m::Seasonal, name::Symbol) = 2 * (m.season isa Integer ? m.season : m.season[name]) + 1

# the value of a parameter on the scale of its link, for the coefficient that holds its mean level
_link_start(::SPSM.LogLink, v) = log(v)
_link_start(::SPSM.LogitLink, v) = logit(v)
_link_start(::SPSM.IdentityLink, v) = v
_link_start(link, v) = not_available("a Seasonal init with the link $(nameof(typeof(link)))")

# the starting coefficients of a fit: constant curves from a NamedTuple, a given vector, or zeros
function _init_coefficients(m::Seasonal, est::MaximumLikelihood)
    spec = SPSM.seasonal_family(m.family, SPSM.ConstantBasis()).spec
    names = SPSM.paramnames(spec)
    total = sum(_ncoef_of(m, nm) for nm in names)
    if est.init isa AbstractVector
        length(est.init) == total || throw(ArgumentError(
            "init has $(length(est.init)) coefficients, but Seasonal($(nameof(m.family)); season = $(m.season)) has $total"))
        return Vector{Float64}(est.init)
    elseif est.init === nothing
        return zeros(total)
    end
    return Float64[c for (j, nm) in enumerate(names)
                   for c in [_link_start(spec.links[j], est.init[nm]); zeros(_ncoef_of(m, nm) - 1)]]
end

# the solver of the fit of `m`: that of `est`, else the one of the fit, with the refusals of a missing or unsaved one
function _tail_solver(m::Seasonal, est::MaximumLikelihood, fitsolver)
    _check_saved_solver(est.solver, "MaximumLikelihood")
    _check_saved_solver(est.adtype, "MaximumLikelihood")
    if est.solver === nothing && derivative_free(m.family)
        throw(ArgumentError("Seasonal($(nameof(m.family))) has no derivative in its parameters: " *
                            "pass a derivative-free solver, e.g. `MaximumLikelihood(solver = NelderMead())`"))
    end
    return est.solver === nothing ? fitsolver : est.solver
end

# the term `Σⱼ wⱼ (θⱼ - refⱼ)²` of an `additional_loss`, that pulls the coefficients toward `ref`
struct _Shrinkage
    w::Vector{Float64}
    ref::Vector{Float64}
end

(s::_Shrinkage)(_, θ, _) = sum(s.w .* abs2.(θ .- s.ref))

# the sum of two `additional_loss` terms, either `nothing`
struct _SumLoss{A,B}
    a::A
    b::B
end

(s::_SumLoss)(phi, θ, p) = s.a(phi, θ, p) + s.b(phi, θ, p)

_add_loss(a, ::Nothing) = a
_add_loss(::Nothing, b) = b
_add_loss(::Nothing, ::Nothing) = nothing
_add_loss(a, b) = _SumLoss(a, b)

# the weight of each coefficient of `m` in its pull toward the pooled fit, or `nothing` when there is none
function _shrinkage_weights(m::Seasonal, est::MaximumLikelihood)
    λ, extra = _λ(est.shrinkage), _extra(est.shrinkage)
    w = Float64[j == 1 ? λ : λ + get(extra, nm, 0.0)
                for nm in _family_names(m.family) for j in 1:_ncoef_of(m, nm)]
    return all(iszero, w) ? nothing : w
end

"""
    _fit_tail(m::Seasonal, est::MaximumLikelihood, y, t, θ0, T; maxiters, solver, shrink = nothing, w = nothing) -> (coef, info)

Fit the seasonal family of `m` by maximum likelihood to the values `y` seen at the period indices `t`, from the
coefficients `θ0`, and return the coefficients and `(converged, iterations)`.

`solver` is the one of the fit, used when `est` has none, `shrink` a `_Shrinkage` added to the loss, and `w` the
weights of the values. Without values
the coefficients stay at `θ0`.
"""
function _fit_tail(m::Seasonal, est::MaximumLikelihood, y::AbstractVector{<:Real}, t::AbstractVector{<:Integer},
        θ0::AbstractVector{<:Real}, T::Integer; maxiters::Integer, solver, shrink = nothing, w = nothing)
    sv = _tail_solver(m, est, solver)
    isempty(y) && return Vector{Float64}(θ0), (converged = true, iterations = 0)
    n = w === nothing ? length(y) : sum(w)
    m0 = SPSM.SmoothDistribution(m.family, T; K = 1, season = m.season, init = Vector{Float64}(θ0))
    kw = merge((; maxiters), est.solve_kwargs)
    if est.tolerance_scale === :sum
        kw = merge(kw, (; g_abstol = get(est.solve_kwargs, :g_abstol, 1e-8) / n))
        haskey(est.solve_kwargs, :abstol) && (kw = merge(kw, (; abstol = est.solve_kwargs.abstol / n)))
    end
    adtype = something(est.adtype, derivative_free(m.family) ? ADTypes.NoAutoDiff() : SPSM.default_adtype())
    sf = SPSM.fit(SPSM.SeasonalFit, m0, y, (w === nothing ? () : (w,))...; n2t = t, solver = sv, adtype, solve_kwargs = kw,
        _aloss(_add_loss(bind_loss(est.additional_loss, t, T), shrink))...)
    coef = Vector{Float64}(SPSM.column(m0.family.spec, SPSM.coef(sf.model), 1))
    return coef, (converged = _converged(sf.history), iterations = _iterations(sf.history))
end

"""
    _fit_weight(estimator, r, t, T, d; at, reference, shrinkage) -> coefficients

Return the coefficients of the trigonometric curve of degree `d` of the probability that an amount of `r`, seen at the
period indices `t`, is at most `at`.

`MaximumLikelihood()` starts from `reference`, by default zero, and subtracts `shrinkage ‖θ - reference‖²` from the
loglikelihood.
"""
function _fit_weight(::LogitLeastSquares, r::AbstractVector{<:Real}, t::AbstractVector{<:Integer}, T::Integer, d::Integer;
        at::Real, w = nothing)
    groups = SPSM.group_by_time(t, T)
    p = w === nothing ? [count(i -> r[i] <= at, g) / length(g) for g in groups] :
        [sum(i -> w[i] * (r[i] <= at), g; init = 0.0) / sum(i -> w[i], g; init = 0.0) for g in groups]
    keep = findall(x -> 0 < x < 1, p)
    if isempty(keep)
        @warn "no period index has amounts on both sides of $at: the probability of the body is constant"
        share = isempty(r) ? 0.5 : w === nothing ? mean(r .<= at) : sum(w .* (r .<= at)) / sum(w)
        return [logit(clamp(share, 1e-6, 1 - 1e-6)); zeros(2d)]
    end
    return SPSM.design_matrix(SPSM.TrigBasis(T, d), keep) \ logit.(p[keep])
end

# the Newton iterations of the paper code (`fit_small_rain_probability`, HMM_Spatial_codepaper d025421), with its names
function _fit_weight(::MaximumLikelihood, r::AbstractVector{<:Real}, t::AbstractVector{<:Integer}, T::Integer, d::Integer;
        at::Real, reference = zeros(2d + 1), shrinkage = 0.0, w = nothing)
    trials, small = zeros(T), zeros(T)
    for (i, (rᵢ, tᵢ)) in enumerate(zip(r, t))
        wᵢ = w === nothing ? 1 : w[i]
        trials[tᵢ] += wᵢ
        small[tᵢ] += wᵢ * (rᵢ ≤ at)
    end
    days = findall(>(0), trials)
    X, m, c = SPSM.design_matrix(SPSM.TrigBasis(T, d), days), trials[days], small[days]
    objective(θ) = sum(m .* log1pexp.(X * θ) .- c .* (X * θ)) + shrinkage * sum(abs2, θ .- reference)
    θ = float.(collect(reference))
    for _ in 1:200
        p = logistic.(X * θ)
        gradient = X' * (m .* p .- c) .+ 2shrinkage .* (θ .- reference)
        hessian = X' * (X .* (m .* p .* (1 .- p))) + (2shrinkage + 1e-10) * I
        Δ = hessian \ gradient
        step, current = 1.0, objective(θ)
        while objective(θ .- step .* Δ) > current && step > 1e-12
            step /= 2
        end
        θ .-= step .* Δ
        maximum(abs, step .* Δ) < 1e-10 && break
    end
    return θ
end

# the probability of the body of a regime by `est`, from and toward `reference`, the fit over all regimes
_fit_body(w::SeasonalProbability, est::LogitLeastSquares, r, t, T, at, _; weights = nothing) =
    _fit_weight(est, r, t, T, w.season; at, w = weights)
_fit_body(w::SeasonalProbability, est::MaximumLikelihood, r, t, T, at, reference; weights = nothing) =
    _fit_weight(est, r, t, T, w.season; at, reference, shrinkage = _λ(est.shrinkage), w = weights)
