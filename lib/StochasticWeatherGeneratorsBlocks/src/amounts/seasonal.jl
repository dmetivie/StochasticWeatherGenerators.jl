# Seasonal: a distribution family with seasonal parameters, fitted by maximum likelihood, and the estimators of the
# seasonal probability of the body of a spliced amount.

"""
    LogitLeastSquares()

The estimator of a seasonal probability by least squares on the logit of the daily proportions.

Days whose proportion is 0, 1 or undefined are left out.
"""
struct LogitLeastSquares end

"""
    MaximumLikelihood()

The estimator of a seasonal probability by maximum likelihood of a seasonal Bernoulli, started from `LogitLeastSquares()`.
"""
struct MaximumLikelihood end

"""
    SeasonalProbability(; season = 1, estimator = LogitLeastSquares())

The seasonal probability that a wet-day amount falls in the body of a [`Spliced`](@ref) law, a trigonometric curve of
degree `season`.
"""
struct SeasonalProbability{E} <: AbstractPart
    season::Int
    estimator::E
end

function SeasonalProbability(; season = 1, estimator = LogitLeastSquares())
    season = _check_degree(season, "season of SeasonalProbability")
    (estimator isa LogitLeastSquares || estimator isa MaximumLikelihood) || throw(ArgumentError(
        "estimator must be LogitLeastSquares() or MaximumLikelihood(), got $(repr(estimator))"))
    return SeasonalProbability(season, estimator)
end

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
    Seasonal(F; season = 1, init = nothing, solver = nothing, adtype = nothing, maxiters = 1000,
             pooled_maxiters = nothing, tolerance_scale = :sum, solve_kwargs = (;), additional_loss = nothing)

The distribution family `F` whose parameters are trigonometric curves of degree `season`, fitted by maximum likelihood.

`init` is a NamedTuple of starting parameter values or a coefficient vector. `solver = nothing` takes the solver of the
fit; `EGPD` needs a derivative-free one. `tolerance_scale = :sum` rescales the solver tolerances `g_abstol` and `abstol`
to the sum of the log-likelihood, `:mean` leaves `solve_kwargs` as given.
"""
struct Seasonal{F,S,I,V,A,L} <: AbstractPart
    family::Type{F}
    season::S
    init::I
    solver::V
    adtype::A
    maxiters::Int
    pooled_maxiters::Union{Nothing,Int}
    tolerance_scale::Symbol
    solve_kwargs::NamedTuple
    additional_loss::L
end

function Seasonal(F::Type{<:Distribution}; season = 1, init = nothing, solver = nothing, adtype = nothing,
        maxiters = 1000, pooled_maxiters = nothing, tolerance_scale = :sum, solve_kwargs = (;), additional_loss = nothing)
    names = _family_names(F)
    season = _check_season(season, "Seasonal"; names)
    if init isa NamedTuple
        Set(keys(init)) == Set(names) || throw(ArgumentError(
            "init must name exactly $(join(repr.(names), ", ")), got $(join(repr.(keys(init)), ", "))"))
        all(v -> v isa Real, values(init)) || throw(ArgumentError("init must hold numbers, got $(repr(init))"))
    elseif init isa AbstractVector
        all(v -> v isa Real, init) || throw(ArgumentError("init must hold numbers, got $(repr(init))"))
        init = collect(Float64, init)
    elseif init !== nothing
        throw(ArgumentError("init must be a NamedTuple of parameter values, a coefficient vector or nothing, got $(repr(init))"))
    end
    (maxiters isa Integer && !(maxiters isa Bool) && maxiters >= 1) ||
        throw(ArgumentError("maxiters must be a positive integer, got $(repr(maxiters))"))
    (pooled_maxiters === nothing || (pooled_maxiters isa Integer && !(pooled_maxiters isa Bool) && pooled_maxiters >= 1)) ||
        throw(ArgumentError("pooled_maxiters must be a positive integer or nothing, got $(repr(pooled_maxiters))"))
    tolerance_scale in (:sum, :mean) ||
        throw(ArgumentError("tolerance_scale must be :sum or :mean, got $(repr(tolerance_scale))"))
    solve_kwargs isa NamedTuple || throw(ArgumentError("solve_kwargs must be a NamedTuple, got $(repr(solve_kwargs))"))
    return Seasonal(F, season, init, solver, adtype, Int(maxiters),
        pooled_maxiters === nothing ? nothing : Int(pooled_maxiters), tolerance_scale, solve_kwargs, additional_loss)
end

has_additional_loss(m::Seasonal) = m.additional_loss !== nothing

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
function _init_coefficients(m::Seasonal)
    spec = SPSM.seasonal_family(m.family, SPSM.ConstantBasis()).spec
    names = SPSM.paramnames(spec)
    total = sum(_ncoef_of(m, nm) for nm in names)
    if m.init isa AbstractVector
        length(m.init) == total || throw(ArgumentError(
            "init has $(length(m.init)) coefficients, but Seasonal($(nameof(m.family)); season = $(m.season)) has $total"))
        return Vector{Float64}(m.init)
    elseif m.init === nothing
        return zeros(total)
    end
    return Float64[c for (j, nm) in enumerate(names)
                   for c in [_link_start(spec.links[j], m.init[nm]); zeros(_ncoef_of(m, nm) - 1)]]
end

# the solver of the fit of `m`: its own, else the one of the fit, with the refusals of a missing or unsaved one
function _tail_solver(m::Seasonal, fitsolver)
    _check_saved_solver(m.solver, "Seasonal($(nameof(m.family)))")
    _check_saved_solver(m.adtype, "Seasonal($(nameof(m.family)))")
    if m.solver === nothing && derivative_free(m.family)
        throw(ArgumentError("Seasonal($(nameof(m.family))) has no derivative in its parameters: " *
                            "pass a derivative-free solver, e.g. `solver = NelderMead()`"))
    end
    return m.solver === nothing ? fitsolver : m.solver
end

"""
    _fit_tail(m::Seasonal, y, t, θ0, T; maxiters, solver) -> (coef, info)

Fit the seasonal family of `m` by maximum likelihood to the values `y` seen at the period indices `t`, from the
coefficients `θ0`, and return the coefficients and `(converged, iterations)`.

`solver` is the one of the fit, used when `m` has none. Without values the coefficients stay at `θ0`.
"""
function _fit_tail(m::Seasonal, y::AbstractVector{<:Real}, t::AbstractVector{<:Integer}, θ0::AbstractVector{<:Real},
        T::Integer; maxiters::Integer, solver)
    sv = _tail_solver(m, solver)
    n = length(y)
    n == 0 && return Vector{Float64}(θ0), (converged = true, iterations = 0)
    m0 = SPSM.SmoothDistribution(m.family, T; K = 1, season = m.season, init = Vector{Float64}(θ0))
    kw = merge((; maxiters), m.solve_kwargs)
    if m.tolerance_scale === :sum
        kw = merge(kw, (; g_abstol = get(m.solve_kwargs, :g_abstol, 1e-8) / n))
        haskey(m.solve_kwargs, :abstol) && (kw = merge(kw, (; abstol = m.solve_kwargs.abstol / n)))
    end
    adtype = something(m.adtype, derivative_free(m.family) ? ADTypes.NoAutoDiff() : SPSM.default_adtype())
    sf = SPSM.fit(SPSM.SeasonalFit, m0, y; n2t = t, solver = sv, adtype, solve_kwargs = kw,
        _aloss(bind_loss(m.additional_loss, t, T))...)
    coef = Vector{Float64}(SPSM.column(m0.family.spec, SPSM.coef(sf.model), 1))
    return coef, (converged = _converged(sf.history), iterations = _iterations(sf.history))
end

"""
    _fit_weight(estimator, r, t, T, d; at, solver) -> coefficients

Return the coefficients of the trigonometric curve of degree `d` of the probability that an amount of `r`, seen at the
period indices `t`, is at most `at`.
"""
function _fit_weight(::LogitLeastSquares, r::AbstractVector{<:Real}, t::AbstractVector{<:Integer}, T::Integer, d::Integer;
        at::Real, solver = nothing)
    p = [count(i -> r[i] <= at, g) / length(g) for g in SPSM.group_by_time(t, T)]
    keep = findall(x -> 0 < x < 1, p)
    if isempty(keep)
        @warn "no period index has amounts on both sides of $at: the probability of the body is constant"
        return [logit(clamp(isempty(r) ? 0.5 : mean(r .<= at), 1e-6, 1 - 1e-6)); zeros(2d)]
    end
    return SPSM.design_matrix(SPSM.TrigBasis(T, d), keep) \ logit.(p[keep])
end

function _fit_weight(::MaximumLikelihood, r::AbstractVector{<:Real}, t::AbstractVector{<:Integer}, T::Integer, d::Integer;
        at::Real, solver)
    start = _fit_weight(LogitLeastSquares(), r, t, T, d; at)
    y = Float64.(r .<= at)
    (all(==(1.0), y) || all(==(0.0), y)) && return start     # the maximum is at infinity
    m0 = SPSM.SmoothDistribution(Bernoulli, T; K = 1, season = d, init = start)
    m = _first(SPSM.fit_mle(m0, y; n2t = t, solver))
    return Vector{Float64}(SPSM.column(m.family.spec, SPSM.coef(m), 1))
end
