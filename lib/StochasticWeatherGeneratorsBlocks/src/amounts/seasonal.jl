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
