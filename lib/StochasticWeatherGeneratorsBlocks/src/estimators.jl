# Estimators: how each part of a product generator is fitted. They live in the algorithm (`TwoStage`), not in the model.

function _check_bool(v, name)
    v isa Bool || throw(ArgumentError("$name must be true or false, got $(repr(v))"))
    return v
end

function _check_shrinkage(v, name)
    (v isa Real && !(v isa Bool) && isfinite(v) && v >= 0) ||
        throw(ArgumentError("$name must be a finite nonnegative number, got $(repr(v))"))
    return Float64(v)
end

# ---------------------------------------------------------------- regimes

"""
    BaumWelch(; init = SliceEM(...), starts = 1, maxiter = 10_000, tol = 1e-3, robust = true, additional_loss = nothing)

The estimator of the regime HMM with independent stations by the Baum-Welch algorithm.

`init` is a `SliceEM` or a `SmoothARPeriodicHMM` with the sizes and seasons of the fit. With `starts > 1` and a
`SliceEM`, the HMM is fitted from `starts` random starts and the one of largest loglikelihood is kept.
"""
struct BaumWelch{I,P}
    init::I
    starts::Int
    maxiter::Int
    tol::Float64
    robust::Bool
    additional_loss::P
end

function BaumWelch(; init = _default_init(), starts = 1, maxiter = 10_000, tol = 1e-3, robust = true,
        additional_loss = nothing)
    (_is_sliceem(init) || init isa SPSM.SmoothARPeriodicHMM) || throw(ArgumentError(
        "init must be a SliceEM or a SmoothARPeriodicHMM, got a $(typeof(init))"))
    starts = SWGC.check_count(starts, "starts")
    starts > 1 && !_is_sliceem(init) && throw(ArgumentError(
        "starts = $starts needs a SliceEM init: a given $(nameof(typeof(init))) is a single start"))
    return BaumWelch(init, starts, SWGC.check_count(maxiter, "maxiter"), SWGC.check_positive(tol, "tol"),
        _check_bool(robust, "robust"), additional_loss)
end

"""
    SpatialEM(; init = BaumWelch(), QMC_m = 30, QMC_E = 1, pair_fraction = 0.3, maxiter = 20, maxiters_R = 100,
              tol = 1e-3, robust = false, solver = nothing, additional_loss = nothing)

The estimator of the regime HMM with a [`Spatial`](@ref) emission, by EM from an HMM with independent stations.

`init` is the [`BaumWelch`](@ref) that fits that HMM, or a `SmoothARPeriodicHMMSpatial` to start from. `QMC_m` and
`QMC_E` are the quasi-Monte-Carlo budgets of the likelihood in the fit and in the E-step, `pair_fraction` the fraction
of the largest distance below which pairs enter the range fit, `maxiter` and `tol` the EM limits and `maxiters_R` the
solver iterations of the range fit. `solver = nothing` takes the solver of the fit. `Chain(SpatialEM(…),
DirectLoglikelihood(…))` then maximizes the loglikelihood in all the coefficients at once; with `maxiter = 0` the
direct fit replaces the EM.
"""
struct SpatialEM{I,S,P}
    init::I
    QMC_m::Int
    QMC_E::Int
    pair_fraction::Float64
    maxiter::Int
    maxiters_R::Int
    tol::Float64
    robust::Bool
    solver::S
    additional_loss::P
end

function SpatialEM(; init = BaumWelch(), QMC_m = 30, QMC_E = 1, pair_fraction = 0.3, maxiter = 20, maxiters_R = 100,
        tol = 1e-3, robust = false, solver = nothing, additional_loss = nothing)
    (init isa BaumWelch || init isa SPSM.SmoothARPeriodicHMMSpatial) || throw(ArgumentError(
        "init must be a BaumWelch(…) or a SmoothARPeriodicHMMSpatial, got a $(typeof(init))"))
    (pair_fraction isa Real && 0 < pair_fraction <= 1) ||
        throw(ArgumentError("pair_fraction must be in (0, 1], got $(repr(pair_fraction))"))
    return SpatialEM(init, SWGC.check_count(QMC_m, "QMC_m"), SWGC.check_count(QMC_E, "QMC_E"), Float64(pair_fraction),
        SWGC.check_count(maxiter, "maxiter", 0), SWGC.check_count(maxiters_R, "maxiters_R"), SWGC.check_positive(tol, "tol"),
        _check_bool(robust, "robust"), solver, additional_loss)
end

"""
    Viterbi()

Decode the regimes by the most likely path.
"""
struct Viterbi end

"""
    Posterior()

Weight each day of the fit of the blocks by the posterior probability of each regime.

Experimental: may change in minor releases.
"""
struct Posterior end

# ---------------------------------------------------------------- parts of the blocks

"""
    OccurrenceFit(; from = :regimes, counting = :calendar, additional_loss = nothing, dependence = nothing)

The estimator of an [`Occurrence`](@ref).

`from = :regimes` reuses the regime emission when it covers these stations, `:data` always refits. `counting` applies to
`Monthly()` tables, and `dependence` is the estimator of the occurrence copula (`MomentMatching()` by default).
"""
struct OccurrenceFit{P,E}
    from::Symbol
    counting::Symbol
    additional_loss::P
    dependence::E
end

function OccurrenceFit(; from = :regimes, counting = :calendar, additional_loss = nothing, dependence = nothing)
    from in (:regimes, :data) || throw(ArgumentError("from must be :regimes or :data, got $(repr(from))"))
    counting in (:calendar, :legacy) ||
        throw(ArgumentError("counting must be :calendar or :legacy, got $(repr(counting))"))
    (dependence === nothing || dependence isa AbstractDependenceEstimator) || throw(ArgumentError(
        "dependence must be MomentMatching() or nothing, got $(repr(dependence))"))
    return OccurrenceFit(from, counting, additional_loss, dependence)
end

const _MIXTURE_EM = (maxiter = 5000, tol = 2e-4, robust = true)

"""
    MixtureEM(; maxiter = 5000, tol = 2e-4, robust = true, additional_loss = nothing)

The estimator of a [`Mixture`](@ref) by EM.
"""
struct MixtureEM{P}
    maxiter::Int
    tol::Float64
    robust::Bool
    additional_loss::P
end

MixtureEM(; maxiter = _MIXTURE_EM.maxiter, tol = _MIXTURE_EM.tol, robust = _MIXTURE_EM.robust, additional_loss = nothing) =
    MixtureEM(SWGC.check_count(maxiter, "maxiter"), SWGC.check_positive(tol, "tol"), _check_bool(robust, "robust"),
        additional_loss)

"""
    LogitLeastSquares()

The estimator of a seasonal probability by least squares on the logit of the daily proportions.

Days whose proportion is 0, 1 or undefined are left out.
"""
struct LogitLeastSquares end

"""
    Shrink(λ; extra = (;))

The shrinkage of a fit toward a reference: it adds `λ ‖θ - θ₀‖²` to the loss, and `extra = (ξ = w,)` adds `w` more on
the seasonal harmonics of the parameter `ξ`.
"""
struct Shrink
    λ::Float64
    extra::NamedTuple
end

function Shrink(λ; extra = (;))
    λ = _check_shrinkage(λ, "the λ of Shrink")
    extra isa NamedTuple || throw(ArgumentError("extra must be a NamedTuple such as (ξ = 1.0,), got $(repr(extra))"))
    for (nm, w) in pairs(extra)
        _check_shrinkage(w, "extra.$nm")
    end
    return Shrink(λ, NamedTuple{keys(extra)}(Float64.(values(extra))))
end

# the weights of a shrinkage, zero without one
_λ(s::Nothing) = 0.0
_λ(s::Shrink) = s.λ
_extra(s::Nothing) = (;)
_extra(s::Shrink) = s.extra
_shrinks(s) = _λ(s) > 0 || any(>(0), values(_extra(s)))

"""
    TailGuard(; ξmax = 0.5, p = 1e-4, qmax = 1000.0)

The check of a fitted tail: the cells (regime, station) whose shape `ξ` exceeds `ξmax` on a day, or whose quantile of
level `1 - p` exceeds `qmax`, are listed in `fitinfo(g).flags` with a warning.
"""
struct TailGuard
    ξmax::Float64
    p::Float64
    qmax::Float64
end

function TailGuard(; ξmax = 0.5, p = 1e-4, qmax = 1000.0)
    (p isa Real && 0 < p < 1) || throw(ArgumentError("p must be in (0, 1), got $(repr(p))"))
    return TailGuard(SWGC.check_positive(ξmax, "ξmax"), Float64(p), SWGC.check_positive(qmax, "qmax"))
end

"""
    MaximumLikelihood(; init = nothing, solver = nothing, adtype = nothing, maxiters = 1000, pooled_maxiters = nothing,
                      shrinkage = nothing, tolerance_scale = :sum, solve_kwargs = (;), additional_loss = nothing,
                      guard = nothing)

The estimator by maximum likelihood of a [`Seasonal`](@ref) family, of a [`SeasonalProbability`](@ref) and of a
[`Difference`](@ref).

`init` is a NamedTuple of starting parameter values or a coefficient vector. `solver = nothing` takes the solver of the
fit; `EGPD` needs a derivative-free one. `pooled_maxiters` first fits each station over all its regimes, and starts its
regimes from that fit. `shrinkage = Shrink(λ; extra)` then pulls each regime toward `θ₀`, the pooled fit, and a `guard =
TailGuard()` checks the tail of a [`Spliced`](@ref) amount. `tolerance_scale = :sum` rescales the solver
tolerances `g_abstol` and `abstol` to the sum of the log-likelihood, `:mean` leaves `solve_kwargs` as given. A
seasonal probability uses a `Shrink(λ)` only, toward its fit over all the regimes, and a difference `solver` and
`additional_loss` only.
"""
struct MaximumLikelihood{I,V,A,L}
    init::I
    solver::V
    adtype::A
    maxiters::Int
    pooled_maxiters::Union{Nothing,Int}
    shrinkage::Union{Nothing,Shrink}
    tolerance_scale::Symbol
    solve_kwargs::NamedTuple
    additional_loss::L
    guard::Union{Nothing,TailGuard}
end

function MaximumLikelihood(; init = nothing, solver = nothing, adtype = nothing, maxiters = 1000,
        pooled_maxiters = nothing, shrinkage = nothing, tolerance_scale = :sum, solve_kwargs = (;),
        additional_loss = nothing, guard = nothing)
    if init isa NamedTuple
        all(v -> v isa Real, values(init)) || throw(ArgumentError("init must hold numbers, got $(repr(init))"))
    elseif init isa AbstractVector
        all(v -> v isa Real, init) || throw(ArgumentError("init must hold numbers, got $(repr(init))"))
        init = collect(Float64, init)
    elseif init !== nothing
        throw(ArgumentError("init must be a NamedTuple of parameter values, a coefficient vector or nothing, got $(repr(init))"))
    end
    maxiters = SWGC.check_count(maxiters, "maxiters")
    pooled_maxiters === nothing || (pooled_maxiters = SWGC.check_count(pooled_maxiters, "pooled_maxiters"))
    (shrinkage === nothing || shrinkage isa Shrink) ||
        throw(ArgumentError("shrinkage must be a Shrink(λ; extra) or nothing, got $(repr(shrinkage))"))
    (guard === nothing || guard isa TailGuard) ||
        throw(ArgumentError("guard must be a TailGuard(…) or nothing, got $(repr(guard))"))
    tolerance_scale in (:sum, :mean) ||
        throw(ArgumentError("tolerance_scale must be :sum or :mean, got $(repr(tolerance_scale))"))
    solve_kwargs isa NamedTuple || throw(ArgumentError("solve_kwargs must be a NamedTuple, got $(repr(solve_kwargs))"))
    return MaximumLikelihood(init, solver, adtype, maxiters, pooled_maxiters, shrinkage, tolerance_scale, solve_kwargs,
        additional_loss, guard)
end

"""
    AR1Fit(; additional_loss = nothing)

The estimator of the seasonal AR(1) of a [`Variable`](@ref) by maximum likelihood given the regimes.
"""
struct AR1Fit{P}
    additional_loss::P
end
AR1Fit(; additional_loss = nothing) = AR1Fit(additional_loss)

# ---------------------------------------------------------------- penalties

is_penalized(x::NamedTuple) = any(is_penalized, values(x))
is_penalized(c::SWGC.Chain) = any(is_penalized, SWGC.stages(c))
is_penalized(e::Union{BaumWelch,OccurrenceFit,MixtureEM,AR1Fit}) = e.additional_loss !== nothing
is_penalized(e::SpatialEM) = e.additional_loss !== nothing || is_penalized(e.init)
is_penalized(e::MaximumLikelihood) =
    e.additional_loss !== nothing || _shrinks(e.shrinkage)
