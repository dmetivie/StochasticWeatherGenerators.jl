# The one file that calls SmoothPeriodicStatsModels: thin wrappers and ports of helpers that SPSM does not ship (D2).

import SmoothPeriodicStatsModels: curve

# the emission HMMs a regime source can carry
const _SPSMHMM = Union{SPSM.SmoothARPeriodicHMM,SPSM.SmoothARPeriodicHMMSpatial}

_trig(T::Integer, d::Integer) = SPSM.TrigBasis(T, d)
_indicator(split_by, levels) = SPSM.IndicatorBasis(split_by, levels)
const _Basis = SPSM.AbstractBasis                       # the abstract type of the bases of time-varying parameters
_onehot(z::AbstractVector{<:Integer}, K::Integer) = SPSM.OneHot(z, K)
_coef(m) = SPSM.coef(m)

# number of states of an emission HMM
_hmm_K(hmm) = size(SPSM.curve(hmm, :A), 1)

# keyword for `additional_loss`, passed to SPSM only when set (D30)
_aloss(f) = f === nothing ? (;) : (; additional_loss = f)

# ---------------------------------------------------------------- SliceEM

_default_init() = SPSM.SliceEM([-12, -7, 0, 6, 13], 1, 0.8)
_is_sliceem(x) = x isa SPSM.SliceEM
_sliceem_fields(s) = (window = collect(Int, s.window), n_random = s.n_random, dirichlet = s.dirichlet)
_make_sliceem(window, n_random, dirichlet) = SPSM.SliceEM(window, n_random, dirichlet)

# ---------------------------------------------------------------- additional_loss helpers

const LOSS_HELPERS = (:RidgePenalty, :DifferencePenalty, :CurvePenalty)

_helper_type(name::Symbol) = getfield(SPSM, name)

# name of the SPSM helper `f` is an instance of, or `nothing`
function _helper_name(f)
    for name in LOSS_HELPERS
        f isa _helper_type(name) && return name
    end
    return nothing
end

function _make_helper(name::Symbol, λ; order = 2, cyclic = true)
    T = _helper_type(name)
    name === :RidgePenalty && return T(λ)
    name === :DifferencePenalty && return T(λ; order, cyclic)
    return T(λ; order)
end

# the fields of a helper, for persistence and printing
function _helper_fields(f)
    name = _helper_name(f)
    name === :RidgePenalty && return (additional_loss = "RidgePenalty", λ = f.λ)
    name === :DifferencePenalty &&
        return (additional_loss = "DifferencePenalty", λ = f.λ, order = f.order, cyclic = f.cyclic)
    return (additional_loss = "CurvePenalty", λ = f.λ, order = f.order)
end

# constructor call that rebuilds helper `f`
function _helper_code(f)
    name = _helper_name(f)
    name === :RidgePenalty && return "RidgePenalty($(f.λ))"
    name === :DifferencePenalty && return "DifferencePenalty($(f.λ); order = $(f.order), cyclic = $(f.cyclic))"
    return "CurvePenalty($(f.λ); order = $(f.order))"
end

# ---------------------------------------------------------------- ports of SPSM 4.1 helpers

# `polynomial_trigo` (SPSM `utilities.jl`): trigonometric polynomial at `τ`, in fractions of a period
_polytrig(τ, β) = β[1] + sum(β[2l] * cos(2π * l * τ) + β[2l+1] * sin(2π * l * τ) for l in 1:((length(β) - 1) ÷ 2);
    init = zero(τ))

# `ρₜ` (SPSM `utilities.jl`): a seasonal parameter in (-1, 1)
_rho_t(τ, u) = 2 * logistic(_polytrig(τ, u)) - 1

# `_ar1_init` (legacy `fit_mle_AR.jl`): a starting point `(μ, ρ, σ)` read off the data, verbatim
function _ar1_init(y::AbstractVector, n2t::AbstractVector, 𝐃𝐞𝐠::Integer, T::Integer)
    length(y) < 2 && return (μ = 0.0, ρ = 0.0, σ = 1.0)
    sums, counts = Dict{eltype(n2t),Float64}(), Dict{eltype(n2t),Int}()
    for (yₙ, t) in zip(y, n2t)
        sums[t] = get(sums, t, 0.0) + yₙ
        counts[t] = get(counts, t, 0) + 1
    end
    a = [yₙ - sums[t] / counts[t] for (yₙ, t) in zip(y, n2t)]
    ρ = length(a) > 2 ? cor(view(a, 2:length(a)), view(a, 1:length(a)-1)) : 0.0
    ρ = isfinite(ρ) ? clamp(ρ, -0.9, 0.9) : 0.0   # NaN when every period index is seen once
    s = std(a) > 0 ? std(a) : std(y) > 0 ? std(y) : 1.0
    ts = collect(keys(counts))
    # the basis is `1, cos(2π t/T), sin(2π t/T), cos(4π t/T), ...`
    X = [j == 1 ? 1.0 : iseven(j) ? cos(2π * (j ÷ 2) * t / T) : sin(2π * (j ÷ 2) * t / T) for t in ts, j in 1:(2𝐃𝐞𝐠+1)]
    μ = X \ [(1 - ρ) * sums[t] / counts[t] for t in ts]
    return (μ = μ, ρ = ρ, σ = s * sqrt(1 - ρ^2))
end

# `mix_ini` (legacy `fit_mle_rain.jl`): the two-exponential seasonal mixture that starts the amount fits
function _mix_ini(T::Integer, season::Integer)
    mix0 = SPSM.SmoothSeasonalMixture(Exponential, 2, season, T;
        init = [zeros(2season + 1), [2.0; zeros(2season)]])
    SPSM.coef(mix0).α[:, 1] .= 0
    return mix0
end

# ---------------------------------------------------------------- emission HMMs

_new_hmm(K::Integer, D::Integer, T::Integer; memory::Integer, season) =
    SPSM.SmoothARPeriodicHMM(K, D, T; memory, season)
_hmm_build(a, θA, θB, T; basis_A = nothing, basis_B = nothing) = basis_A === nothing ?
    SPSM.SmoothARPeriodicHMM(a, θA, θB, T) : SPSM.SmoothARPeriodicHMM(a, θA, θB, T; basis_A, basis_B)
_is_trig_hmm(m) = m isa SPSM.SmoothARPeriodicHMM
_hmm_size(m) = size(m)                                  # (K, D, T, 2^memory)
_hmm_memory(m) = Int(round(log2(size(m)[4])))
_hmm_a(m) = copy(m.stored.a)
_hmm_coefs(m) = (A = Array{Float64}(_coef(m).A), B = Array{Float64}(_coef(m).B))
_hmm_degrees(m) = (A = (SPSM.nbasis(m.basis_A) - 1) ÷ 2, B = (SPSM.nbasis(m.basis_B) - 1) ÷ 2)
_trig_degree(b, T) = (d = (SPSM.nbasis(b) - 1) ÷ 2; b == _trig(T, d) ? d : nothing)   # `nothing` for another basis
_hmm_p(m) = SPSM.curve(m, :p)                           # K×D×H×T
_hmm_A(m) = SPSM.curve(m, :A)                           # K×K×T

_initialize(rng, m0, Y; n2t, past, method, robust, ref_station) =
    SPSM.initialize(rng, m0, Y; n2t, past, method, robust, ref_station)
_fit_hmm(start, Y; n2t, past, solver, maxiter, tol, robust, additional_loss = nothing) =
    SPSM.fit(SPSM.SeasonalFit, start, Y; n2t, past, solver, maxiter, tol, robust, _aloss(additional_loss)...)
_fit_hmm_given(m0, Y, z, K; n2t, past, solver, additional_loss = nothing) =
    SPSM.fit_mle(m0, Y, _onehot(z, K); n2t, past, fixed = (:A,), solver, _aloss(additional_loss)...)
_viterbi(m, Y, Y_past; n2t, rng = nothing) = rng === nothing || _is_trig_hmm(m) ?
    SPSM.viterbi(m, Y; n2t, past = (; Y = Y_past)) : SPSM.viterbi(m, Y; n2t, past = (; Y = Y_past), rng)
_loglikelihoods(m, Y, Y_past; n2t, rng = nothing) = rng === nothing || _is_trig_hmm(m) ?
    SPSM.loglikelihoods(m, Y, Y_past; n2t) : SPSM.loglikelihoods(m, Y, Y_past; n2t, rng)
# log(∑ exp(x))
function _logsumexp(x)
    m = maximum(x)
    isfinite(m) || return m
    return m + log(sum(v -> exp(v - m), x))
end

# the N×K posterior probabilities of the states of an HMM of initial law `a` and transitions `A` (K×K×T, the step
# n-1 → n by `A[:, :, n2t[n-1]]`), given the N×K emission log-likelihoods `LL`
function _posteriors(a::AbstractVector, A::AbstractArray{<:Real,3}, LL::AbstractMatrix, n2t::AbstractVector{<:Integer})
    N, K = size(LL)
    logA = log.(A)
    α = Matrix{Float64}(undef, N, K)
    α[1, :] = log.(a) .+ view(LL, 1, :)
    for n in 2:N, j in 1:K
        α[n, j] = _logsumexp(α[n-1, i] + logA[i, j, n2t[n-1]] for i in 1:K) + LL[n, j]
    end
    β = zeros(N, K)
    for n in N-1:-1:1, i in 1:K
        β[n, i] = _logsumexp(logA[i, j, n2t[n]] + LL[n+1, j] + β[n+1, j] for j in 1:K)
    end
    γ = α .+ β
    for n in 1:N
        c = _logsumexp(view(γ, n, :))
        γ[n, :] .= exp.(view(γ, n, :) .- c)
    end
    return γ
end

_complete_loglikelihood(m, Y, Y_past, z; n2t, rng = nothing) = rng === nothing ?
    SPSM.complete_loglikelihood(m, Y, Y_past, z; n2t) : SPSM.complete_loglikelihood(m, Y, Y_past, z; n2t, rng)
_rand_emissions(rng, m, z, n2t, Y_past) = SPSM.rand(rng, m, n2t; z, past = (; Y = Y_past)).Y

# ---------------------------------------------------------------- AR(1), distributions, mixtures

# `fit_mle` returns `(model, history)` in SPSM 4.2 and the model alone from 5.0
_first(x) = x isa Tuple ? first(x) : x
_ar1_spec(season::Integer, T::Integer) = SPSM.ar1_spec(season, T)
function _ar1_spec(season::NamedTuple, T::Integer)
    b = _bases(season, (:μ, :ρ, :σ), T)
    return SPSM.ParamSpec(μ = b.μ => SPSM.IdentityLink(), ρ = b.ρ => SPSM.IntervalLink(-1, 1), σ = b.σ => SPSM.LogLink())
end
_ar1_model(spec, T::Integer, K::Integer, init) = K == 1 ? SPSM.SmoothAR1(spec, T; init) : SPSM.SmoothAR1(spec, T; K, init)
_fit_ar1(m, y, z, K; n2t, past, solver, additional_loss = nothing) = _first(K == 1 ?
    SPSM.fit_mle(m, y; n2t, past, solver, _aloss(additional_loss)...) :
    SPSM.fit_mle(m, y, _onehot(z, K); n2t, past, solver, _aloss(additional_loss)...))
# K×T matrix of the curve of a parameter, also for a model of one state
_curve_kt(m, name::Symbol, K::Integer) = (c = SPSM.curve(m, name); c isa AbstractVector ? reshape(Array{Float64}(c), 1, :) : Array{Float64}(c))

_distribution_model(F, T::Integer, K::Integer, season) = SPSM.SmoothDistribution(F, T; K, season)
_fit_distribution(m, y, z, K; n2t, solver, additional_loss = nothing) =
    _first(SPSM.fit_mle(m, y, _onehot(z, K); n2t, solver, _aloss(additional_loss)...))

# `(model, history)`, whatever `fit_mle` returns
function _fit_mixture(mix0, y; n2t, maxiter, tol, robust, solver, additional_loss = nothing)
    f = SPSM.fit(SPSM.SeasonalFit, mix0, y; n2t, maxiter, tol, robust, display = :none, solver, _aloss(additional_loss)...)
    return f.model, f.history
end
_mixtures(mk) = SPSM.mixtures(mk)
_loglik_history(h) = SPSM.loglikelihood(h)
_converged(h) = h.converged
_iterations(h) = h.iterations

# heterogeneous mixture: one family per component with its own degree, and a scalar-like start
function _mixture_hetero(families, season::Integer, T::Integer)
    starts = Any[_family_start(D, c) for (c, D) in enumerate(families)]
    return SPSM.SmoothSeasonalMixture([D => season for D in families], T; dα = season, init = starts)
end
function _family_start(D::Type, c::Integer)
    s = exp(2 * (c - 1))
    D <: Exponential && return s
    D <: Union{Gamma,Weibull} && return (α = 1.0, θ = s)
    D <: LogNormal && return (μ = 2.0 * (c - 1), σ = 1.0)
    not_available("a Mixture start for $(nameof(D))")
end

_solve_unconstrained(ℓ, u0, data; solver) = SPSM.solve_unconstrained(ℓ, u0, data; solver)

# ---------------------------------------------------------------- spatial emission HMMs

_new_spatial_hmm(a, θA, θB, θR, T::Integer, h; QMC_m::Integer, basis_A, basis_B, basis_R) =
    SPSM.SmoothARPeriodicHMMSpatial(a, θA, θB, θR, T, h; QMC_m, basis_A, basis_B, basis_R)
_is_spatial_hmm(m) = m isa SPSM.SmoothARPeriodicHMMSpatial
# `rng` seeds the quasi-Monte-Carlo estimates of the E-steps, which makes the fit independent of the number of threads;
# `finish` is passed only when set
_fit_spatial_hmm(start, Y; n2t, past, solver, maxiter, tol, robust, tdist, QMC_E, maxiters_R, rng, additional_loss = nothing,
        finish = nothing) =
    SPSM.fit(SPSM.SeasonalFit, start, Y; n2t, past, solver, maxiter, tol, robust, tdist, QMC_E, maxiters_R, rng,
        _aloss(additional_loss)..., (finish === nothing ? (;) : (; finish))...)
_is_direct(f) = f isa SPSM.DirectLoglikelihood
# the trigonometric degree of the range curve of a spatial HMM
_hmm_degree_R(m) = (SPSM.nbasis(m.basis_R) - 1) ÷ 2
# the coefficients and the data of a spatial HMM: initial law, A, B, R, distances and quasi-Monte-Carlo budget
_spatial_parts(m) = (a = copy(m.stored.a), A = Array{Float64}(_coef(m).A), B = Array{Float64}(_coef(m).B),
    R = Array{Float64}(_coef(m).R), h = copy(m.stored.h), QMC_m = m.stored.QMC_m)
