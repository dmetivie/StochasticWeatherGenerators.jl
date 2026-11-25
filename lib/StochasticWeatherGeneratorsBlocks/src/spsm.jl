# The one file that calls SmoothPeriodicStatsModels: thin wrappers and ports of helpers that SPSM 4.2 does not ship (D2).

import SmoothPeriodicStatsModels: curve

# the emission HMMs a regime source can carry
const _SPSMHMM = Union{SPSM.SmoothARPeriodicHMM,SPSM.SmoothARPeriodicHMMSpatial}

_trig(T::Integer, d::Integer) = SPSM.TrigBasis(T, d)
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

_helper_type(name::Symbol) = isdefined(SPSM, name) ? getfield(SPSM, name) : nothing

# name of the SPSM helper `f` is an instance of, or `nothing`
function _helper_name(f)
    for name in LOSS_HELPERS
        T = _helper_type(name)
        T !== nothing && f isa T && return name
    end
    return nothing
end

function _make_helper(name::Symbol, λ; order = 2, cyclic = true)
    T = _helper_type(name)
    T === nothing && throw(ArgumentError("this SmoothPeriodicStatsModels has no $name"))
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
