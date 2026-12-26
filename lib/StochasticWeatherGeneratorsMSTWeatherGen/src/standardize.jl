# The standardization of an Empirical variable: a smooth daily mean and standard deviation per site, fitted by a
# seasonal Normal on all the days, whatever their label.

"""
    Standardization

The smooth daily mean `μ[t, s]` and standard deviation `σ[t, s]` of a variable at period index `t` and site `s`, with
the seasonal Normal `models` fitted at each site.
"""
struct Standardization{M}
    μ::Matrix{Float64}
    σ::Matrix{Float64}
    models::Vector{M}
end

"""
    fit_standardization(Y, n2t, season; solver = nothing) -> Standardization

Fit by maximum likelihood a SmoothPeriodicStatsModels `SmoothDistribution(Normal, 366; season)` to the values of each
row (site) of the D×N matrix `Y`, at the period indices `n2t`.
"""
function fit_standardization(Y::AbstractMatrix, n2t::AbstractVector{<:Integer}, season; solver = nothing)
    solver = _solver(solver)
    b = season_basis(season)
    z = ones(Int, size(Y, 2))
    models = map(axes(Y, 1)) do s
        y = Vector{Float64}(Y[s, :])
        m0 = _with_starts(SPSM.SmoothDistribution(Normal, _PERIOD; season = b), Normal, y, z, 1)
        _model(SPSM.fit_mle(m0, y; n2t, solver))
    end
    μ = reduce(hcat, [_curve(m, :μ, 1) for m in models])
    σ = reduce(hcat, [_curve(m, :σ, 1) for m in models])
    return Standardization(μ, σ, models)
end

@inline _scaled(::Nothing, y, t, s) = y
@inline _scaled(S::Standardization, y, t, s) = (y - S.μ[t, s]) / S.σ[t, s]
@inline _unscaled(::Nothing, x, t, s) = x
@inline _unscaled(S::Standardization, x, t, s) = S.μ[t, s] + S.σ[t, s] * x

# the standardized values of Y
_standardized(S::Standardization, Y::AbstractMatrix, n2t) =
    [_scaled(S, Float64(Y[s, n]), n2t[n], s) for s in axes(Y, 1), n in axes(Y, 2)]

# ---------------------------------------------------------------- SmoothPeriodicStatsModels helpers

# `fit_mle` returns `(model, history)` in SmoothPeriodicStatsModels 4.2 for some models and the model from 5.0
_model(x) = x isa Tuple ? first(x) : x

# the curve of parameter `name` of a seasonal distribution, as a K×366 matrix (a vector when `state` is given)
function _curve(m, name::Symbol, state::Integer)
    c = SPSM.curve(m, name)
    return c isa AbstractVector ? Vector{Float64}(c) : Vector{Float64}(c[state, :])
end

# the maximum-likelihood parameters of the family F on y, or nothing
function _mle_params(F, y)
    length(y) >= 2 || return nothing
    θ = try
        Distributions.params(Distributions.fit_mle(F, y))
    catch
        return nothing
    end
    return all(x -> x isa Real && isfinite(x), θ) ? θ : nothing
end

# the seasonal distribution `m0` started at the constant curves of the maximum-likelihood fit of each state's values
# (the fit of the values `all` for a state with fewer than two); the zero start when neither is available
function _with_starts(m0, F, y, z, K; all = y)
    spec = m0.family.spec
    all_θ = _mle_params(F, all)
    starts = map(1:K) do k
        θ = something(_mle_params(F, y[z .== k]), all_θ, Some(nothing))
        θ === nothing ? zeros(SPSM.ncoef(spec)) : _constant_coefs(spec, θ)
    end
    return SPSM.SmoothDistribution(m0.family, m0.nT; K, init = starts)
end

# the coefficients that make each parameter of `spec` the constant θ[j] (a least-squares fit for a basis without a
# constant), 0 for a value outside the link's domain
function _constant_coefs(spec, θ)
    return reduce(vcat, map(1:length(θ)) do j
        B = SPSM.design_matrix(spec.bases[j], 1:_PERIOD)
        η = SPSM.TimeVaryingParameters.invert_link(spec.links[j], float(θ[j]))
        B \ fill(isfinite(η) ? η : 0.0, size(B, 1))
    end)
end
