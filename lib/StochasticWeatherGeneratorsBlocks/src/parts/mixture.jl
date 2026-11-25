# Mixture: the amount part of a Rain block, a seasonal mixture of positive distributions per regime.

# families with a defined starting point
const MIXTURE_FAMILIES = (Exponential, Gamma, Weibull, LogNormal)

"""
    Mixture(D::Type{<:Distribution}, n; season = 1, em = (...), additional_loss = nothing)
    Mixture(Ds::Type{<:Distribution}...; season = 1, em = (...), additional_loss = nothing)

The amount part of a [`Rain`](@ref): a mixture of `n` components of family `D`, or one component per family of `Ds`,
with seasonal weights and parameters of degree `season`, fitted by EM.
"""
struct Mixture{F<:Tuple,E,P} <: AbstractPart
    families::F
    season::Int
    em::E
    additional_loss::P
end

const _MIXTURE_EM = (maxiter = 5000, tol = 2e-4, robust = true)

function Mixture(D::Type{<:Distribution}, n::Integer; kw...)
    n >= 1 || throw(ArgumentError("the number of components must be at least 1, got $n"))
    return Mixture(ntuple(_ -> D, n)...; kw...)
end

function Mixture(Ds::Type{<:Distribution}...; season = 1, em = _MIXTURE_EM, additional_loss = nothing)
    isempty(Ds) && throw(ArgumentError("a Mixture needs at least one component family"))
    for D in Ds
        any(F -> D <: F, MIXTURE_FAMILIES) ||
            not_available("Mixture with the family $(nameof(D)) (available: Exponential, Gamma, Weibull, LogNormal)")
    end
    return Mixture(Ds, _check_season(season, "Mixture"), _check_em(em, _MIXTURE_EM), additional_loss)
end

has_additional_loss(m::Mixture) = m.additional_loss !== nothing

# quantile of an amount law at probability `u`, with `u` kept inside (0, 1)
_quantile(d::UnivariateDistribution, u::Real) = quantile(d, clamp(u, nextfloat(0.0), prevfloat(1.0)))
