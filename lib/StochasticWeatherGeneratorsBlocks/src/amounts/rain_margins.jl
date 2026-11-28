# Rain amounts on a wet day: the EGPD tail, the uniform-plus-tail margins and their fits.
#
# Mirrors david_proj/rain_margins.jl (HMM_Spatial_codepaper 1f782e0 + working tree, snapshot sha256 dc1466aa…): names and
# signatures kept, each written with the generic pieces.

const TBETA_SUPPORT = (1 / 32, 1 / 2)

"""
    EGPD(κ, σ, ξ)

Extended generalized Pareto law with a truncated-beta carrier, `F(y) = H(G(y))`.

`G` is the cdf of `GeneralizedPareto(0, σ, ξ)` and `H` that of `Beta(κ, κ)` truncated to `[1/32, 1/2]` and rescaled to
`[0, 1]`.
"""
struct EGPD{H<:ContinuousUnivariateDistribution,G<:GeneralizedPareto} <: ContinuousUnivariateDistribution
    carrier::H
    gpd::G
end

function EGPD(κ::Real, σ::Real, ξ::Real)
    l, u = TBETA_SUPPORT
    return EGPD((truncated(Beta(κ, κ), l, u) - l) / (u - l), GeneralizedPareto(zero(σ), σ, ξ))
end

Distributions.cdf(d::EGPD, y::Real) = cdf(d.carrier, cdf(d.gpd, y))
Distributions.logpdf(d::EGPD, y::Real) = logpdf(d.carrier, cdf(d.gpd, y)) + logpdf(d.gpd, y)
Distributions.quantile(d::EGPD, q::Real) = quantile(d.gpd, quantile(d.carrier, q))
Distributions.minimum(::EGPD) = 0.0
Distributions.maximum(::EGPD) = Inf
Distributions.insupport(::EGPD, y::Real) = y >= 0
Base.rand(rng::AbstractRNG, d::EGPD) = quantile(d, rand(rng))
Distributions.params(d::EGPD) = (d.carrier.ρ.untruncated.α, scale(d.gpd), shape(d.gpd))

# the parameters of the EGPD of a seasonal fit: κ and σ on the log scale, ξ on the logit scale
SPSM.seasonal_family(::Type{EGPD}, basis) = SPSM.TimeVaryingFamily(EGPD,
    SPSM.ParamSpec(κ = basis => SPSM.LogLink(), σ = basis => SPSM.LogLink(), ξ = basis => SPSM.LogitLink()))
