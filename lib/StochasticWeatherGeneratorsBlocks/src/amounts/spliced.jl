# Spliced: the amount part of a Rain block, a body on `[a, at]` with a seasonal probability and a seasonal tail above `at`.

"""
    SplicedDistribution(p, body, tail, at)

The law of a wet-day amount: `body` (on `[minimum(body), at]`) with probability `p`, `at + tail` otherwise.
"""
struct SplicedDistribution{P<:Real,B,T} <: ContinuousUnivariateDistribution
    p::P
    body::B
    tail::T
    at::Float64
end

_body_cdf(b::Uniform, r) = clamp((r - b.a) / (b.b - b.a), 0, 1)
_body_cdf(b, r) = cdf(b, r)
_body_quantile(b::Uniform, q, p) = b.a + (b.b - b.a) * q / p
_body_quantile(b, q, p) = quantile(b, q / p)

Distributions.cdf(d::SplicedDistribution, r::Real) =
    r <= d.at ? d.p * _body_cdf(d.body, r) : d.p + (1 - d.p) * cdf(d.tail, r - d.at)
Distributions.quantile(d::SplicedDistribution, q::Real) =
    q <= d.p ? _body_quantile(d.body, q, d.p) : d.at + quantile(d.tail, (q - d.p) / (1 - d.p))
Distributions.logpdf(d::SplicedDistribution, r::Real) =
    r <= d.at ? log(d.p) + logpdf(d.body, r) : log1p(-d.p) + logpdf(d.tail, r - d.at)
Distributions.minimum(d::SplicedDistribution) = minimum(d.body)
Distributions.maximum(d::SplicedDistribution) = d.at + maximum(d.tail)
Base.rand(rng::AbstractRNG, d::SplicedDistribution) = quantile(d, rand(rng))

"""
    Spliced(body, tail; at, weight = nothing)

The amount part of a [`Rain`](@ref): a wet-day amount lies in `body`, a distribution on `[a, at]`, with the seasonal
probability `weight`, and above `at` it follows `tail`, a [`Seasonal`](@ref) law of the excess over `at`.

`tail` can be a distribution family, as in `Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)`. `weight = nothing` is a
[`SeasonalProbability`](@ref) of the degree of the tail.
"""
struct Spliced{B,T,W} <: AbstractPart
    body::B
    tail::T
    at::Float64
    weight::W
end

function Spliced(body::ContinuousUnivariateDistribution, tail; at::Real, weight = nothing)
    tail isa Type{<:Distribution} && (tail = Seasonal(tail))
    tail isa Seasonal || throw(ArgumentError(
        "tail must be a distribution family or a Seasonal(…), got $(repr(tail))"))
    weight === nothing && (weight = SeasonalProbability(season = tail.season isa Int ? tail.season : 1))
    weight isa SeasonalProbability || throw(ArgumentError(
        "weight must be a SeasonalProbability(…) or nothing, got $(repr(weight))"))
    (isfinite(at) && at > 0) || throw(ArgumentError("at must be positive, got $at"))
    minimum(body) >= 0 || throw(ArgumentError("the body must lie on positive amounts, but its minimum is $(minimum(body))"))
    maximum(body) == at || throw(ArgumentError("the body must end at `at` = $at, but its maximum is $(maximum(body))"))
    return Spliced(body, tail, Float64(at), weight)
end

has_additional_loss(m::Spliced) = has_additional_loss(m.tail)

"""
    SplicedParams

The fitted amounts of a [`Spliced`](@ref) part: coefficients of the probability `weight` (K×D×nw) and of the `tailcoef`
(K×D×ntail), the `tails` models, the pooled starts, the cached probabilities `p` and laws (K×T×D), and the `fallback`
cells that copy their station's fit.
"""
struct SplicedParams{M,L}
    weight::Array{Float64,3}
    tails::Matrix{M}
    tailcoef::Array{Float64,3}
    pooled::Union{Nothing,Matrix{Float64}}
    p::Array{Float64,3}
    laws::Array{L,3}
    fallback::Vector{Tuple{Int,Int}}
end

_fit_amounts(m::Spliced, ctx::FitContext, RR::Matrix{Float64}, F::AbstractUnitRange) =
    _not_implemented("Spliced amounts", "C2")
