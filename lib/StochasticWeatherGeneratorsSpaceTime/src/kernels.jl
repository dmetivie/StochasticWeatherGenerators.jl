# Port of `norm_cdf_2d_vfast` from SmoothPeriodicStatsModels (`src/HHMM_Bernoulli_spatial/fast_bivariate_cdf.jl`, 4.2),
# itself converted from https://github.com/david-cortes/approxcdf (`src/other.cpp`). The function body is verbatim;
# SPSM does not make it public, so it is copied here and a test checks that it agrees with SPSM's bit for bit.

const c₁ = -1.0950081470333
const c₂ = -0.75651138383854

"""
    norm_cdf_2d_vfast(x₁, x₂, ρ)

Approximate the bivariate normal cdf with zero means, unit variances and correlation `ρ` at `(x₁, x₂)`.

Tsay and Ke (2021), "A simple approximation for the bivariate normal integral", Communications in Statistics -
Simulation and Computation.
"""
function norm_cdf_2d_vfast(x₁, x₂, ρ)
    if abs(ρ) ≤ eps(ρ)
        return cdf(Normal(), x₁) * cdf(Normal(), x₂)
    end

    denom = sqrt(1 - ρ^2)
    a = -ρ / denom
    b = x₁ / denom
    aq_plus_b = a * x₂ + b

    sqrt2 = sqrt(2)
    sqrt2b = sqrt2 * b
    sqrt2x₂ = sqrt2 * x₂
    a² = a^2
    a²c₂ = a² * c₂
    sqrt_recpr_a²c₂ = sqrt(1 - a²c₂)
    temp = 1 / (4 * sqrt_recpr_a²c₂)

    if a > 0
        if aq_plus_b ≥ 0
            a²c₁ = a² * c₁
            twicea_sqrt_recpr_a²c₂ = 2a * sqrt_recpr_a²c₂
            t₁ = a²c₁ * c₁ + 2b^2 * c₂
            t₂ = 2sqrt2b * c₁
            t₃ = 4 - 4a²c₂

            return 0.5 * (erf(x₂ / sqrt2) + erf(b / (sqrt2 * a))) +
                   temp * exp((t₁ - t₂) / t₃) *
                   (1 - erf((sqrt2b - a²c₁) / twicea_sqrt_recpr_a²c₂)) -
                   temp * exp((t₁ + t₂) / t₃) *
                   (erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * c₂ - a * c₁) / (2 * sqrt_recpr_a²c₂)) +
                    erf((a²c₁ + sqrt2b) / twicea_sqrt_recpr_a²c₂))
        else
            a_c₁ = a * c₁
            return temp * exp((a_c₁^2 - 2sqrt2b * c₁ + 2b^2 * c₂) / (4 * (1 - a²c₂))) *
                   (1 + erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * c₂ + a_c₁) / (2 * sqrt_recpr_a²c₂)))
        end
    else
        if aq_plus_b ≥ 0
            a_c₁ = a * c₁
            return 0.5 + 0.5 * erf(x₂ / sqrt2) -
                   temp * exp((a_c₁^2 + 2sqrt2b * c₁ + 2b^2 * c₂) / (4 * (1 - a²c₂))) *
                   (1 + erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * c₂ - a_c₁) / (2 * sqrt_recpr_a²c₂)))
        else
            sqrt2a = sqrt2 * a
            a_c₁ = a * c₁
            t₁ = a_c₁^2 + 2b^2 * c₂
            t₂ = 2sqrt2b * c₁
            t₃ = 4 * (1 - a²c₂)

            return 0.5 - 0.5 * erf(b / sqrt2a) -
                   temp * exp((t₁ + t₂) / t₃) * (1 - erf((sqrt2b + a * a_c₁) / (2a * sqrt_recpr_a²c₂))) +
                   temp * exp((t₁ - t₂) / t₃) *
                   (erf((sqrt2x₂ - sqrt2x₂ * a²c₂ - sqrt2b * a * c₂ + a_c₁) / (2 * sqrt_recpr_a²c₂)) +
                    erf((sqrt2b - a * a_c₁) / (2a * sqrt_recpr_a²c₂)))
        end
    end
end

# Genz's `bvnu` (Genz 2004, the Fortran of TVPACK and the MATLAB `bvnl`): the Drezner-Wesolowsky integral by Gauss-Legendre
# quadrature, and a transformed integral for |ρ| ≥ 0.925. The work that depends on ρ alone is in `_genz_constants`.

# The Gauss-Legendre rules of `bvnu`, with 6, 12 and 20 points: the nodes 1 ∓ xᵢ on [0, 2] and their weights, padded with
# zeros to 20.
const _GENZ_RULES = let
    x = ((0.9324695142031522, 0.6612093864662647, 0.2386191860831970),
        (0.9815606342467191, 0.9041172563704750, 0.7699026741943050, 0.5873179542866171, 0.3678314989981802,
            0.1252334085114692),
        (0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188, 0.7463319064601508,
            0.6360536807265150, 0.5108670019508271, 0.3737060887154196, 0.2277858511416451, 0.07652652113349733))
    w = ((0.1713244923791705, 0.3607615730481384, 0.4679139345726904),
        (0.04717533638651177, 0.1069393259953183, 0.1600783285433464, 0.2031674267230659, 0.2334925365383547,
            0.2491470458134029),
        (0.01761400713915212, 0.04060142980038694, 0.06267204833410906, 0.08327674157670475, 0.1019301198172404,
            0.1181945319615184, 0.1316886384491766, 0.1420961093183821, 0.1491729864726037, 0.1527533871307259))
    node(g, j) = j > 2length(x[g]) ? 0.0 : isodd(j) ? 1 - x[g][(j+1)÷2] : 1 + x[g][j÷2]
    weight(g, j) = j > 2length(x[g]) ? 0.0 : w[g][(j+1)÷2]
    (n=map(xg -> 2length(xg), x), t=ntuple(g -> ntuple(j -> node(g, j), 20), 3),
        w=ntuple(g -> ntuple(j -> weight(g, j), 20), 3))
end

# The constants of Genz's Φ₂ at the correlation ρ: the rule (1, 2, 3 for 6, 12, 20 points), whether |ρ| ≥ 0.925 (`high`)
# and ρ < 0; below 0.925, `s = asin(ρ) / 4π`, `u` the sines sin θⱼ of the nodes and `v = 1 / cos² θⱼ`; above,
# `s = 1 - ρ²`, `a = √s`, `u` the nodes xⱼ = (a tⱼ / 2)² and `v = √(1 - xⱼ)`.
struct GenzConstants{T}
    rule::Int
    high::Bool
    negative::Bool
    s::T
    a::T
    u::NTuple{20,T}
    v::NTuple{20,T}
end

function _genz_constants(ρ)
    -1 <= ρ <= 1 || isnan(ρ) || throw(DomainError(ρ, "the correlation must lie in [-1, 1]"))
    r = abs(ρ)
    rule = r < 0.3 ? 1 : r < 0.75 ? 2 : 3
    n, t = _GENZ_RULES.n[rule], _GENZ_RULES.t[rule]
    if r < 0.925
        asr = asin(ρ) / 2
        sn = ntuple(j -> j <= n ? sin(asr * t[j]) : zero(asr), Val(20))
        return GenzConstants(rule, false, ρ < 0, asr / 2π, zero(asr), sn, map(x -> inv(1 - x^2), sn))
    end
    s = (1 - ρ) * (1 + ρ)
    a = sqrt(s)
    xs = map(tⱼ -> (a * tⱼ / 2)^2, t)
    return GenzConstants(rule, true, ρ < 0, s, a, xs, map(x -> sqrt(1 - x), xs))
end

# Φ₂(c₁, c₂; ρ) from `P = _genz_constants(ρ)` and the margins `Φcᵢ = Φ(cᵢ)`, for finite c₁, c₂; symmetric in (c₁, c₂) bit for
# bit. It is `bvnu(-c₁, -c₂, ρ)`, with the `h = -c₁`, `k = ∓c₂` of `bvnu` written in c₁, c₂.
@inline function _norm_cdf_2d_genz(c₁, c₂, Φc₁, Φc₂, P::GenzConstants)
    n, w = _GENZ_RULES.n[P.rule], _GENZ_RULES.w[P.rule]
    if !P.high
        hk = c₁ * c₂
        hs = (c₁ * c₁ + c₂ * c₂) / 2
        acc = zero(P.s * hk)
        for j in 1:n
            acc += w[j] * exp((P.u[j] * hk - hs) * P.v[j])
        end
        p = acc * P.s + Φc₁ * Φc₂
        return clamp(p, zero(p), one(p))
    end
    isnan(P.a) && return P.a + zero(c₁ * c₂)
    δ = P.negative ? c₁ + c₂ : c₁ - c₂
    hk = P.negative ? -(c₁ * c₂) : c₁ * c₂
    bvn = zero(P.a * hk)
    if P.s != 0
        as, a = P.s, P.a
        bs = δ * δ
        c = (4 - hk) / 8
        d = (12 - hk) / 16
        asr = -(bs / as + hk) / 2
        if asr > -100
            bvn = a * exp(asr) * (1 - c * (bs - as) * (1 - d * bs / 5) / 3 + c * d * as * as / 5)
        end
        if hk > -100
            # |δ|, with the branch of `Φlo` and of `c₁ + c₂ <= 0` below at δ = 0, so that the kinks cancel in the derivatives
            b = δ <= 0 ? -δ : δ
            bvn -= exp(-hk / 2) * sqrt(2π) * cdf(Normal(), -b / a) * b * (1 - c * bs * (1 - d * bs / 5) / 3)
        end
        acc = zero(bvn)
        for j in 1:n
            xs, rs = P.u[j], P.v[j]
            asr = -(bs / xs + hk) / 2
            if asr > -100
                acc += w[j] * exp(asr) * (exp(-hk * xs / (2 * (1 + rs)^2)) / rs - (1 + c * xs * (1 + d * xs)))
            end
        end
        bvn = -(bvn + a / 2 * acc) / 2π
    end
    Φlo = c₁ <= c₂ ? Φc₁ : Φc₂
    p = !P.negative ? bvn + Φlo : c₁ + c₂ <= 0 ? -bvn : Φlo - cdf(Normal(), -max(c₁, c₂)) - bvn
    return clamp(p, zero(p), one(p))
end

"""
    norm_cdf_2d_genz(x₁, x₂, ρ)

Compute the bivariate normal cdf with zero means, unit variances and correlation `ρ` at `(x₁, x₂)`, to double precision.

Genz (2004), "Numerical computation of rectangular bivariate and trivariate normal and t probabilities", Statistics and
Computing 14:251–260: the Drezner-Wesolowsky integral by Gauss-Legendre quadrature with 6, 12 or 20 points, and a
transformed integral for |ρ| ≥ 0.925.
"""
function norm_cdf_2d_genz(x₁, x₂, ρ)
    P = _genz_constants(ρ)
    z = zero(x₁ * x₂ * ρ)
    (isnan(x₁) || isnan(x₂)) && return z + NaN
    (x₁ == -Inf || x₂ == -Inf) && return z
    x₁ == Inf && return z + cdf(Normal(), x₂)
    x₂ == Inf && return z + cdf(Normal(), x₁)
    return _norm_cdf_2d_genz(x₁, x₂, cdf(Normal(), x₁), cdf(Normal(), x₂), P)
end

# The constants of the bivariate normal cdf `bivariate_cdf` of a pair as a function of its correlation: those of Tsay and Ke
# (`_bivariate_cdf_constants`) or of Genz (`_genz_constants`).
function _cdf_constants(bivariate_cdf)
    bivariate_cdf === :tsay_ke && return _bivariate_cdf_constants
    bivariate_cdf === :genz && return _genz_constants
    throw(ArgumentError("bivariate_cdf must be :tsay_ke or :genz, got $(repr(bivariate_cdf))"))
end
