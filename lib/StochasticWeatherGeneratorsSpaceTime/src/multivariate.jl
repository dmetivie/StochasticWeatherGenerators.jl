# The multivariate Gneiting-Matérn space-time covariance of MSTWeatherGen (Obakrim, Benoit, Allard et al. 2025, R package
# `MSTWeatherGen`, `R/Covariance_and_loglikelihood.R`), parametrized so that each variable has unit variance.
#
# An item is a (variable, site) pair, at row `(v - 1) * D + s` of the (pD)×(pD) lag covariances (variable-major).

const _TEMPORAL_NAMES = (:a₁, :α₁, :a₂, :α₂, :β, :d₁, :ε₁, :d₂, :ε₂, :δ, :g₁, :λ₁, :g₂, :λ₂, :μ)
const _VARIABLE_NAMES = (:c, :ν, :A, :B, :C, :w)

"""
    MultivariateGneitingMatern(a₁, α₁, a₂, α₂, β, d₁, ε₁, d₂, ε₂, δ, g₁, λ₁, g₂, λ₂, μ, c, ν, A, B, C, w, R¹, R²)
    MultivariateGneitingMatern(θ::NamedTuple)

Space-time cross-covariance of `p` variables with unit variances: a temporal term plus a Gneiting-Matérn term.

Between variables `i` and `j` at distance `h` (km) and lag `u` (days):

    C_ij(h, u) = √(w_i w_j) R¹_ij T_ij(u) + √((1 - w_i)(1 - w_j)) R²_ij S_ij(h, u)
    T_ij(u)    = √((1 - C_i²)(1 - C_j²)) / τ_ij(u)
    S_ij(h, u) = n_ij M_ν_ij(h / (c_ij √η_ij(u))) / (η_ij(u) κ_ij(u))
    η_ij(u)    = ψ(u; a₁, α₁)^β - A_i A_j ψ(u; a₂, α₂)^-β
    κ_ij(u)    = ψ(u; d₁, ε₁)^δ - B_i B_j ψ(u; d₂, ε₂)^-δ
    τ_ij(u)    = ψ(u; g₁, λ₁)^μ - C_i C_j ψ(u; g₂, λ₂)^-μ
    ψ(u; r, α) = 1 + (|u| / r)^2α

with `M_ν` the Matérn correlation, `ν_ij = (ν_i + ν_j) / 2`, `c_ij = ((c_i⁻² + c_j⁻²) / 2)^-1/2` and
`n_ij = c_ij^2ν_ij / (c_i^ν_i c_j^ν_j) Γ(ν_ij) / √(Γ(ν_i) Γ(ν_j)) √((1 - A_i²)(1 - A_j²)) √((1 - B_i²)(1 - B_j²))`, so that
`C_ii(0, 0) = 1`. The 15 temporal parameters are shared; `c` (km), `ν`, `A`, `B`, `C` and `w` have one value per
variable, and `R¹`, `R²` are `p × p` correlation matrices. The parameter space is: ranges `a₁, a₂, d₁, d₂, g₁, g₂` (days)
and `c`, `ν` positive; `α₁, α₂, ε₁, ε₂, λ₁, λ₂, β, δ, μ` in `(0, 1]`; `A, B, C` in `[0, 1)`; `w` in `[0, 1]`.

The names of the R code (`Gneiting`, `param`):

| here | R | here | R | here | R |
|:-----|:--|:-----|:--|:-----|:--|
| `a₁`, `α₁` | `1/a1`, `b1` | `d₁`, `ε₁` | `1/d1`, `e1` | `g₁`, `λ₁` | `1/g1`, `l1` |
| `a₂`, `α₂` | `1/a2`, `b2` | `d₂`, `ε₂` | `1/d2`, `e2` | `g₂`, `λ₂` | `1/g2`, `l2` |
| `β` | `c` | `δ` | `f` | `μ` | `m` |
| `A_i`, `B_i`, `C_i` | `Ai`, `Bi`, `Ci` | `c_i`, `ν_i` | `1/aii`, `nuii` | | |
| `√(w_i w_j) R¹_ij √((1 - C_i²)(1 - C_j²))` | `beta1ij` | `√((1 - w_i)(1 - w_j)) R²_ij` | `rho2ij` | | |

`MultivariateGneitingMatern(θ)` builds it from the named values of [`default_start`](@ref), where `R¹` and `R²` are given
by their canonical partial correlations `π¹_k_j`, `π²_k_j` (C-vine); `params(m)` is the inverse.
"""
struct MultivariateGneitingMatern{T<:Real} <: Blocks.AbstractStructure
    a₁::T
    α₁::T
    a₂::T
    α₂::T
    β::T
    d₁::T
    ε₁::T
    d₂::T
    ε₂::T
    δ::T
    g₁::T
    λ₁::T
    g₂::T
    λ₂::T
    μ::T
    c::Vector{T}
    ν::Vector{T}
    A::Vector{T}
    B::Vector{T}
    C::Vector{T}
    w::Vector{T}
    R¹::Matrix{T}
    R²::Matrix{T}

    function MultivariateGneitingMatern{T}(a₁, α₁, a₂, α₂, β, d₁, ε₁, d₂, ε₂, δ, g₁, λ₁, g₂, λ₂, μ, c, ν, A, B, C, w, R¹,
        R²) where {T<:Real}
        p = length(c)
        p ≥ 1 || throw(ArgumentError("a MultivariateGneitingMatern needs at least one variable"))
        all(x -> length(x) == p, (ν, A, B, C, w)) || throw(ArgumentError(
            "c, ν, A, B, C and w must have one value per variable, got lengths $(map(length, (c, ν, A, B, C, w)))"))
        size(R¹) == size(R²) == (p, p) ||
            throw(ArgumentError("R¹ and R² must be $p×$p, got $(size(R¹)) and $(size(R²))"))
        return new{T}(a₁, α₁, a₂, α₂, β, d₁, ε₁, d₂, ε₂, δ, g₁, λ₁, g₂, λ₂, μ, c, ν, A, B, C, w, R¹, R²)
    end
end

function MultivariateGneitingMatern(a₁::Real, α₁::Real, a₂::Real, α₂::Real, β::Real, d₁::Real, ε₁::Real, d₂::Real, ε₂::Real,
    δ::Real, g₁::Real, λ₁::Real, g₂::Real, λ₂::Real, μ::Real, c::AbstractVector, ν::AbstractVector, A::AbstractVector,
    B::AbstractVector, C::AbstractVector, w::AbstractVector, R¹::AbstractMatrix, R²::AbstractMatrix)
    T = float(promote_type(map(typeof, (a₁, α₁, a₂, α₂, β, d₁, ε₁, d₂, ε₂, δ, g₁, λ₁, g₂, λ₂, μ))...,
        map(eltype, (c, ν, A, B, C, w, R¹, R²))...))
    return MultivariateGneitingMatern{T}(a₁, α₁, a₂, α₂, β, d₁, ε₁, d₂, ε₂, δ, g₁, λ₁, g₂, λ₂, μ, c, ν, A, B, C, w, R¹, R²)
end

"""
    nvariables(structure)

Return the number of variables of a space-time covariance `structure`.
"""
nvariables(m::MultivariateGneitingMatern) = length(m.c)
nvariables(::GneitingMatern) = 1

# the index of the canonical partial correlation of the variables `k < j` among `p`: (1, 2), (1, 3), …, (1, p), (2, 3), …
_cpc_index(k, j, p) = (k - 1) * (2p - k) ÷ 2 + (j - k)

# the names of the parameters of `p` variables, in the order of `default_start`
function _mgm_names(p::Integer)
    variable = (Symbol(n, "_", i) for n in _VARIABLE_NAMES for i in 1:p)
    cpc(r) = (Symbol(r, "_", k, "_", j) for k in 1:p for j in k+1:p)
    return (_TEMPORAL_NAMES..., variable..., cpc("π¹")..., cpc("π²")...)
end

"""
    default_start(::Type{MultivariateGneitingMatern}, p)
    default_start(::Type{GneitingMatern})

Return the default starting values of the parameters of a covariance structure, as a NamedTuple.

For `MultivariateGneitingMatern` with `p` variables, the names are the 15 temporal parameters `a₁, α₁, …, μ`, then
`c_i, ν_i, A_i, B_i, C_i, w_i` for each variable `i`, then the canonical partial correlations `π¹_k_j` and `π²_k_j` of `R¹`
and `R²` for `k < j`. The values are the R code's starts: ranges of 1 day, exponents and `A, B, C` of 0.1, `c = 1` km and
`ν = 1`; and `w = 0.1` and partial correlations 0. For `GneitingMatern` they are `(c, a, α, β, δ, ν)`, the codepaper's.
"""
function default_start(::Type{MultivariateGneitingMatern}, p::Integer)
    SWGC.check_count(p, "p", 1)
    temporal = (a₁=1.0, α₁=0.1, a₂=1.0, α₂=0.1, β=0.1, d₁=1.0, ε₁=0.1, d₂=1.0, ε₂=0.1, δ=0.1, g₁=1.0, λ₁=0.1, g₂=1.0,
        λ₂=0.1, μ=0.1)
    variable = (c=1.0, ν=1.0, A=0.1, B=0.1, C=0.1, w=0.1)
    values = (Tuple(temporal)..., (variable[n] for n in _VARIABLE_NAMES for _ in 1:p)..., zeros(p * (p - 1))...)
    return NamedTuple{_mgm_names(p)}(values)
end
default_start(::Type{GneitingMatern}) = NamedTuple{(:c, :a, :α, :β, :δ, :ν)}(Tuple(COV_START))

"""
    default_bounds(::Type{MultivariateGneitingMatern}, p)
    default_bounds(::Type{GneitingMatern})

Return the bounds `(lower, upper)` of each parameter of a covariance structure, as a NamedTuple with the names of
[`default_start`](@ref).

For `MultivariateGneitingMatern` they are the parameter space: `(0, Inf)` for the ranges and `ν`, `(0, 1)` for the
exponents, `A`, `B`, `C` and `w`, and `(-1, 1)` for the partial correlations. For `GneitingMatern` they are the codepaper's.
"""
function default_bounds(::Type{MultivariateGneitingMatern}, p::Integer)
    SWGC.check_count(p, "p", 1)
    positive, unit, correlation = (0.0, Inf), (0.0, 1.0), (-1.0, 1.0)
    temporal = (positive, unit, positive, unit, unit, positive, unit, positive, unit, unit, positive, unit, positive, unit,
        unit)
    variable = (c=positive, ν=positive, A=unit, B=unit, C=unit, w=unit)
    values = (temporal..., (variable[n] for n in _VARIABLE_NAMES for _ in 1:p)..., ntuple(_ -> correlation, p * (p - 1))...)
    return NamedTuple{_mgm_names(p)}(values)
end
default_bounds(::Type{GneitingMatern}) = NamedTuple{(:c, :a, :α, :β, :δ, :ν)}(Tuple(zip(COV_LOWER, COV_UPPER)))

function MultivariateGneitingMatern(θ::NamedTuple)
    p = count(k -> startswith(String(k), "c_"), keys(θ))
    p ≥ 1 || throw(ArgumentError("the parameters of a MultivariateGneitingMatern need c_1, c_2, …, got $(keys(θ))"))
    names = _mgm_names(p)
    Set(keys(θ)) == Set(names) || throw(ArgumentError("the parameters of a MultivariateGneitingMatern of $p variables " *
        "are $(join(names, ", ")); got $(join(keys(θ), ", "))"))
    T = float(promote_type(map(typeof, values(θ))...))
    vector(n) = T[θ[Symbol(n, "_", i)] for i in 1:p]
    cpcs(r) = T[θ[Symbol(r, "_", k, "_", j)] for k in 1:p for j in k+1:p]
    return MultivariateGneitingMatern{T}((T(θ[n]) for n in _TEMPORAL_NAMES)..., (vector(n) for n in _VARIABLE_NAMES)...,
        _cvine_correlation(cpcs("π¹"), p), _cvine_correlation(cpcs("π²"), p))
end

"""
    params(m::MultivariateGneitingMatern) -> NamedTuple

Return the parameters of `m` with the names of [`default_start`](@ref), `R¹` and `R²` as canonical partial correlations.
"""
function SWGC.params(m::MultivariateGneitingMatern)
    p = nvariables(m)
    values = ((getfield(m, n) for n in _TEMPORAL_NAMES)..., (getfield(m, n)[i] for n in _VARIABLE_NAMES for i in 1:p)...,
        _cvine_partial_correlations(m.R¹)..., _cvine_partial_correlations(m.R²)...)
    return NamedTuple{_mgm_names(p)}(values)
end

# the correlation matrix of the canonical partial correlations `π` of the C-vine (Lewandowski, Kurowicka and Joe 2009), in
# the order of `_cpc_index`: R = L Lᵀ with L[j, k] = π_kj √(∏_{m<k} (1 - π_mj²)) and L[j, j] = √(∏_{m<j} (1 - π_mj²))
function _cvine_correlation(π::AbstractVector, p::Integer)
    length(π) == p * (p - 1) ÷ 2 ||
        throw(ArgumentError("$p variables have $(p * (p - 1) ÷ 2) partial correlations, got $(length(π))"))
    T = float(promote_type(eltype(π), Float64))
    L = zeros(T, p, p)
    for j in 1:p
        rest = one(T)
        for k in 1:j-1
            z = π[_cpc_index(k, j, p)]
            L[j, k] = z * _sqrt0(rest)
            rest *= 1 - z^2
        end
        L[j, j] = _sqrt0(rest)
    end
    R = Matrix{T}(undef, p, p)
    for j in 1:p, i in 1:j
        R[i, j] = R[j, i] = i == j ? one(T) : sum(L[i, m] * L[j, m] for m in 1:i)
    end
    return R
end

# the canonical partial correlations of the correlation matrix `R`, the inverse of `_cvine_correlation`; those of a
# variable that the previous ones determine are 0
function _cvine_partial_correlations(R::AbstractMatrix)
    p = size(R, 1)
    T = float(eltype(R))
    L = zeros(T, p, p)
    tol = sqrt(eps(Float64))
    for j in 1:p
        for k in 1:j-1
            s = R[j, k] - sum((L[j, m] * L[k, m] for m in 1:k-1); init=zero(T))
            L[j, k] = L[k, k] > tol ? s / L[k, k] : zero(T)
        end
        L[j, j] = sqrt(max(R[j, j] - sum((L[j, m]^2 for m in 1:j-1); init=zero(T)), zero(T)))
    end
    π = zeros(T, p * (p - 1) ÷ 2)
    for j in 2:p
        rest = one(T)
        for k in 1:j-1
            π[_cpc_index(k, j, p)] = rest > tol^2 ? clamp(L[j, k] / sqrt(rest), -1, 1) : zero(T)
            rest = max(rest - L[j, k]^2, zero(T))
        end
    end
    return π
end

# ψ(u; r, α) = 1 + (|u| / r)^2α, exactly 1 at u = 0
_ψ(u, r, α) = iszero(u) ? one(r * α) : 1 + (abs(u) / r)^(2α)

# √x with a zero derivative at x = 0, where `sqrt` has an infinite one that gives NaN under AD
_sqrt0(x) = x > 0 ? sqrt(x) : zero(x)

# the temporal factors of lag `u` shared by every pair of variables
function _lag_factors(m::MultivariateGneitingMatern, u)
    return (a₁=_ψ(u, m.a₁, m.α₁)^m.β, a₂=_ψ(u, m.a₂, m.α₂)^-m.β, d₁=_ψ(u, m.d₁, m.ε₁)^m.δ, d₂=_ψ(u, m.d₂, m.ε₂)^-m.δ,
        g₁=_ψ(u, m.g₁, m.λ₁)^m.μ, g₂=_ψ(u, m.g₂, m.λ₂)^-m.μ)
end

# the coefficients of C_ij(·, u), from the factors `f` of lag `u`: C_ij(h, u) = temporal + spatial M_ν(h / range), with
# `scale` the constant of `matern_scaled`; symmetric in (i, j) bit for bit
function _pair_coefficients(m::MultivariateGneitingMatern, f, i::Integer, j::Integer)
    i, j = minmax(i, j)
    Aᵢⱼ, Bᵢⱼ, Cᵢⱼ = m.A[i] * m.A[j], m.B[i] * m.B[j], m.C[i] * m.C[j]
    η = f.a₁ - Aᵢⱼ * f.a₂
    κ = f.d₁ - Bᵢⱼ * f.d₂
    τ = f.g₁ - Cᵢⱼ * f.g₂
    if i == j
        cᵢⱼ, νᵢⱼ = m.c[i], m.ν[i]
        n = (1 - m.A[i]^2) * (1 - m.B[i]^2)
        wT, wS = m.w[i] * (1 - m.C[i]^2), 1 - m.w[i]
    else
        cᵢ, cⱼ, νᵢ, νⱼ = m.c[i], m.c[j], m.ν[i], m.ν[j]
        cᵢⱼ = inv(sqrt((inv(cᵢ^2) + inv(cⱼ^2)) / 2))
        νᵢⱼ = (νᵢ + νⱼ) / 2
        n = exp((νᵢ + νⱼ) * log(cᵢⱼ) - νᵢ * log(cᵢ) - νⱼ * log(cⱼ) + loggamma(νᵢⱼ) - (loggamma(νᵢ) + loggamma(νⱼ)) / 2) *
            sqrt((1 - m.A[i]^2) * (1 - m.A[j]^2)) * sqrt((1 - m.B[i]^2) * (1 - m.B[j]^2))
        wT = _sqrt0(m.w[i] * m.w[j]) * sqrt((1 - m.C[i]^2) * (1 - m.C[j]^2))
        wS = _sqrt0((1 - m.w[i]) * (1 - m.w[j]))
    end
    return (temporal=wT * m.R¹[i, j] / τ, spatial=wS * m.R²[i, j] * n / (η * κ), range=cᵢⱼ * sqrt(η), ν=νᵢⱼ,
        scale=2^(1 - νᵢⱼ) / gamma(νᵢⱼ))
end

_pair_covariance(q, h) = q.temporal + q.spatial * matern_scaled(h, q.range, q.ν, q.scale)

"""
    covariance(model, h, u, i, j)

Covariance of variable `i` and variable `j` at distance `h`, a number or an array, and `u` days apart.

For a `GneitingMatern`, the only variable is `i = j = 1`.
"""
covariance(m::MultivariateGneitingMatern, h, u, i::Integer, j::Integer) =
    _pair_covariance.(Ref(_pair_coefficients(m, _lag_factors(m, u), i, j)), h)

function covariance(m::GneitingMatern, h, u, i::Integer, j::Integer)
    i == j == 1 || throw(ArgumentError("a GneitingMatern has one variable, got the variables $i and $j"))
    return covariance(m, h, u)
end

"""
    lag_covariances(model, distances, M) -> Vector{Matrix}

Return `[C(0), …, C(M)]`, the covariance of the field at two days `u = 0, …, M` apart, each `(pD) × (pD)`.

`distances` is the `D × D` matrix of the distances between the sites (km); the row of variable `v` at site `s` is
`(v - 1) D + s`.
"""
function lag_covariances(m::MultivariateGneitingMatern{T}, distances::AbstractMatrix, M::Integer) where {T}
    D, p = size(distances, 1), nvariables(m)
    size(distances) == (D, D) || throw(ArgumentError("distances must be a square matrix, got $(size(distances))"))
    return map(0:M) do u
        f = _lag_factors(m, u)
        C = Matrix{T}(undef, p * D, p * D)
        for j in 1:p, i in 1:j
            q = _pair_coefficients(m, f, i, j)
            block = _pair_covariance.(Ref(q), distances)
            C[(i-1)*D+1:i*D, (j-1)*D+1:j*D] = block
            i < j && (C[(j-1)*D+1:j*D, (i-1)*D+1:i*D] = permutedims(block))
        end
        C
    end
end
lag_covariances(m::GneitingMatern, distances::AbstractMatrix, M::Integer) = [covariance(m, distances, u) for u in 0:M]

# the parameters of the pairs at lag `u`, in the layout of the `GneitingMatern` method: the rows, the correlation clamped to
# ±0.9999 and the constants of the pair loglikelihoods, with `constants(r)` those of the bivariate normal cdf; `pairs` are item
# pairs `(row i, row j, h, variable i, variable j)`
function _lag_pair_params(m::MultivariateGneitingMatern, pairs, u, constants::F=_bivariate_cdf_constants) where {F}
    p = nvariables(m)
    f = _lag_factors(m, u)
    Q = [_pair_coefficients(m, f, i, j) for i in 1:p, j in 1:p]
    return map(pairs) do (i, j, h, vᵢ, vⱼ)
        r = clamp(_pair_covariance(Q[vᵢ, vⱼ], h), -0.9999, 0.9999)
        omr2 = 1 - r^2
        (i, j, r, sqrt(omr2), inv(2 * omr2), log(omr2) / 2, constants(r))
    end
end

# a given structure must lie in the parameter space
function _check_structure(m::MultivariateGneitingMatern)
    outside(name, x) = throw(ArgumentError("$name = $x of the MultivariateGneitingMatern is outside its parameter space"))
    positive(x) = isfinite(x) && x > 0
    for n in (:a₁, :a₂, :d₁, :d₂, :g₁, :g₂)
        positive(getfield(m, n)) || outside(n, getfield(m, n))
    end
    for n in (:α₁, :α₂, :ε₁, :ε₂, :λ₁, :λ₂, :β, :δ, :μ)
        0 < getfield(m, n) <= 1 || outside(n, getfield(m, n))
    end
    for i in 1:nvariables(m)
        positive(m.c[i]) || outside("c_$i", m.c[i])
        positive(m.ν[i]) || outside("ν_$i", m.ν[i])
        for n in (:A, :B, :C)
            0 <= getfield(m, n)[i] < 1 || outside("$(n)_$i", getfield(m, n)[i])
        end
        0 <= m.w[i] <= 1 || outside("w_$i", m.w[i])
    end
    for (n, R) in ((:R¹, m.R¹), (:R², m.R²))
        (all(isfinite, R) && R == R' && all(isone, diag(R)) && eigmin(Symmetric(R)) > -1e-10) ||
            throw(ArgumentError("$n of the MultivariateGneitingMatern must be a correlation matrix, got $R"))
    end
    return m
end
