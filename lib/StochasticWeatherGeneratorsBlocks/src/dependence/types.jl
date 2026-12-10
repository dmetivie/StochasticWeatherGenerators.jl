# Multisite dependence: Gaussian correlation structures, their estimators and the cached factors used to draw.

"""
    AbstractDependence

Supertype of the dependence models between the stations of a block, such as [`MultisiteGaussian`](@ref).
"""
abstract type AbstractDependence end

"""
    AbstractStructure

Supertype of the spatial structures of a dependence model.
"""
abstract type AbstractStructure end

"""
    Unstructured()

The structure with a free correlation matrix between stations.
"""
struct Unstructured <: AbstractStructure end

"""
    AbstractDependenceEstimator

Supertype of the estimators of a dependence model: [`PairwiseRank`](@ref), [`PearsonResiduals`](@ref) and
[`MomentMatching`](@ref).
"""
abstract type AbstractDependenceEstimator end

"""
    PairwiseRank()

Estimate each pair correlation from the Spearman rank correlation, as `2 sin(π ρₛ / 6)`, on the days both stations are wet.
"""
struct PairwiseRank <: AbstractDependenceEstimator end

"""
    PearsonResiduals()

Estimate the correlation as the correlation matrix of the standardized residuals.
"""
struct PearsonResiduals <: AbstractDependenceEstimator end

"""
    MomentMatching(; nsim = 2000, bracket = (-0.999, 0.999), maxiter = 60, tol = 1e-8)

Estimate the latent Gaussian correlation of the occurrences by matching the observed correlation of simulated chains.
"""
struct MomentMatching <: AbstractDependenceEstimator
    nsim::Int
    bracket::Tuple{Float64,Float64}
    maxiter::Int
    tol::Float64
end
function MomentMatching(; nsim::Integer = 2000, bracket = (-0.999, 0.999), maxiter::Integer = 60, tol::Real = 1e-8)
    nsim >= 2 || throw(ArgumentError("nsim must be at least 2, got $nsim"))
    (length(bracket) == 2 && -1 <= bracket[1] < bracket[2] <= 1) || throw(ArgumentError(
        "bracket must be an interval (lo, hi) within [-1, 1], got $(repr(bracket))"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be at least 1, got $maxiter"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    return MomentMatching(Int(nsim), (Float64(bracket[1]), Float64(bracket[2])), Int(maxiter), Float64(tol))
end

"""
    MultisiteGaussian(; by = :regime, structure = Unstructured(), estimator = nothing, independent = ())

Gaussian dependence between stations with one correlation matrix per group `by` (`:regime`, `:month` or `:pooled`).

`estimator = nothing` takes the block default. The groups in `independent` use the identity; `:last` stands for the last
regime (it needs `by = :regime`) and is resolved once the number of regimes is known.
"""
struct MultisiteGaussian{S<:AbstractStructure,E,I} <: AbstractDependence
    by::Symbol
    structure::S
    estimator::E       # an estimator or nothing (the block default)
    independent::I     # Tuple{Vararg{Int}} or :last
end

function MultisiteGaussian(; by = :regime, structure = Unstructured(), estimator = nothing, independent = ())
    if by isa Tuple || by isa AbstractVector
        by == (:regime, :season_node) || by == [:regime, :season_node] ||
            throw(ArgumentError("by must be :regime, :month or :pooled, got $(repr(by))"))
        not_available("MultisiteGaussian(by = (:regime, :season_node))")
    end
    by in (:regime, :month, :pooled) ||
        throw(ArgumentError("by must be :regime, :month or :pooled, got $(repr(by))"))
    structure isa Unstructured || (structure isa AbstractStructure ?
        not_available("MultisiteGaussian(structure = $(nameof(typeof(structure))))") :
        throw(ArgumentError("structure must be Unstructured(), got $(repr(structure))")))
    (estimator === nothing || estimator isa AbstractDependenceEstimator) || throw(ArgumentError(
        "estimator must be PairwiseRank(), PearsonResiduals(), MomentMatching() or nothing, got $(repr(estimator))"))
    ind = _check_independent(independent)
    ind === :last && by !== :regime && throw(ArgumentError(
        "independent = :last is the last regime and needs by = :regime, got by = $(repr(by))"))
    return MultisiteGaussian(by, structure, estimator, ind)
end

function _check_independent(independent)
    independent === :last && return :last
    (independent isa Union{Tuple,AbstractVector} && all(k -> k isa Integer && !(k isa Bool) && k >= 1, independent)) ||
        throw(ArgumentError("independent must be :last or a tuple of group indices, got $(repr(independent))"))
    return Tuple(sort!(unique(Int.(collect(independent)))))
end

memory(::MultisiteGaussian) = 0

# the estimator of `dep`, or the block default when it has none
_estimator(dep::MultisiteGaussian, default) = dep.estimator === nothing ? default : dep.estimator

# ---------------------------------------------------------------- fitted dependence

"""
    GaussianDependenceParams

The fitted correlation matrices of a [`MultisiteGaussian`](@ref): `estimated` per group, `used` (the identity for the
`independent` groups) and the `cache` of the factors of `used`.
"""
struct GaussianDependenceParams
    by::Symbol
    estimated::Vector{Matrix{Float64}}   # per group, after the positive-definite step
    used::Vector{Matrix{Float64}}        # = estimated, or I for groups in `independent`
    independent::Tuple{Vararg{Int}}
    cache::FactorCache                   # factors of `used` (D13), not persisted
end

function GaussianDependenceParams(by::Symbol, estimated::AbstractVector{<:AbstractMatrix},
        independent::Tuple{Vararg{Int}} = ())
    all(in(1:length(estimated)), independent) || throw(ArgumentError(
        "independent = $independent names groups outside 1:$(length(estimated))"))
    est = [Matrix{Float64}(C) for C in estimated]
    used = [g in independent ? Matrix{Float64}(I, size(C)...) : C for (g, C) in enumerate(est)]
    return GaussianDependenceParams(by, est, used, independent, FactorCache([_gaussian_factor(C) for C in used]))
end

"""
    _gaussian_factor(C)

Return `F` with `F Fᵀ = C`: the Cholesky factor, or `V √max(Λ, 0)` from the eigendecomposition when `C` is only semidefinite.
"""
function _gaussian_factor(C::AbstractMatrix{<:Real})
    S = Symmetric(Matrix{Float64}(C))
    F = cholesky(S; check = false)
    issuccess(F) && return Matrix{Float64}(F.L)
    E = eigen(S)
    return E.vectors * Diagonal(sqrt.(max.(E.values, 0.0)))
end

factor(p::GaussianDependenceParams, g::Integer) = factor(p.cache, g)

"""
    group_index(p, k, t)

Return the index of the correlation group of regime `k` and period index `t`.
"""
group_index(p::GaussianDependenceParams, k::Integer, t::Integer) =
    p.by === :regime ? k : p.by === :month ? month_of_index(t) : 1

"""
    cov!(C, structure, θ, coords; lag = 0, vars = nothing)

Fill `C` with the covariance of `structure` with parameters `θ` at the station `coords`.
"""
cov!(C, ::Unstructured, θ::AbstractMatrix, coords; lag::Integer = 0, vars = nothing) =
    lag == 0 ? copyto!(C, θ) : not_available("lagged cov!")

"""
    draw!(rng, x, p::GaussianDependenceParams, g)

Fill `x` with a correlated Gaussian vector of group `g`: `F_g` times independent standard normals.
"""
function draw!(rng::AbstractRNG, x::AbstractVector{<:Real}, p::GaussianDependenceParams, g::Integer;
        lower = nothing, upper = nothing)
    (lower === nothing && upper === nothing) || not_available("draw! with lower or upper bounds")
    x .= factor(p, g) * randn(rng, length(x))
    return x
end

# `draw!` for a Float64 `x`, with the standard normals in the buffer `buf`: the same values and stream without allocating
function _draw!(rng::AbstractRNG, x::AbstractVector{Float64}, buf::AbstractVector{Float64}, p::GaussianDependenceParams,
        g::Integer)
    randn!(rng, buf)
    return mul!(x, factor(p, g), buf)
end

"""
    fit_dependence(dep, estimator, X, mask, groups; rng, weights = nothing)

Return the estimated correlation matrices, one per group, of the D×N values `X` observed where `mask` is true.

`groups[g]` lists the days of group `g`.
"""
function fit_dependence end

fit_dependence(dep, est, args...; kw...) = throw(ArgumentError(
    "no `fit_dependence` method for $(nameof(typeof(dep))) with the estimator $(nameof(typeof(est)))"))
