# MomentMatching: the latent Gaussian correlation of the occurrence chains, by month and pair of stations.

"""
    fit_dependence(dep::MultisiteGaussian, est::MomentMatching, Y, P, months, memory; rng, weights = nothing)

Return the 12 monthly latent correlation matrices of the D×N occurrences `Y`, given their monthly tables `P` (1×D×2^memory×12)
and the month of each day.

For each month and pair of stations, `ω` is the root of the correlation of two simulated chains minus the observed one.
The chains share the normal draws of one pair, so the root is found by bisection on `est.bracket`. A pair with an undefined
correlation gets `ω = 0`, a pair without sign change keeps the bracket end closer to the target.
"""
function fit_dependence(dep::MultisiteGaussian, est::MomentMatching, Y::AbstractMatrix{Bool}, P::AbstractArray{<:Real,4},
        months::AbstractVector{<:Integer}, memory::Integer; rng::AbstractRNG, weights = nothing)
    dep.by === :month || throw(ArgumentError("MomentMatching needs MultisiteGaussian(by = :month), got by = $(repr(dep.by))"))
    isempty(dep.independent) || not_available("MultisiteGaussian(independent = …) with MomentMatching")
    weights === nothing || not_available("weights with MomentMatching")
    memory >= 0 || throw(ArgumentError("memory must be at least 0, got $memory"))
    D, N = size(Y)
    size(P) == (1, D, 1 << memory, 12) || throw(DimensionMismatch(
        "P must be 1×$D×$(1 << memory)×12 for $D stations and memory $memory, got $(size(P))"))
    length(months) == N || throw(DimensionMismatch("Y has $N days but months has $(length(months)) entries"))
    all(m -> 1 <= m <= 12, months) || throw(ArgumentError("the months must lie in 1:12"))

    Ω = [Matrix{Float64}(I, D, D) for _ in 1:12]
    thr = quantile.(Normal(), P)
    undefined = Tuple{Int,Int,Int}[]
    nosign = Tuple{Int,Int,Int,Float64}[]
    for m in 1:12
        idx = findall(==(m), months)
        todo = Tuple{Int,Int,Float64}[]            # the pairs with a defined correlation, in order
        for i in 1:D-1, j in i+1:D
            ρ = _pair_cor(Y, i, j, idx)
            isnan(ρ) ? push!(undefined, (m, i, j)) : push!(todo, (i, j, ρ))
        end
        # the normals of a chunk of pairs are drawn first, in the order of the pairs, then the pairs are solved on threads:
        # the result does not depend on the number of threads
        for chunk in Iterators.partition(todo, _MM_CHUNK)
            Zs = [randn(rng, 2, est.nsim) for _ in chunk]
            sol = Vector{Tuple{Float64,Bool}}(undef, length(chunk))
            Threads.@threads for p in eachindex(chunk)
                i, j, ρ = chunk[p]
                sol[p] = _match_pair(Zs[p], view(thr, 1, i, :, m), view(thr, 1, j, :, m), memory, ρ, est)
            end
            for (p, (i, j, ρ)) in enumerate(chunk)
                ω, bracketed = sol[p]
                bracketed || push!(nosign, (m, i, j, ρ))
                Ω[m][i, j] = Ω[m][j, i] = ω
            end
        end
    end
    isempty(undefined) || @warn "Ω: the occurrence correlation of $(length(undefined)) pair(s) is undefined (a constant " *
        "series in that month), so they are set independent. First: $(_pairs_text(undefined))"
    isempty(nosign) || @warn "Ω: no sign change on the bracket $(est.bracket) for $(length(nosign)) pair(s); the bracket end " *
        "closer to the target is kept. First: $(_pairs_text(nosign))"
    _ensure_posdef!(Ω)
    return Ω
end

# the number of pairs whose normal draws are held at once
const _MM_CHUNK = 256

# the correlation of the 0/1 series `Y[i, idx]` and `Y[j, idx]`, NaN when one is constant or there are fewer than 2 days
function _pair_cor(Y, i, j, idx)
    n1 = n2 = n11 = 0
    for n in idx
        a = Y[i, n]
        b = Y[j, n]
        n1 += a
        n2 += b
        n11 += a & b
    end
    return _count_cor(n11, n1, n2, length(idx))
end

function _count_cor(n11, n1, n2, N)
    N < 2 && return NaN
    den = sqrt(Float64(n1 * (N - n1)) * Float64(n2 * (N - n2)))
    den == 0 && return NaN
    return (N * n11 - n1 * n2) / den
end

"""
    _chain_cor(Z, ω, thr1, thr2, memory)

Return the correlation of two occurrence chains driven by the standard normals `Z` (2×N) with latent correlation `ω`.

The chains threshold `U₁ = Z₁` and `U₂ = ω Z₁ + √(1-ω²) Z₂` at `thr[h]`, the normal quantile of the wet probability of
the state `h`; the lags start at zero.
"""
function _chain_cor(Z::AbstractMatrix{<:Real}, ω::Real, thr1::AbstractVector{<:Real}, thr2::AbstractVector{<:Real},
        memory::Integer)
    s = sqrt(max(0.0, 1 - ω^2))
    top = memory == 0 ? 0 : 1 << (memory - 1)
    h1 = h2 = 1
    n1 = n2 = n11 = 0
    @inbounds for n in axes(Z, 2)
        z1 = Z[1, n]
        x1 = z1 <= thr1[h1]
        x2 = muladd(ω, z1, s * Z[2, n]) <= thr2[h2]
        n1 += x1
        n2 += x2
        n11 += x1 & x2
        h1 = 1 + ((h1 - 1) >> 1) + (x1 ? top : 0)
        h2 = 1 + ((h2 - 1) >> 1) + (x2 ? top : 0)
    end
    return _count_cor(n11, n1, n2, size(Z, 2))
end

# bisection of `_chain_cor(Z, ω, …) - ρ` on `est.bracket`; returns `(ω, bracketed)`
function _match_pair(Z, thr1, thr2, memory, ρ, est::MomentMatching)
    function f(ω)
        c = _chain_cor(Z, ω, thr1, thr2, memory)
        return isnan(c) ? -ρ : c - ρ
    end
    lo, hi = est.bracket
    flo, fhi = f(lo), f(hi)
    (flo > 0 || fhi < 0) && return (abs(flo) < abs(fhi) ? lo : hi), false
    for _ in 1:est.maxiter
        hi - lo < est.tol && break
        mid = (lo + hi) / 2
        f(mid) <= 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2, true
end

# replace each matrix that is not positive definite by its nearest correlation matrix
function _ensure_posdef!(Ω::AbstractVector{<:AbstractMatrix})
    for (m, C) in enumerate(Ω)
        isposdef(C) && continue
        C .= nearest_cor(C)
        @warn "Ω[$m] is not positive definite; replaced by the nearest correlation matrix"
    end
    return Ω
end

_pairs_text(xs) = join((string("month ", x[1], ", pair (", x[2], ", ", x[3], ")", length(x) > 3 ? ", ρ = $(x[4])" : "")
                        for x in first(xs, 3)), "; ") * (length(xs) > 3 ? "; …" : "")
