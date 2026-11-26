# PairwiseRank: Spearman rank correlations mapped to Gaussian correlations (legacy `cor_RR`).

function fit_dependence(dep::MultisiteGaussian, est::PairwiseRank, X::AbstractMatrix, mask::AbstractMatrix{Bool},
        groups::AbstractVector; rng::AbstractRNG = Random.default_rng(), weights = nothing)
    weights === nothing || not_available("soft weights in fit_dependence")
    D = size(X, 1)
    size(mask) == size(X) || throw(DimensionMismatch("mask is $(size(mask)) for values $(size(X))"))
    mats = Matrix{Float64}[]
    for (g, days) in enumerate(groups)
        C = Matrix{Float64}(I, D, D)
        undefined = Tuple{Int,Int}[]
        for j1 in 2:D, j2 in 1:j1-1
            idx = [n for n in days if mask[j1, n] && mask[j2, n]]
            c = length(idx) > 1 ?
                2sin(corspearman(permutedims([X[j1, idx]'; X[j2, idx]']))[1, 2] * (π / 6)) : NaN
            if isnan(c)
                push!(undefined, (j1, j2))
                c = 0.0
            end
            C[j1, j2] = C[j2, j1] = c
        end
        isempty(undefined) || @warn "PairwiseRank: group $g has $(length(undefined)) station pair(s) with fewer than two " *
                                    "joint observations or an undefined rank correlation, e.g. $(first(undefined)); " *
                                    "their correlation is set to 0"
        push!(mats, C)
    end
    D > 1 && foreach(nearest_cor!, mats)
    return mats
end
