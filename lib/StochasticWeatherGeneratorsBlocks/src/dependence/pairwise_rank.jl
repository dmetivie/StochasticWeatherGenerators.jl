# PairwiseRank: Spearman rank correlations mapped to Gaussian correlations (legacy `cor_RR`).

function fit_dependence(dep::MultisiteGaussian, est::PairwiseRank, X::AbstractMatrix, mask::AbstractMatrix{Bool},
        groups::AbstractVector; rng::AbstractRNG = Random.default_rng(), weights = nothing)
    _not_implemented("fit_dependence(::MultisiteGaussian, ::PairwiseRank, …)", "B3")
end
