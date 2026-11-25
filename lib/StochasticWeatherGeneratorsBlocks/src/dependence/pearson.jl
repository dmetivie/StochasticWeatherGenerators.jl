# PearsonResiduals: correlation matrix of standardized residuals (legacy `cov_ar1`, defects fixed).

function fit_dependence(dep::MultisiteGaussian, est::PearsonResiduals, X::AbstractMatrix, mask::AbstractMatrix{Bool},
        groups::AbstractVector; rng::AbstractRNG = Random.default_rng(), weights = nothing)
    _not_implemented("fit_dependence(::MultisiteGaussian, ::PearsonResiduals, …)", "B4")
end
