# PearsonResiduals: correlation matrix of standardized residuals (legacy `cov_ar1`, defects fixed).

function fit_dependence(dep::MultisiteGaussian, est::PearsonResiduals, X::AbstractMatrix, mask::AbstractMatrix{Bool},
        groups::AbstractVector; rng::AbstractRNG = Random.default_rng(), weights = nothing)
    weights === nothing || not_available("soft weights in fit_dependence")
    D = size(X, 1)
    size(mask) == size(X) || throw(DimensionMismatch("mask is $(size(mask)) for values $(size(X))"))
    mats = Matrix{Float64}[]
    for (g, days) in enumerate(groups)
        idx = [n for n in days if all(view(mask, :, n))]
        if length(idx) <= D
            @warn "PearsonResiduals: group $g has $(length(idx)) complete day(s) for $D stations, too few for a " *
                  "correlation matrix; it is projected to the nearest correlation matrix"
            C = length(idx) >= 2 ? cov2cor(cov(permutedims(X[:, idx]))) : Matrix{Float64}(I, D, D)
            C = _repair_correlation(C)
        else
            C = cov2cor(cov(permutedims(X[:, idx])))
            if !isposdef(C)
                @warn "PearsonResiduals: the correlation matrix of group $g is not positive definite; " *
                      "it is projected to the nearest correlation matrix"
                C = _repair_correlation(C)
            end
        end
        push!(mats, Matrix{Float64}(C))
    end
    return mats
end

# the nearest correlation matrix, also when the input has undefined entries
function _repair_correlation(C::AbstractMatrix)
    C = Matrix{Float64}(C)
    C[.!isfinite.(C)] .= 0.0
    C[diagind(C)] .= 1.0
    return size(C, 1) == 1 ? C : nearest_cor(C)
end
