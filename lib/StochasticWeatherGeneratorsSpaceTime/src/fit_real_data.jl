# Mirrors david_proj/fit_real_data.jl:119-128 (HMM_Spatial_codepaper d025421, sha256 5f55b180…): `fit_latent_covariance`,
# the fit of the covariance of the latent field rebuilt from the amounts.

const COV_START = [280.0, 2 / 3, 1.0, 0.5, 0.1, 0.5]   # c, a, α, β, δ, ν
const COV_LOWER = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1]
const COV_UPPER = [1000.0, 10.0, 1.0, 1.0, 10.0, 10.0]

"""
    fit_latent_covariance(R, Y, z, n2t, pdry, margins, distances; solver, start, lower, upper, maxiters, reltol = 1e-12) -> GneitingMatern

Fit the covariance of the latent field rebuilt by [`latent_field`](@ref) from the amounts `R`, the occurrences `Y`, the
regimes `z`, the dry probabilities `pdry` and the `margins`, an array of laws indexed by regime, site and period.

`start`, `lower` and `upper` are `[c, a, α, β, δ, ν]`; see [`fit_covariance`](@ref).
"""
function fit_latent_covariance(R, Y, z, n2t, pdry, margins, distances; solver, start=copy(COV_START),
    lower=copy(COV_LOWER), upper=copy(COV_UPPER), maxiters=100, reltol=1e-12)   # SWG: `margins` are the laws (DP: coefficients and `T`, `a`, `b`), `solver`, `reltol`, and the constants made keywords
    X = latent_field(R, Y, z, n2t, pdry, margins)
    return fit_covariance(X, quantile.(Normal(), pdry), distances, start; lower, upper, maxiters, solver, reltol)
end
