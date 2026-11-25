# Fitting a product generator: regimes first, then each block in dependency order.

function SWGC.fit_generator(data, alg::AbstractProductClass; past = nothing, seed, rng = nothing, solver = nothing,
        verbose::Bool = false, kw...)
    _not_implemented("fit_generator(::$(nameof(typeof(alg))), …)", "B2")
end
