# Fitting the regime source: none, frozen, or learned by Baum-Welch with K selection and relabelling.

"""
    fit_regimes(source, data, past, rain; seed, solver, verbose) -> (R::FittedRegimes, idx::UnitRange)

Return the fitted regimes of `source` and the indices `idx` of the effective window within `dates(data)`.

`rain` is the `name => Rain` pair of the single rain block, or `nothing`.
"""
function fit_regimes(src, data, past, rain; seed, solver = nothing, verbose::Bool = false)
    _not_implemented("fit_regimes(::$(nameof(typeof(src))), …)", "B2")
end

# relabel the learned regimes by decreasing wetness, re-referencing the transition coefficients (D19)
_relabel(model, permutation) = _not_implemented("_relabel", "B2")
