# Comparing models

The package computes the criteria of a fit; it does not choose a model. To compare numbers of regimes, fit each
model and read its criteria:

```julia
fits = Dict(K => fit(RegimeHMM(K = K, RR = Rain(occurrence = Occurrence(memory = 1, season = 1))), obs; seed = 1)
            for K in 2:6)
for K in 2:6
    g = fits[K]
    println("K = $K: BIC ", bic(g; by = :regimes), ", ICL ", icl(g))
end
```

Smaller is better for the BIC and the AIC, and larger is better for the ICL.

## Likelihood terms

Each part of a fit reports a likelihood term: the regimes (`:regimes`) and each block (`:RR`, `:TX`, …). A term has
an objective and a numerics:

| Objective | What the value is |
|---|---|
| `:marginal` | the hidden states summed out (the regimes) |
| `:conditional` | given the previous days, the parents or the decoded regime path (the blocks) |
| `:complete` | with the hidden states fixed |
| `:composite` | a product of marginal or pairwise likelihoods (a fitted `ConditionalField`, `MSTWeatherGen`) |

The numerics are `:exact`, `:mc` (the quasi-Monte Carlo estimate of a spatial HMM) or `:approx`.

`loglikelihood(g; by)`, `dof(g; by)`, `bic(g; by)`, `aic(g; by)` and `aicc(g; by)` take `by = :total`, `by =
:components` (a NamedTuple by term) or the name of a term. A total adds terms of one objective only, so a fit with
learned regimes asks for `by = :components` or a name. These likelihoods are not comparable across classes of models, and some classes have none. To compare them,
[compare statistics of their simulations](validation.md) with those of the data.

A criterion is refused for a composite term and for a
penalized fit (an `additional_loss`, a `Shrink` or a pooling).

`icl(g) = log p(Y, ẑ) - k log(n) / 2` is the integrated completed likelihood of the regimes, with `ẑ` the decoded
path.

A BIC from a `:mc` term carries the noise of its estimate: compare the fits of a spatial HMM with the same
`QMC_m`, or after a `DirectLoglikelihood`, whose estimate is fixed.
