# StochasticWeatherGeneratorsBlocks.jl

The blocks and the product engine of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl):
a regime source and one block per variable, fitted in dependency order and simulated member by member.
Most users load it through `StochasticWeatherGenerators`, which re-exports this API.

```julia
using StochasticWeatherGeneratorsBlocks, Distributions

spec = ProductGenerator(Regimes(K = 4);
    RR = Rain(occurrence = Occurrence(memory = 1), amount = Mixture(Exponential, 2)),
    TX = Temperature(season = 2),
    TN = Difference(:TX))
```

- **Regime sources.** `NoRegimes()`, `Regimes(K = 4)` (learned from the rain occurrence, `K = 2:6` selects by BIC) and
  `Regimes(hmm, path)` (a fitted SmoothPeriodicStatsModels HMM and its path).
- **Blocks.** `Rain` (an `Occurrence` and an amount `Mixture`), `Variable`/`Temperature` (seasonal AR(1), optional `clip`)
  and `Difference` (a parent minus a Gamma difference, as TN = TX - ΔT).
- **Dependence.** `MultisiteGaussian` with `PairwiseRank`, `PearsonResiduals` or `MomentMatching` estimators.
- **`additional_loss`.** `Occurrence`, `Mixture`, `Variable`, `Difference` and `Regimes` pass an `additional_loss` to the
  SmoothPeriodicStatsModels fits; information criteria are refused when it is set.
- **Class authors** subtype `AbstractBlock` (one variable) or `AbstractProductClass` (a class on the product engine).
  This protocol is `public` but not exported, and is experimental: it may change in minor releases.

Version 1.0.0 is under construction: the types, constructors, validation and printing are in place, and the fits and
samplers arrive in the following commits (see the CHANGELOG).
