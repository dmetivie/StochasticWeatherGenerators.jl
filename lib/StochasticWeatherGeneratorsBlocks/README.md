# StochasticWeatherGeneratorsBlocks.jl

The blocks and the product engine of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl):
a regime source and one block per variable, fitted in dependency order and simulated member by member.
Most users load it through `StochasticWeatherGenerators`, which re-exports this API.

```julia
using StochasticWeatherGeneratorsBlocks, StochasticWeatherGeneratorsCore, Distributions
using OptimizationOptimJL

spec = ProductGenerator(Regimes(K = 4);
    RR = Rain(occurrence = Occurrence(memory = 1), amount = Mixture(Exponential, 2)),
    TX = Temperature(season = 2),
    TN = Difference(:TX))
swg  = fit(data, spec; seed = 1)                    # data: a WeatherData or a table with RR, TX and TN
sims = simulate(swg, 2030:2059; nsim = 100, seed = 2)
curve(swg, :TX, :μ; station = "10")                 # seasonal curve of a fitted parameter
save_generator("swg.json", swg)
```

- **Regime sources.** `NoRegimes()`, `Regimes(K = 4)` (learned from the rain occurrence by Baum-Welch; `K = 2:6`
  selects by BIC) and `Regimes(hmm, path)` (a fitted SmoothPeriodicStatsModels HMM and its path).
- **Blocks.** `Rain` (an `Occurrence`, reused from the regimes or refitted given them, and an amount `Mixture`),
  `Variable`/`Temperature` (seasonal AR(1), optional `clip`) and `Difference` (a parent minus a Gamma difference,
  as TN = TX - ΔT, coupled to the innovation of the parent).
- **Dependence.** `MultisiteGaussian` by regime, month or pooled, with `PairwiseRank`, `PearsonResiduals` or
  `MomentMatching` estimators; the last regime is independent with `independent = :last` (the default of `Rain`).
- **`additional_loss`.** `Occurrence`, `Mixture`, `Variable`, `Difference` and `Regimes` pass an `additional_loss`
  to the SmoothPeriodicStatsModels fits; information criteria are refused when it is set.
- **Class authors** subtype `AbstractBlock` (the model of one variable) or `AbstractProductClass` (a class on the
  product engine, defined by `product(alg)`) and get fit, simulation, read-outs and persistence. This protocol is
  `public` but not exported, and is experimental: it may change in minor releases.
