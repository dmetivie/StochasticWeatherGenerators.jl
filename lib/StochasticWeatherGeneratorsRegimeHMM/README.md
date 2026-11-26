# StochasticWeatherGeneratorsRegimeHMM.jl

The regime-switching generator of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl):
a hidden Markov model of rain occurrence gives the weather regimes, and every variable is modelled given them.
Most users load it through `StochasticWeatherGenerators`, which re-exports `RegimeHMM`.

```julia
using StochasticWeatherGenerators
swg  = fit(data, RegimeHMM(K = 4); seed = 1)      # `data` has RR, TX, TN, QQ, ETPP columns
sims = simulate(swg, 2030:2059; nsim = 100, seed = 2)
```

- **Default blocks.** Each column gets the block of its kind: `Rain()` for rain, `Temperature()` for a temperature,
  `Difference(:TX)` for a lower temperature when exactly one temperature exists, and a clipped `Variable(Normal)` for
  radiation, evapotranspiration, wind and other positive variables. This is the model of the legacy tutorial
  (`preset = :legacy`, the only preset in this version).
- **Your blocks.** `RegimeHMM(K = 4, RR = Rain(amount = Mixture(Exponential, 3)), TX = Temperature(season = 2))`
  replaces the block of a variable and keeps the default for the others; `others = :ignore` fits only the
  variables that have a block, and `kinds = (WIND = :positive,)` declares the kind of extra columns.
- **Regimes.** `K = 4`, a range such as `K = 2:6` (selected by BIC), or `regimes = Regimes(pretrained(...))`,
  `regimes = Regimes(hmm, path)` and `regimes = NoRegimes()`.
- **Variants.** `RegimeHMM(spec(swg); K = 5)` copies a class and changes some of its fields.
- **Blocks.** `expand(spec(swg))` is the `ProductGenerator` of `StochasticWeatherGeneratorsBlocks` the class stands for.
