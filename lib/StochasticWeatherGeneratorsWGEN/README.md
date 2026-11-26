# StochasticWeatherGeneratorsWGEN.jl

The WGEN rain-occurrence generator of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl)
(Wilks 1998; Srikanthan and Pegram 2009): a Markov chain of order `order` at each station and month, with a Gaussian
copula between stations. Most users load it through `StochasticWeatherGenerators`, which re-exports `WGEN`.

```julia
using StochasticWeatherGenerators
g = fit(data, WGEN(order = 4); seed = 1)        # `data` has an RR column
sims = simulate(g, 2030:2059; nsim = 100, seed = 50000)   # the occurrence is the variable RO (0.0 or 1.0)
```

- **Tables.** The wet probabilities are closed-form frequencies by month, station and state of the previous days,
  counted on the true previous day (also across the 31 December to 1 January boundary).
  `counting = :legacy` reproduces the legacy counts exactly.
- **Copula.** The latent correlation of each pair of stations and month is fitted by moment matching: the root of the
  correlation of simulated chains minus the observed one, by bisection with common random numbers, so the same seed gives
  the same matrices. `copula = nothing` simulates the stations independently.
- **Amounts.** `amount = Mixture(Exponential, 2)` adds wet-day amounts, so that the output is `RR` instead of `RO`.
- **Lowering.** WGEN is a class on the blocks of `StochasticWeatherGeneratorsBlocks`; `expand(WGEN(order = 4))` prints the
  `ProductGenerator` it stands for.
