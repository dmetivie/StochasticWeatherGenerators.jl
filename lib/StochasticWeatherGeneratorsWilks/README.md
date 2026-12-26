# StochasticWeatherGeneratorsWilks.jl

The multisite rain generators of Wilks in [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl).
`Wilks1998` (Wilks 1998; Srikanthan and Pegram 2009) is a Markov chain of order `order` at each station and month, with a
Gaussian dependence between stations. Most users load it through `StochasticWeatherGenerators`, which re-exports
`Wilks1998`.

```julia
using StochasticWeatherGenerators
g = fit(Wilks1998(order = 4), data; seed = 1)        # `data` has an RR column
sims = simulate(g, 2030:2059; nsim = 100, seed = 50000)   # the occurrence is the variable RO (0.0 or 1.0)
```

- **Tables.** The wet probabilities are closed-form frequencies by month, station and state of the previous days,
  counted on the true previous day (also across the 31 December to 1 January boundary). The algorithm
  `TwoStage(RR = (occurrence = OccurrenceFit(counting = :legacy),))` reproduces the counts of version 1.
- **Dependence.** The latent correlation of each pair of stations and month is fitted by moment matching: the root of
  the correlation of simulated chains minus the observed one, by bisection with common random numbers, so the same seed
  gives the same matrices. `dependence = nothing` simulates the stations independently.
- **Amounts.** `amount = Mixture(Exponential, 2)` adds wet-day amounts, so that the output is `RR` instead of `RO`.
- **Lowering.** `Wilks1998` is a class on the blocks of `StochasticWeatherGeneratorsBlocks`; `expand(Wilks1998(order = 4))`
  prints the `ProductGenerator` it stands for.
