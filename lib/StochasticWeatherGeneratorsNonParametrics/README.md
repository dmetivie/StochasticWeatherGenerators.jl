# StochasticWeatherGeneratorsNonParametrics.jl

The non-parametric generators of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl).

`KNNResampler` is the lag-1 k-nearest-neighbour bootstrap of Rajagopalan and Lall (1999), multisite as in Buishand and
Brandsma (2001).

```julia
using StochasticWeatherGeneratorsCore, StochasticWeatherGeneratorsNonParametrics
g = fit(KNNResampler(window = 7), data)
sims = simulate(g, 2030:2059; nsim = 100, seed = 1)
```

- **State.** For each variable, the mean over stations and, for rain (`RR`, `PRCP`, `RO`), the fraction of wet stations,
  each standardized by its calendar-day mean and standard deviation.
- **Draw.** A neighbour of the current state among the training days within ±`window` days of the current calendar day
  is drawn with probability proportional to `1/rank`; the next simulated day copies its successor, at all stations and
  variables. The simulated days are therefore observed days, and no value outside the data is produced.
- **Missing values.** A day is drawn only if it and its predecessor are complete.
- **Start.** From the last day of `past`, or else from a random day of the season followed by a burn-in.
- **Limits.** No likelihood (`aic` and `bic` refuse), no regimes, no `given`. The state is regional, so the spells of
  each station come out shorter than observed (by 5-15 % on the 10 stations of `example_data(:france10_rr)`).

References:

- Rajagopalan, B. and Lall, U. (1999). A k-nearest-neighbor simulator for daily precipitation and other weather
  variables. *Water Resources Research* 35(10), 3089-3101.
- Buishand, T. A. and Brandsma, T. (2001). Multisite simulation of daily precipitation and temperature in the Rhine
  basin by nearest-neighbor resampling. *Water Resources Research* 37(11), 2761-2776.
