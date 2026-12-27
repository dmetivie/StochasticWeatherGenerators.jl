# StochasticWeatherGeneratorsValidation.jl

Checks of the generators of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl):
statistics of daily data and of its simulations, and scores that compare them.

```julia
using StochasticWeatherGeneratorsValidation

train, test = split_years(data, 2010)
wet_probability(train)                                  # (; station, month, value), a Tables.jl table
r = compare(mean_spell, test, sims)                     # `sims` from `simulate` over the years of `test`
r.table, r.score, r.reference
compare(d -> mean_spell(d; wet = true), test, sims)     # keywords go through a closure

q = station_quantile(train; p = 0.95)                   # observed thresholds, applied to the simulations too
compare(d -> region_share_pmf(d; threshold = q), test, sims)
```

- **Wet days** are amounts `> 0`. Seasons are DJF, MAM, JJA and SON by calendar month.
- **Missing values** are skipped. A monthly total uses the complete months only, a share of stations the days observed
  at every station, and a missing day ends a spell.
- **Pairs** are the stations `i < j` (`station1`, `station2`). With `lag > 0`, `pair_probability` is the probability
  that `station2` is dry and `station1` was dry `lag` days before.
- **Scores.** `reference` gives the scores obtained when a member plays the observation: an observed score far outside
  that range shows a statistic that the model does not reproduce.
