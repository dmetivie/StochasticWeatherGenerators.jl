# StochasticWeatherGeneratorsNonParametrics.jl

The non-parametric generators of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl).

`KNNResampler` is the unconditional multisite nearest-neighbour resampling of Buishand and Brandsma (2001), model UE
of Beersma, Buishand and Wójcik (2001), which extends the lag-1 bootstrap of Rajagopalan and Lall (1999).

```julia
using StochasticWeatherGeneratorsCore, StochasticWeatherGeneratorsNonParametrics
g = fit(KNNResampler(), data)
sims = simulate(g, 2030:2059; nsim = 100, seed = 1)
```

- **Standardization.** Each station is standardized by smooth calendar-day statistics (Friedman's supersmoother over
  the year): rain (`RR`, `PRCP`, `RO`) is divided by the mean wet-day amount, other variables are centred and scaled.
- **Feature vector.** For each variable, the mean of the standardized values over stations and, for rain, the
  fraction of stations with at least `threshold = 0.1` mm. The Euclidean distance weighs them 2 (rain), 4 (wet
  fraction) and 1 (other variables), as in model UE.
- **Draw.** A neighbour of the previous simulated day among the training days within ±`window = 30` days of its
  calendar day is drawn among the `k = 5` nearest with probability proportional to `1/rank`; the next simulated day
  copies the observed values of its successor, at all stations and variables. No value outside the data is produced.
- **Missing values.** A day is drawn only if it and its predecessor are complete.
- **Start.** From the last day of `past`, or else from a random day of the season followed by a burn-in.
- **Not implemented.** The conditional models on circulation indices and passive stations of the papers; `given`.
  There is no likelihood (`aic` and `bic` refuse).

References:

- Beersma, J. J., Buishand, T. A. and Wójcik, R. (2001). Rainfall generator for the Rhine basin: multi-site
  simulation of daily weather variables by nearest-neighbour resampling. KNMI.
  <https://cdn.knmi.nl/system/data_center_publications/files/000/066/320/original/beersma_etal_2001_koblenz_proc.pdf>
- Brandsma, T. and Buishand, T. A. (1999). Rainfall generator for the Rhine basin: multi-site generation of weather
  variables by nearest-neighbour resampling. KNMI-publication 186-II, KNMI, De Bilt. The supersmoother and the
  padding of the year are described there.
- Buishand, T. A. and Brandsma, T. (2001). Multisite simulation of daily precipitation and temperature in the Rhine
  basin by nearest-neighbor resampling. *Water Resources Research* 37(11), 2761-2776.
- Friedman, J. H. (1984). A variable span smoother. Technical report 5, Laboratory for Computational Statistics,
  Stanford University.
- Rajagopalan, B. and Lall, U. (1999). A k-nearest-neighbor simulator for daily precipitation and other weather
  variables. *Water Resources Research* 35(10), 3089-3101.
