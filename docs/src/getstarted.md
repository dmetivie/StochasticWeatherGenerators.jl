# Get started

`StochasticWeatherGenerators.jl` fits and simulates Stochastic Weather Generators. A model is a class, `RegimeHMM` or `WGEN`, that `fit` applies to a table of weather data; the result simulates ensembles of weather.
This page explains what to load, the conventions shared by all the functions, and a first model.

## Install

```julia
import Pkg
Pkg.add("StochasticWeatherGenerators")
```

## What to load

`using StochasticWeatherGenerators` is enough to read data, fit and simulate: the optimization packages the fits need are loaded with it.

| You want | Load |
|---|---|
| The classes `RegimeHMM` and `WGEN`, the blocks, `fit`, `simulate`, the readers of weather data, the climate indices | `using StochasticWeatherGenerators` |
| The plots `errorline`, `errorscatter`, `errorlinehist`, `errorscatterhist` | `using Makie`, or a backend such as `using CairoMakie` |
| The map `map_with_stations` | the plots above and `using GeoMakie, NaturalEarth` |
| Another optimization algorithm than the default `LBFGS()` | its package, such as `using OptimizationOptimJL`, and `fit(...; solver = BFGS())` |
| The conditional rain field (`ConditionalField`, `GneitingMatern`), a dependence of the rain amounts in space and time | `using StochasticWeatherGeneratorsSpaceTime`, next to `using StochasticWeatherGenerators` |
| The seasonal models of [SmoothPeriodicStatsModels.jl](https://github.com/dmetivie/SmoothPeriodicStatsModels.jl) themselves, for example a spatial HMM to give to `Regimes(hmm, path)` | `using SmoothPeriodicStatsModels` |

!!! note "`AR1` and SmoothPeriodicStatsModels 4.2"
    SmoothPeriodicStatsModels 4.2 also exports `AR1`. After `using SmoothPeriodicStatsModels` write `StochasticWeatherGenerators.AR1()` for the dynamics of a `Variable`. From SmoothPeriodicStatsModels 5.0 `AR1` is no longer exported.

## The packages

The package is split in four packages and an umbrella that re-exports them, so that a package that adds a model needs only the part it builds on. A fifth package, `StochasticWeatherGeneratorsSpaceTime`, is separate because its dependencies are heavier.

| Package | Content |
|---|---|
| `StochasticWeatherGenerators` | the umbrella: `using` it gives everything below, plus the readers of station data (`read_stations`), `pretrained`, `example_data` and the plots |
| [`StochasticWeatherGeneratorsCore`](api/core.md) | the interface: `WeatherData`, `fit`, `simulate`, the read-outs, persistence, the climate indices, and the protocol to write a new class of models |
| [`StochasticWeatherGeneratorsBlocks`](api/blocks.md) | the blocks (`Rain`, `Variable`, `Difference`, ...), the regimes and the engine that assembles them |
| [`StochasticWeatherGeneratorsRegimeHMM`](api/regimehmm.md) | the `RegimeHMM` class |
| [`StochasticWeatherGeneratorsWGEN`](api/wgen.md) | the `WGEN` class |
| [`StochasticWeatherGeneratorsSpaceTime`](api/spacetime.md) | the conditional rain field, a space-time dependence of the rain amounts: it is not part of the umbrella, load it with `using StochasticWeatherGeneratorsSpaceTime` |

## Conventions

- **Observations are a table**: any Tables.jl source, such as a `DataFrame`, with a date column, a station column and one column per variable (`RR` rain, `TX` and `TN` temperature, ...), in long form (one row per station and day) or wide form. The date and station columns are detected. [`WeatherData`](@ref) is what `fit` builds from it; print it to see the stations, the variables and the calendar. The readers of the [Weather Data](data.md) page return this format.
- **Data are complete over the fitted days**: a `missing` value inside the fit window is an error that names the station, the variable and the dates, and gives the two fixes, `impute = ...` when reading or a narrower `window`. The default window is the period common to all stations.
- **Time is a calendar**: the day of the year in `1:366`, with index 60 for the 29th of February (`Leap366()`, the default), so that a day has the same index in every year. `NoLeap365()` and `Day360()` are the other calendars ([`Day360`](@ref) lists what the 360-day calendar does not support yet). `simulate(g, dates)` takes the dates to simulate, or the years.
- **Hidden states** (the regimes) are `1:K`. They are decoded with `decode(g)` and given with `simulate(g, dates; given = (regime = path,))`.
- **Initial conditions** are the keyword `past`, which holds the past observations: a table or a `WeatherData` ending the day before the first simulated day, such as `wd[Date(2019, 12, 25):Date(2019, 12, 31)]`, enough days for the memory of the model. The latent states (regimes, weather types) never come from `past`: the first one is drawn from its law on the first day, the climatological frequency of the regimes at that day of the year, or imposed with `given = (regime = path,)`. Without `past` or `given`, a year is simulated before the first day and dropped (`burnin`).
- **Random numbers**: `seed` fixes the fit and the simulation. The output does not depend on the number of threads or on `nsim`, and `members = 11:20` reproduces the members 11 to 20 of a longer run.
- **Output**: `simulate` returns a [`WeatherSimulation`](@ref), a Tables.jl table: `DataFrame(sims)` for a table, `Tables.partitions(sims)` to stream the members.
- **Solver**: the fits use `LBFGS()` unless `solver` is given.

## A first model: WGEN

`WGEN` needs only a rain column. It is a Markov chain of order `order` at each station and month, with the dependence between stations given by a Gaussian copula.
Here are the rain of three French stations from `example_data` and three simulated members.

```@example getstarted
using StochasticWeatherGenerators, DataFrames, Dates

obs = example_data(:france10_rr)
three = parse.(Int, pretrained(:france10_K4_d1_m1).stations[1:3])
obs = obs[obs.STAID .∈ Ref(three) .&& Date(1980) .<= obs.DATE .<= Date(2009, 12, 31), :]
first(obs, 3)
```

```@example getstarted
g = fit(obs, WGEN(order = 1); seed = 1, verbose = false)
```

```@example getstarted
sims = simulate(g, 2010:2012; nsim = 3, seed = 2)
first(DataFrame(sims), 5)
```

`RO` is the simulated rain occurrence, 1.0 for a wet day. `WGEN(amount = Mixture(Exponential, 2))` simulates the amounts as well, in `RR`.
Swapping the class is the only change to fit another model on the same data: `fit(obs, RegimeHMM(...))`, see the [home page](index.md) for an example.

## Three levels of use

1. **Impact modelers** fit a class with its defaults: `fit(obs, RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1))))`, then `simulate`. The printout of the fit is the model that was chosen from the columns of the data, as code.
2. **Applied statisticians** declare the blocks of that model, the seasonal degree of each parameter, the memory of the occurrence or the copula between stations: see [Rainfall and regimes](models/rain.md) and [Temperature and other variables](models/others.md).
3. **Experts** write a block (`AbstractBlock`) or a class of models (`AbstractGenerator`) against the protocols of [Blocks](api/blocks.md) and [Core](api/core.md); a new class inherits ensembles, seeding, Tables.jl output, plots and persistence.

## Where to go next

- The tutorial [Multisite rainfall (HMM)](@ref TutoSHHMM) reproduces the paper: seasonal hidden Markov model, WGEN benchmark and diagnostics.
- The tutorial [Multivariate SWG](@ref TutoCrop) fits stations and variables (temperature, solar irradiance, ...) given the regimes.
- [Penalized fits](additional_loss.md) smooth the seasonal curves.
- [Weather Data](data.md) reads station files.
- [Migration from version 1](migration.md) maps every function of the previous versions to the new ones.
