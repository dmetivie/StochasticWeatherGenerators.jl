# StochasticWeatherGeneratorsCore.jl

The interface package of [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl):
weather data, calendars, the generator-class protocol, ensemble simulation, Tables.jl output and persistence.
Most users load it through `StochasticWeatherGenerators`, which re-exports this API with the model classes.

```julia
using StochasticWeatherGeneratorsCore, Dates
data = WeatherData(table)                      # any Tables.jl table, wide or long
g    = fit(data, MyClass(); seed = 1)          # MyClass <: StochasticWeatherGeneratorsCore.AbstractGenerator
sims = simulate(g, 2030:2059; nsim = 100, seed = 50000)
df   = DataFrame(sims)                         # or: for p in Tables.partitions(sims) … end
save_generator("g.swg.json", g); g = load_generator("g.swg.json")
```

- **Data.** `WeatherData` reads wide or long tables, recognises variable aliases (TMAX → TX, PRCP → RR, …),
  keeps station metadata (LAT/LON/ALT) and checks that the fit window is complete, with errors that name the fix.
- **Calendars.** `Leap366()`, `NoLeap365()` and `Day360()` all map dates to 366 period indices.
- **Reproducibility.** Each (seed, member, block) has its own stream, so the output does not depend on the number
  of threads, on `nsim` or on `members = a:b` slicing.
- **Class authors** subtype `AbstractGenerator` and implement `fit_generator` and `simulate_member!`; ensembles,
  seeding, conditioning, Tables output and JSON persistence come for free. This protocol is `public` but not
  exported, and is experimental: it may change in minor releases.
- **Climate indices.** `longest_spell`, `pmf_spell`, `VCX3` and `monthly_agg` on vectors and tables.
- **Default solver.** `default_solver()` returns `LBFGS()` once OptimizationOptimJL is loaded.
