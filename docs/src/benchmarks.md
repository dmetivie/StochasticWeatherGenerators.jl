# Benchmarks

Each model is fitted on the training years and simulates the test years 100 times. Each statistic of the test
years is then scored with [`compare`](@ref) (see [Validating a generator](@ref)). The scores come from
`benchmark/validation.jl`, and are stored in `benchmark/validation.csv`:

```
julia -t 4 --project=benchmark benchmark/validation.jl
```

- **Datasets**:
  - `france10` is the 10 stations of `example_data(:france10_rr)`, trained on 1956–1999 and tested on 2000–2019.
  - `codepaper37` is the 37 ECA&D stations of the paper, trained on 1973–2007 and tested on 2008–2023. It is read from
    the folder given by the environment variable `SWG_CODEPAPER_DATA`.
- **Models**:
  - `regimehmm`: a `RegimeHMM` with 4 regimes and a Gaussian copula by regime.
  - `wilks1998`: `Wilks1998` with a mixture of two exponentials for the amounts.
  - `knn`: `KNNResampler()`.
  - `paper_reduced`: the model of the paper, with the spatial regimes, the spliced EGPD margins and the conditional
    rain field. It is fitted with the reduced settings of the fast tutorial.

The tables show the coverage of each statistic: the share of its components whose observed value falls in the
95 % envelope of the members. The interval in brackets is the reference: the range of coverage that a member of
the same model gets against the other members. A coverage below its interval means that the model misses the
observations by more than its own variability.

```@example benchmarks
using CSV, DataFrames
using StochasticWeatherGenerators
csv = joinpath(pkgdir(StochasticWeatherGenerators), "benchmark", "validation.csv")
scores = CSV.read(csv, DataFrame)
# the latest run of each dataset, model and statistic
scores = combine(groupby(scores, [:dataset, :model, :statistic]), sdf -> sdf[end:end, :])
r2(x) = round(x; digits = 2)
scores.cell = ["$(r2(r.coverage)) [$(r2(r.coverage_ref_lower)), $(r2(r.coverage_ref_upper))]" for r in eachrow(scores)]
coverage(dataset) = unstack(scores[scores.dataset .== dataset, :], :statistic, :model, :cell)
nothing # hide
```

## france10

```@example benchmarks
coverage("france10")
```

## codepaper37

```@example benchmarks
coverage("codepaper37")
```

## Root mean square error to the median of the members

```@example benchmarks
unstack(transform(scores, :rmse => ByRow(x -> round(x; sigdigits = 3)) => :rmse), [:dataset, :statistic], :model, :rmse)
```

## Time

The time of a fit and of the simulation of 100 members, in seconds. The machine also ran other work, so the times
are only indicative.

```@example benchmarks
times = unique(scores[:, [:dataset, :model, :fit_seconds, :simulate_seconds]])
transform(times, [:fit_seconds, :simulate_seconds] .=> ByRow(x -> round(x; digits = 1)); renamecols = false)
```
