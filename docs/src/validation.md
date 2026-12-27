# Validating a generator

Fit a model on some years, simulate the following ones, and compare statistics of the simulations with those of the data.
The statistics apply to any model, including those without a likelihood.

## Split, fit and simulate

[`split_years`](@ref) cuts the data after the last training year. Here are the rain of three French stations from `example_data` and two models: [`KNNResampler`](@ref), which resamples observed days and serves as a reference, and [`Wilks1998`](@ref) with its amounts.

```@example validation
using StochasticWeatherGenerators, DataFrames, Dates

obs = example_data(:france10_rr)
three = parse.(Int, pretrained(:france10_K4_d1_m1).stations[1:3])
obs = obs[obs.STAID .∈ Ref(three) .&& Date(1980) .<= obs.DATE .<= Date(2009, 12, 31), :]

train, test = split_years(WeatherData(obs), 1999)
knn = fit(KNNResampler(), train; verbose = false)
wilks = fit(Wilks1998(amount = Mixture(Exponential, 2)), train; seed = 1, verbose = false)

sims_knn = simulate(knn, 2000:2009; nsim = 20, seed = 2)
sims = simulate(wilks, 2000:2009; nsim = 20, seed = 2)
nothing # hide
```

## Compare a statistic

A statistic takes the data and returns a table with a `value` column. [`compare`](@ref) computes it on the data and on each member of the simulations.

```@example validation
r = compare(wet_probability, test, sims)
first(DataFrame(r.table), 6)
```

`table` has one row per component, here a station and a month: the observed value, the median and the 95% envelope of the members, and whether the envelope covers the observation.

```@example validation
r.score
```

```@example validation
r.reference
```

`score` summarizes the components: the RMSE of the median, the `coverage` (the share of components inside the envelope), the mean CRPS, the energy and variogram scores and the number `n` of components.

The components of a statistic are dependent: neighbouring stations and months are wet together. The coverage of a correct model is therefore not 95% in a given sample. `reference` gives the same scores when a member of the simulations plays the observation, that is when the model is true. Read an observed score against this range: a `coverage` below `reference.coverage.lower`, or a `crps` above `reference.crps.upper`, shows a statistic that the model does not reproduce.

## Several statistics, several models

Keywords of a statistic go through a closure. [`station_quantile`](@ref) gives thresholds from the training years, applied to the data and to the simulations alike. [`region_share_pmf`](@ref) is then the distribution of the share of stations with rain (the rain occurrence ratio, ROR), or of the share above a high quantile (QER).

```@example validation
q = station_quantile(train; p = 0.95)

statistics = [
    "wet probability" => wet_probability,
    "mean dry spell" => mean_spell,
    "pair probability" => pair_probability,
    "ROR" => region_share_pmf,
    "QER 0.95" => d -> region_share_pmf(d; threshold = q),
]

rows = map(Iterators.product(["KNNResampler" => sims_knn, "Wilks1998" => sims], statistics)) do ((model, s), (name, f))
    c = compare(f, test, s)
    (; statistic = name, model, c.score.coverage, c.score.crps, crps_upper = c.reference.crps.upper)
end
DataFrame(vec(rows))
```

Scores are comparable between models for the same statistic and the same test data, not between statistics. Twenty members keep this page quick to build; use a few hundred for a study.

The other statistics are listed in [Validation](api/validation.md).
