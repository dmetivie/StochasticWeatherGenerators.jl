```@meta
CurrentModule = StochasticWeatherGeneratorsValidation
```

# Validation

Statistics of daily data and of its simulations, and the scores that compare them. Everything on this page is re-exported by `StochasticWeatherGenerators`. See [Validating a generator](../validation.md).

```@docs
StochasticWeatherGeneratorsValidation
```

## Comparison

```@docs
split_years
compare
```

## Statistics of each station

```@docs
wet_probability
mean_wet_amount
monthly_mean
monthly_std
monthly_total_quantile
monthly_total_std
mean_spell
spell_distribution
station_quantile
```

## Statistics between stations

```@docs
pair_probability
amount_correlation
correlation_by_distance
region_share_pmf
region_share_autocor
```

## Scores

```@docs
crps
energy_score
variogram_score
```
