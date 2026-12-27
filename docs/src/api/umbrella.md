```@meta
CurrentModule = StochasticWeatherGenerators
```

# Umbrella: data, plots and helpers

`StochasticWeatherGenerators` re-exports the other six packages, see [Get started](../getstarted.md#The-packages): [Core](core.md), [Blocks](blocks.md), [RegimeHMM](regimehmm.md), [Wilks](wilks.md), [Validation](validation.md) and [NonParametrics](nonparametrics.md). It adds the readers of station data, the shipped datasets, the plots and the penalty helpers, and re-exports `Normal`, `Gamma`, `Exponential`, `Weibull` and `LogNormal` of Distributions, so that the printed models run as they are.

```@docs
StochasticWeatherGenerators
```

## Station data

See [Weather Data](../data.md) for examples.

```@docs
read_stations
StationSource
INRAE
ECA
MeteoFrance
pretrained
example_data
```

## Penalties

The helpers of the `additional_loss` keyword of the blocks and the regimes are re-exported from SmoothPeriodicStatsModels, which documents them: `RidgePenalty(λ)`, `DifferencePenalty(λ; order = 2, cyclic = true)` and `CurvePenalty(λ; order = 2)`. See [Penalized fits](../additional_loss.md).

## Plots

The plot functions are defined once a Makie backend is loaded, for example `using CairoMakie`.
`map_with_stations` also needs `using GeoMakie, NaturalEarth`.

```@docs
errorline
errorscatter
errorlinehist
errorscatterhist
map_with_stations
```

## Data utilities

The data utilities of version 1 are `public`, not exported: `using StochasticWeatherGenerators: clean_data`.

```@docs
clean_data
select_in_range_df
shortname
collect_data_ECA
collect_data_ECA!
collect_data_INRAE
isvalid_data_ECA
onefy
zerofy
vec_triu
whole_year
dayofyear_Leap
my_color
```

## Map utilities

```@docs
dms_to_dd
haversine
LLA
distance_x_to_y
distance_x_to_all_stations
```
