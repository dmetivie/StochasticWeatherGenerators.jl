```@meta
CurrentModule = StochasticWeatherGeneratorsSpaceTime
```

# SpaceTime

The dependence of the rain amounts in space and time: a Gneiting-Matérn latent Gaussian field, conditioned on the occurrence, and the pairwise censored likelihood that fits it. It is a `dependence` of the [`Rain`](@ref Blocks.Rain) block of [Blocks](blocks.md), through its [amount-dependence protocol](blocks.md#Amount-dependence-protocol). See [The spatial rain model of the paper](../models/rain.md#The-spatial-rain-model-of-the-paper) for the model.

The package also holds the multivariate Gneiting-Matérn covariance of several variables, the pair designs and the pairwise censored likelihood of a multivariate field, for the classes of models built on them.

The package is not re-exported by `StochasticWeatherGenerators`, because it needs heavier dependencies: load it next to the umbrella, `using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime`. The exported names are the specs and the samplers; the other names are `public` and used as `StochasticWeatherGeneratorsSpaceTime.name`.

```@docs
StochasticWeatherGeneratorsSpaceTime
```

## The dependence

```@docs
ConditionalField
PairwiseCensored
default_covariance_solver
ConditionalFieldParams
```

## The covariance by regime and season

`ConditionalField(; season, by, switch)` fits one covariance per regime, or one whose parameters change with the day of
the year, or both. Its fitted field is a `SeasonalFieldParams`.

```@docs
SeasonalFieldParams
structure
parameters_at
simulate_seasonal_field
simulate_seasonal_field_gibbs
```

## The samplers

```@docs
ForwardSampler
GibbsSampler
```

## The covariance

```@docs
GneitingMatern
covariance(::GneitingMatern, ::Any, ::Any)
covariance(::MultivariateGneitingMatern, ::Any, ::Any, ::Integer, ::Integer)
```

## The multivariate covariance

```@docs
MultivariateGneitingMatern
SWGC.params(::MultivariateGneitingMatern)
nvariables
default_start
default_bounds
lag_covariances
```

## The pair designs

```@docs
AllPairs
SampledPairs
site_pairs
item_pairs
```

## The latent field

The functions that `ConditionalField` is built from, for the field alone: simulate it given the occurrence, rebuild it from the amounts and fit its covariance.

```@docs
simulate_latent_field
simulate_latent_field_gibbs
rain_amounts
latent_field
pairwise_loglikelihood
fit_covariance
censored_latent
censored_level
norm_cdf_2d_vfast
norm_cdf_2d_genz
```
