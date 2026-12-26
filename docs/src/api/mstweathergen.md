```@meta
CurrentModule = StochasticWeatherGeneratorsMSTWeatherGen
```

# MSTWeatherGen

The multivariate space-time weather generator of [MSTWeatherGen](../models/mstweathergen.md): given weather-type labels, a latent Gaussian field over the variables and the sites, with a margin per variable. See the [tutorial](../examples/tuto_mstweathergen.md) for a fit on the data of the R package.

The package is not re-exported by `StochasticWeatherGenerators`: load it next to the umbrella, `using StochasticWeatherGenerators, StochasticWeatherGeneratorsMSTWeatherGen`. The exported names are the specification; the other names are `public` and used as `StochasticWeatherGeneratorsMSTWeatherGen.name`.

```@docs
StochasticWeatherGeneratorsMSTWeatherGen
```

## The specification and the margins

`Seasons`, `Monthly`, `NearestSites` and `Shrink` are re-exported from [Blocks](blocks.md) ([`Seasons`](@ref StochasticWeatherGeneratorsBlocks.Seasons), [`Monthly`](@ref StochasticWeatherGeneratorsBlocks.Monthly), [`NearestSites`](@ref StochasticWeatherGeneratorsBlocks.NearestSites), [`Shrink`](@ref StochasticWeatherGeneratorsBlocks.Shrink)), and the estimator `PairwiseCensored` with its pair designs `SampledPairs` and `AllPairs` from [SpaceTime](spacetime.md) ([`PairwiseCensored`](@ref StochasticWeatherGeneratorsSpaceTime.PairwiseCensored), [`SampledPairs`](@ref StochasticWeatherGeneratorsSpaceTime.SampledPairs), [`AllPairs`](@ref StochasticWeatherGeneratorsSpaceTime.AllPairs)).

```@docs
MSTWeatherGen
AbstractMargin
Empirical
Parametric
ZeroInflated
Window
LabelPath
```

## The fit and the read-outs

`fit(model, data, MSTFit(…); seed)` calls the method of `fit_generator` below. The transitions of the labels are read with [`transitions`](@ref StochasticWeatherGeneratorsCore.transitions)`(g)`, a `K × K × 366` array.

```@docs
MSTFit
SWGC.fit_generator(::MSTWeatherGen, ::SWGC.WeatherData, ::MSTFit)
MSTParams
covariance(::_MSTFit, ::Any, ::Any)
parameters(::_MSTFit, ::Any)
marginal(::_MSTFit, ::Any)
MarginLaw
```

## The simulation

`simulate(g, dates; nsim, seed)` calls the method of `simulate_member!` below; `given = (regime = z,)` imposes the label path. MSTWeatherGen does not use `past`: its first day is drawn from its law on day 1.

```@docs
SWGC.simulate_member!(::Any, ::Any, ::_MSTFit, ::Any)
LatentFactors
latent_factors
visited_labels
simulate_latent!
transport_map
factor_bytes
```

## The lower-level pieces

The steps of the fit, for a fit by parts or another model built on them.

### Labels and transitions

```@docs
Labels
labels
smooth_parts
WeatherTypes
transition_counts
fit_transitions
fitted_regimes
```

### Margins and the latent field

```@docs
FittedMargin
EmpiricalTables
empirical_tables
ParametricCurves
Standardization
fit_margins
fit_margin
fit_standardization
latent_field
from_latent!
from_latent
```

### The covariance

```@docs
covariance_settings
covariance_spec
CovarianceFit
fit_covariance
parameters_at
structure
```
