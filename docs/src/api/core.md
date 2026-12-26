```@meta
CurrentModule = StochasticWeatherGeneratorsCore
```

# Core

The interface of the packages: weather data, calendars, `fit`, `simulate`, the read-outs of a fitted generator, persistence, the climate indices, and the protocol to write a new class of models. Everything on this page is re-exported by `StochasticWeatherGenerators`, except the class-author protocol, which is `public` and used as `StochasticWeatherGeneratorsCore.name`.

```@docs
StochasticWeatherGeneratorsCore
```

## Weather data

```@docs
WeatherData
Leap366
NoLeap365
Day360
check_complete
dates
stations
variables
coords
distances
```

## Fit and simulate

```@docs
fit
simulate
FittedGenerator
WeatherSimulation
members
```

## Algorithms

See [Fitting: models and algorithms](../fitting.md).

```@docs
AbstractFitAlgorithm
default_algorithm
resolve_algorithm
Chain
stages
fitalgorithm
```

## Read-outs and criteria

```@docs
spec
fitinfo
decode
transitions
correlation
regime_model
params
loglikelihood
dof
nobs
bic
icl
LikelihoodTerm
```

`loglikelihood`, `dof`, `nobs`, `bic`, `aic` and `aicc` are the verbs of StatsAPI. Each part of a fit reports a
`LikelihoodTerm`; see [Comparing models](../comparing.md).

## Persistence

```@docs
save_generator
load_generator
```

## Climate indices

```@docs
longest_spell
pmf_spell
monthly_agg
VCX3
```

## Writing a class of models

A class is a subtype of `AbstractGenerator` that implements `resolve`, `fit_generator` and `simulate_member!` and the traits below; it inherits ensembles, seeding, Tables.jl output and persistence. The protocol is labelled experimental: it may change in minor releases.

```@docs
AbstractGenerator
resolve
fit_generator(::Any, ::Any, ::Any)
simulate_member!(::Any, ::Any, ::Any, ::Any)
requested_variables
declared_kinds
capabilities
timestep
regime_source
nregimes
component
simulated_variables
default_solver
check_count
check_positive
check_distances
```

### Calendars, sites and time

```@docs
AbstractCalendar
calendar
period
period_index
period_indices
Haversine
sites
kinds
default_window
nsteps
nburnin
```

### Fit and simulation contexts

```@docs
FitInfo
SimContext
SimBuffer
AbstractRegimeSource
regimes
past
given
member
partitions
provenance
stream
RNG_DERIVATION
```

### Persistence of new types

```@docs
to_plain
from_plain
register_type
```
