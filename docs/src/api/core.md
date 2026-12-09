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

## Read-outs and criteria

```@docs
spec
fitinfo
decode
transitions
correlation
regime_model
likelihood_kind
params
bic
```

`loglikelihood`, `dof`, `nobs`, `aic` and `aicc` are the verbs of StatsAPI, defined for a `FittedGenerator` like `bic`: `bic(g; by = :block)` gives the BIC of each block, and `aic`, `aicc` and `bic` refuse the generators whose likelihood cannot compare models (see `likelihood_kind`) and the penalized fits (see [Penalized fits](../additional_loss.md)).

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
fit_generator(::Any, ::Any)
simulate_member!(::Any, ::Any, ::Any, ::Any)
requested_variables
declared_kinds
capabilities
timestep
regime_source
nregimes
component
simulated_variables
bic_by
default_solver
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
