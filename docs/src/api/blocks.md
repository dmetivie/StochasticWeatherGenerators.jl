```@meta
CurrentModule = StochasticWeatherGeneratorsBlocks
```

# Blocks

The blocks that make a model, the regimes they are fitted given, the dependence between stations and the engine that assembles them. The exported names are re-exported by `StochasticWeatherGenerators`; the protocol to write a block is `public` and used as `StochasticWeatherGeneratorsBlocks.name`. See [Rainfall and regimes](../models/rain.md) and [Temperature and other variables](../models/others.md) for the models.

```@docs
StochasticWeatherGeneratorsBlocks
```

## Blocks

`Temperature` is `Variable(Normal; ...)`, see [`Variable`](@ref).

```@docs
Rain
Occurrence
Mixture
Variable
AR1
Difference
```

## Dependence between stations

```@docs
MultisiteGaussian
PairwiseRank
PearsonResiduals
MomentMatching
```

## Regimes and seasons

```@docs
Regimes
NoRegimes
TwoStage
Monthly
```

## Product generators

```@docs
ProductGenerator
expand
curve
```

## Writing a block

A block is a subtype of `AbstractBlock` that implements `fit_block`, `simulate_block!`, `innovations`, `nparams` and the traits `outputs`, `inputs`, `memory`, `scope` and `likelihood_kind`; the engine then fits it given the regimes, simulates it in the order of the dependencies of the blocks, and saves it. The protocol is labelled experimental: it may change in minor releases.

```@docs
AbstractBlock
AbstractPart
fit_block
simulate_block!
innovations
nparams
logdensities!
outputs
inputs
memory
scope
AbstractScope
StateScope
EdgeScope
derived_quantities
has_additional_loss
not_available
```

### Contexts of a block

```@docs
FitContext
BlockSimContext
BlockOutput
hard_regimes
weights
observations
past_observations
parent_output
noise_for
simulate_noise
simulate_block_noise
```

### Fitted objects

```@docs
AbstractProductClass
product
with_regimes
FittedBlock
ProductParams
FittedRegimes
FrozenRegimes
```

### Dependence protocol

```@docs
AbstractDependence
AbstractStructure
Unstructured
AbstractDependenceEstimator
cov!
draw!
fit_dependence
GaussianDependenceParams
factor
FactorCache
```

### Slots reserved for later models

These names are reserved: a model that needs them is added by a later release, and using one now raises "not available in this version". See the [deferred models](../models/rain.md#Deferred-models).

```@docs
Seasons
BIC
ICL
BaumWelch
Viterbi
Posterior
LatentAR1
latent_past
marginal
pit
register_family
```

### Persistence of fields

```@docs
encode_field
decode_field
```
