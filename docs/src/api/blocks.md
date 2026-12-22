```@meta
CurrentModule = StochasticWeatherGeneratorsBlocks
```

# Blocks

The blocks that make a model, the regimes they are fitted given, the amounts of a wet day, the dependence between stations and the engine that assembles them. The exported names are re-exported by `StochasticWeatherGenerators`; the protocol to write a block is `public` and used as `StochasticWeatherGeneratorsBlocks.name`. See [Rainfall and regimes](../models/rain.md) and [Temperature and other variables](../models/others.md) for the models. The conditional rain field, a dependence of the amounts that needs heavier dependencies, is in [SpaceTime](spacetime.md).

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

## Spliced amounts and margins

The `amount` of a [`Rain`](@ref) block can be a [`Spliced`](@ref) law: a body on a bounded interval with a seasonal probability, and a seasonal tail above it, such as the extended generalized Pareto distribution [`EGPD`](@ref). A [`Seasonal`](@ref) law is a family whose parameters are trigonometric curves, and `additional_loss` of [`Seasonal`](@ref) takes a penalty such as [`CurveTarget`](@ref).

```@docs
Spliced
Seasonal
SeasonalProbability
LogitLeastSquares
MaximumLikelihood
EGPD
CurveTarget
```

The fitted law of a cell is a `SplicedDistribution`, with the usual `cdf`, `quantile` and `logpdf`, and the fitted amounts are `SplicedParams`.

```@docs
SplicedDistribution
SplicedParams
bind_loss
```

## Pooling of dry cells

A (regime, station) cell of the amounts with few wet days has an unstable fit. With `pool = NearestSites()`, a [`Mixture`](@ref) or a [`Spliced`](@ref) law fits such a cell on its wet amounts and those of its nearest stations on the days of the same regime; the occurrence stays the station's own. The margins of [MSTWeatherGen](mstweathergen.md) pool their dry cells by the same rule and the same function.

```@docs
NearestSites
pooled_values
```

## Dependence between stations

The `copula` of a [`Rain`](@ref) block is a dependence between the amounts of the stations: [`MultisiteGaussian`](@ref) here, or any dependence that follows the [amount-dependence protocol](#Amount-dependence-protocol), such as `ConditionalField` of [SpaceTime](spacetime.md).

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
Seasons
season_basis
season_of_index
BIC
BaumWelch
Viterbi
```

## Spatial regimes

`Regimes(; emission = Spatial(...))` learns the regimes of a seasonal hidden Markov model whose stations are tied inside each regime by a latent Gaussian field, with a range per regime. `Spatial(finish = DirectLoglikelihood())` follows the EM with the direct maximization of the loglikelihood of the HMM.

```@docs
Spatial
dry_probability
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

### Amount-dependence protocol

A dependence between the amounts of the stations is the `copula` of a [`Rain`](@ref) block when `amount_dependence(x)` is `true`. The block gives it the amounts, the wet days and the dry probabilities of the occurrence to fit, and the occurrence to simulate. `ConditionalField` of [SpaceTime](spacetime.md) implements this protocol.

```@docs
amount_dependence
AmountFitData
AmountSimData
fit_amount_dependence
simulate_amount_levels!
needs_pdry
check_amount_dependence
dependence_likelihood_kind
dependence_capabilities
dependence_correlation
fit_solver
```

### Marginal laws and probability integral transform

```@docs
marginal
pit
```

### Slots reserved for later models

These names are reserved: a model that needs them is added by a later release, and using one now raises "not available in this version". See the [deferred models](../models/rain.md#Deferred-models).

```@docs
ICL
Posterior
LatentAR1
latent_past
```

### Persistence of fields

A generator is saved with `save_generator`. A distribution family that is not one of the built-in ones is registered with `register_family` to be saved, and a solver is saved as an `Unsaved` placeholder that only names it: a loaded generator simulates as usual, and fitting it again asks for the solver again.

```@docs
encode_field
decode_field
register_family
encode_solver
Unsaved
```
