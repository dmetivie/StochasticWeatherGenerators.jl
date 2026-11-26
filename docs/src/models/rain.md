# Rainfall and regimes

```@contents
Pages = ["rain.md"]
Depth = 3
```

Rain is modelled by the [`Rain`](@ref) block, which two classes of models use: [`RegimeHMM`](@ref), where the rain occurrence also defines the weather regimes, and [`WGEN`](@ref), where it is the only variable.
This page describes the blocks and the two classes; the functions are in the [Blocks](../api/blocks.md), [RegimeHMM](../api/regimehmm.md) and [WGEN](../api/wgen.md) API pages.

## The `Rain` block

`Rain(; occurrence, amount, copula)` models the rain of every station given the regime of the day.

- **Occurrence** ([`Occurrence`](@ref)): wet or dry, a seasonal Bernoulli chain per station and regime whose probability depends on the previous `memory` days. It is independent between stations given the regime.
- **Amounts** ([`Mixture`](@ref)): the rain of a wet day is a seasonal mixture of distributions per station and regime, by default two exponentials, `Mixture(Exponential, 2)`; `Mixture(Exponential, Gamma)` mixes other families.
- **Dependence between stations** ([`MultisiteGaussian`](@ref)): a Gaussian copula on the amounts of the wet stations, one correlation matrix per regime, estimated from pairwise rank correlations (`PairwiseRank()`) and projected on a correlation matrix. With `independent = :last` the driest regime has independent stations.
- **Seasonality**: `season` is the degree of the trigonometric expansion of each seasonal parameter (an integer, or a `NamedTuple` with a degree for each parameter, `0` being constant), so a year is fitted at once rather than month by month.

```julia
Rain(occurrence = Occurrence(memory = 2, season = 2),
     amount = Mixture(Exponential, Gamma),
     copula = MultisiteGaussian(by = :regime, estimator = PairwiseRank(), independent = :last))
```

With `amount = nothing` the block simulates the occurrence only, as the variable `RO`.

## `RegimeHMM`: seasonal hidden Markov model of rain

[`RegimeHMM`](@ref) is the multisite model of [2025_gobet_InterpretableSeasonalMultisite](@cite): a seasonal hidden Markov model (HMM) of the rain occurrence of all stations gives interpretable weather regimes, and every variable (rain amounts, temperature, ...) is modelled given the regime of the day.

### RegimeHMM model

Let ``Z_t \in \{1, \dots, K\}`` be the regime of day ``t``, a Markov chain with seasonal transition matrix ``A(t)``. Given the regime and the previous days ``H_t``, the occurrence at station ``j`` is

```math
Y_t^j \mid Z_t = k, H_t = h \sim \mathrm{Bernoulli}\big(p_{k,j,h}(t)\big),
```

where ``p_{k,j,h}(t)`` is a logistic function of a trigonometric polynomial of the day of the year ``t``, independent of the other stations given ``Z_t``. A rain amount ``R_t^j`` on a wet day follows the seasonal mixture of the `Mixture` of station ``j`` and regime ``k``, and the wet stations are coupled by a Gaussian copula with correlation matrix ``\Sigma_k``.

```@raw html
<img src="https://github.com/dmetivie/StochasticWeatherGenerators.jl/assets/46794064/5fe1d677-877d-4fd5-83ac-29d30f728ca5" width="95%" alt = "Schematic of the Autoregressive Seasonal Hidden Markov Model"/>
```

### Regimes

The regimes come from `Regimes`:

- `Regimes(; K = 4, season = 1, ...)` estimates the HMM by EM on the occurrence, then decodes the regime of every day with the Viterbi algorithm. `RegimeHMM(K = 2:6)` selects `K` by the BIC of this first stage.
- `Regimes(pretrained(:france10_K4_d1_m1))` freezes the regimes of the paper: they are not estimated again, and the occurrence is reused when the stations and the memory are those of the file.
- `Regimes(hmm, path)` takes the regimes of an HMM of [SmoothPeriodicStatsModels](https://github.com/dmetivie/SmoothPeriodicStatsModels.jl) and a decoded path, for example its spatial HMM ([`SmoothARPeriodicHMMSpatial`](@extref SmoothPeriodicStatsModels.SmoothARPeriodicHMMSpatial)), as in the [spatial tutorial](../examples/tuto_paper_HMMspatial.md). Models with a memory per station ([`SmoothsARPeriodicHMM`](@extref SmoothPeriodicStatsModels.SmoothsARPeriodicHMM)) are used this way.
- `NoRegimes()` is a model without regimes.

### Estimation

`TwoStage()` fits the occurrence HMM, decodes the regimes and fits each block given the decoded regimes, the plug-in estimation of the paper. The likelihood of the generator is a plug-in one (`likelihood_kind(g) == :plugin`), and `bic(g; by = :block)` gives the BIC of each block, to compare seasonal degrees or memories.

### RegimeHMM assumptions and limitations

- The stations are independent given the regime: dense station networks may violate this.
- The cost is ``\mathcal{O}(S)`` in the number of stations and ``\mathcal{O}(K^2)`` in the number of regimes.
- Extremes can challenge the stability and the identifiability of the regimes.
- The trade-off is between interpretability and spatial resolution: this model is made to study climate variability over large regions.

See the [tutorial of the paper](../examples/tuto_paper.md), which is also the supplementary material of [2025_gobet_InterpretableSeasonalMultisite](@cite), and the [multivariable tutorial](../examples/tuto_add_station_variable.md).
Some elements of the paper (model selection, regime illustrations, comparison with climate models) are not in the tutorial, to limit the runtime of the documentation.

## `WGEN`: multisite latent Gaussian rain occurrence

[`WGEN`](@ref) is the model proposed in [1998_wilks_MultisiteGeneralizationDaily](@cite) and extended to Markov chains of order 4 in [2009_srisrikanthan_NestedMultisiteDaily](@cite).

!!! warning "WGEN model"
    In the literature, the name WGEN refers to different models, for example to [1981_richardson_StochasticSimulationDaily](@cite).

### WGEN model

The occurrence at each station is a Markov chain of order `p`, with transition probabilities estimated for each month (`season = Monthly()`). The chains are coupled by a latent Gaussian vector: in month ``m``, ``Y_t^j = 1`` if ``W_t^j \le \Phi^{-1}\big(p_j(h_t^j, m)\big)``, where ``p_j(h, m)`` is the probability of rain at station ``j`` after the history ``h``, and ``W_t \sim \mathcal{N}(0, \Omega_m)``. The correlation matrices ``\Omega_m`` are fitted by moment matching: they are those for which the simulated correlations of the occurrences equal the observed ones (`MomentMatching()`).

- `WGEN(order = p)` sets the order of the chains.
- `WGEN(amount = Mixture(Exponential, 2))` adds wet-day amounts, independent between stations.
- `WGEN(copula = nothing)` simulates the stations independently.
- `WGEN(counting = :legacy)` reproduces the transition counts of version 1, which join the days of a month across years.

### WGEN assumptions and limitations

- The cost of the copula is ``\mathcal{O}(S^2)`` in the number of stations, which makes it less suitable for dense networks.
- There are no hidden states or regimes, and time and space are fitted separately: it is made for small regions.
- `likelihood_kind(g)` is `:none`: the model has no likelihood to select the order with.

```@example rain
using StochasticWeatherGenerators, DataFrames, Dates

obs = example_data(:france10_rr)
three = parse.(Int, pretrained(:france10_K4_d1_m1).stations[1:3])
obs = obs[obs.STAID .∈ Ref(three) .&& Date(1980) .<= obs.DATE .<= Date(2009, 12, 31), :]

g = fit(obs, WGEN(order = 1); seed = 1, verbose = false)
expand(spec(g)) # WGEN written as the blocks it is made of
```

## Deferred models

Each model that these pages used to list as a to-do has a place in the architecture: a slot or a protocol of the blocks that is reserved now and filled by an additive 2.x release, so that the models above do not change. The full catalogue is in [`docs/design/00-plan.md`](../design.md) (section 4.3).

| Former to-do | Deferred item | Extension point |
|---|---|---|
| Censored latent Gaussian models: occurrence and amounts from one latent Gaussian field [2020_vaittinadaayar_SpacetimeSimulationPrecipitation, 2009_ailliot_SpaceTimeModelling](@cite) | A censored latent Gaussian class, built on a generic zero atom (`Hurdle(...; zeros = Censored())`) | A new class `…CensoredGaussian` on a new block type; part addressing and constrained sampling `draw!(...; lower, upper)` of the dependence protocol |
| A GWEX-like amount layer [2018_evin_StochasticGenerationMultisite](@cite) (with EGPD margins) | The codepaper model with EGPD margins | A new family for `SmoothDistribution` (SPSM 5.x), in the `amount` slot; marginal access `cdf`, `quantile` and `pit` on the fitted marginal blocks |
| Fit the monthly Markov chain by other criteria (sum the likelihood of each month, or fit each month of each year and take the mean or the median) | Typed seasons and estimators | A typed `season` (`Monthly()`, `Seasons(...)`, a basis) and the dependence-estimator protocol (`AbstractDependenceEstimator`) |
| Model selection for `WGEN` | A composite likelihood of the copula | The `likelihood_kind` trait (`:composite`) and the dependence-estimator protocol |
| Local memory per station in the regime HMM | Models with a memory per station through the regimes | `Regimes(hmm, path)` with a `SmoothsARPeriodicHMM` today; a per-station `memory` in `Occurrence` is a new keyword value |
| Another regime model, such as [2021_najibi_IdentifyingWeatherRegimes](@cite) (the model of the author's [repository](https://github.com/cadillac-desert/wgen), to investigate) | Pluggable regime source and chain estimator | A new `AbstractRegimeSource` and the `Regimes` variants; a new class, in the Tier-2 protocol of [Core](../api/core.md) |
| A copula without the rule that the last regime is independent; non-Gaussian copulas | A keyword value of `MultisiteGaussian`; copulas of Copulas.jl | `independent`; a new `AbstractDependence` subtype |
| Estimation with soft weights instead of the Viterbi plug-in | `TwoStage(decode = Posterior())` and a joint EM | The estimation slot of `RegimeHMM` and the `scope` trait of the blocks |
| Spatial regime HMM with conditional space-time fields | The codepaper model `SpatialRegimeHMM` | `…SpaceTime` and `…SpatialHMM`; usable today through `Regimes(hmm, path)` |

The rewrite of the Markov chain simulation, a former to-do of `WGEN`, is done: every model simulates block by block, in parallel over members.

## References

```@bibliography
Pages = ["rain.md"]
```
