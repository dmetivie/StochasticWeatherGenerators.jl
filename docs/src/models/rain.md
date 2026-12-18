# Rainfall and regimes

```@contents
Pages = ["rain.md"]
Depth = 3
```

Rain is modelled by the [`Rain`](@ref) block, which two classes of models use: [`RegimeHMM`](@ref), where the rain occurrence also defines the weather regimes, and [`WGEN`](@ref), where it is the only variable.
This page describes the blocks and the two classes, and the [spatial model of the paper](#The-spatial-rain-model-of-the-paper), a `RegimeHMM` with spatial regimes, heavy-tailed amounts and a space-time dependence of the amounts; the functions are in the [Blocks](../api/blocks.md), [RegimeHMM](../api/regimehmm.md), [WGEN](../api/wgen.md) and [SpaceTime](../api/spacetime.md) API pages.

## The `Rain` block

`Rain(; occurrence, amount, copula)` models the rain of every station given the regime of the day.

- **Occurrence** ([`Occurrence`](@ref)): wet or dry, a seasonal Bernoulli chain per station and regime whose probability depends on the previous `memory` days. It is independent between stations given the regime.
- **Amounts** ([`Mixture`](@ref)): the rain of a wet day is a seasonal mixture of distributions per station and regime, by default two exponentials, `Mixture(Exponential, 2)`; `Mixture(Exponential, Gamma)` mixes other families. A [`Spliced`](@ref) law, a uniform body and an `EGPD` tail, is the heavy-tailed alternative of the [paper model](#Spliced-margins).
- **Dependence between stations** ([`MultisiteGaussian`](@ref)): a Gaussian copula on the amounts of the wet stations, one correlation matrix per regime, estimated from pairwise rank correlations (`PairwiseRank()`) and projected on a correlation matrix. With `independent = :last` the driest regime has independent stations. The [conditional rain field](#The-conditional-rain-field) of [SpaceTime](../api/spacetime.md) is the alternative in space and time.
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
- `Regimes(K = 4, emission = Spatial(...))` ties the stations inside each regime by a latent Gaussian field, see the [spatial regimes](#Spatial-regimes) of the paper model.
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

## The spatial rain model of the paper

[Spatio-temporal generation of precipitation using a Hidden Markov Model, extended extreme distributions and conditional Gaussian fields](https://hal.science/hal-05523768/) extends the `RegimeHMM` in three places: the stations are tied inside each regime, the amounts have a heavy tail, and the amounts depend on each other in space and in time.
Each place is a choice of the `Regimes` or of the `Rain` block, so the model is built from the blocks above and is not a new class. The [tutorial](../examples/tuto_paper_rain_field.md) fits it on rain data and compares the four combinations of the next section.

The conditional rain field is in a separate package, `StochasticWeatherGeneratorsSpaceTime`, because it needs heavier dependencies. Load it next to the umbrella:

```julia
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime
```

The other pieces (`Spatial`, `Spliced`, `Seasonal`, `EGPD`, ...) are in `StochasticWeatherGenerators`.

### Four models from two choices

The occurrence is independent given the regime, `Regimes(K = 4)`, or spatial, `Regimes(K = 4, emission = Spatial(...))`.
The amounts are tied by a Gaussian copula, [`MultisiteGaussian`](@ref) (the default of `Rain`), or by the conditional rain field, [`ConditionalField`](@ref StochasticWeatherGeneratorsSpaceTime.ConditionalField). Both take the same spliced margins.

| | Gaussian copula of the amounts | Conditional rain field |
|---|---|---|
| **Independent occurrence** | `g11` | `g12` |
| **Spatial occurrence** | `g21` | `g22`, the model of the paper |

```@example rain_field
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime
using OptimizationOptimJL: NelderMead, LBFGS

margins = Spliced(Uniform(0.1, 1.0),
    Seasonal(EGPD; season = 2, init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(),
             maxiters = 10_000, pooled_maxiters = 5_000,
             additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1));
    at = 1.0, weight = SeasonalProbability(season = 2))

field = ConditionalField(GneitingMatern; lag = 10, ties = :jitter, resolution = 0.1,
    estimator = PairwiseCensored(maxdist = 2 // 3, maxlag = 10, maxiters = 100))

independent = Regimes(K = 4, starts = 5)
spatial = Regimes(K = 4, starts = 5, emission = Spatial(R0 = 500, QMC_m = 30, tdist = 0.3, maxiter = 20, maxiters_R = 100))

g11 = RegimeHMM(regimes = independent, RR = Rain(amount = margins))
g12 = RegimeHMM(regimes = independent, RR = Rain(amount = margins, copula = field))
g21 = RegimeHMM(regimes = spatial, RR = Rain(amount = margins))
g22 = RegimeHMM(regimes = spatial, RR = Rain(amount = margins, copula = field))

[name => likelihood_kind(g) for (name, g) in ("g11" => g11, "g12" => g12, "g21" => g21, "g22" => g22)]
```

`likelihood_kind` is the kind of log-likelihood that a model reports, the weakest of its parts. A spatial occurrence is estimated by quasi-Monte Carlo (`:mc_noisy`), and the conditional field by a pairwise likelihood (`:composite`), for which `aic`, `bic` and `aicc` are not defined.
The block log-likelihood of a model with the field counts the margins only.

The Gaussian copula has one free correlation matrix per regime, fitted on the amounts of the wet stations, and the amounts of two days are independent given the regimes.
The conditional field has the six parameters of a single covariance, which also ties a day to the previous ones, and it is conditioned on the occurrence.

### Spatial regimes

With `emission = Spatial(...)`, the occurrence of the stations given the regime ``k`` is a spatial Bernoulli law. A station keeps its probability ``p_{k,j,h}(t)`` of rain, and the stations are tied by a latent Gaussian vector ``U_t`` whose correlation decreases with the distance ``d_{ij}`` between stations (in km):

```math
Y_t^j = \mathbf{1}\big\{U_t^j \le \Phi^{-1}\big(p_{k,j,h}(t)\big)\big\}, \qquad U_t \sim \mathcal{N}\big(0, \Sigma_k(t)\big), \qquad \Sigma_k(t)_{ij} = e^{-d_{ij}/R_k(t)}.
```

The range ``R_k(t)`` is the exponential of a trigonometric polynomial of the day of the year, one curve per regime.
`Regimes` fits the independent HMM first (with `starts = n`, the best of `n` fits from random starts), starts the spatial HMM from it with the range `R0` (in km), and fits it by a modified EM, where the likelihood is estimated by quasi-Monte Carlo with `QMC_m` points. The range is updated on the pairs of stations closer than `tdist` times the largest distance, and `maxiter` is the number of EM iterations. Then the regimes are decoded with the Viterbi algorithm, as before.
The distances are those of the coordinates of the stations (the columns `LAT` and `LON`), or `Spatial(distances = ...)`.

### Spliced margins

In the regime ``k``, the amount ``R`` of a wet day at the station ``j`` has a uniform body on ``[a, b]``, the rounding of the gauges, and a heavy tail above ``b``. Writing ``p(t)`` for the probability of the body and ``G_t`` for the law of the tail, on the day of the year ``t``:

```math
\mathbb{P}(R \le r) = \begin{cases} p(t)\, \dfrac{r - a}{b - a}, & a \le r \le b, \\[2mm] p(t) + \big(1 - p(t)\big)\, G_t(r - b), & r > b. \end{cases}
```

This is `Spliced(Uniform(a, b), tail; at = b, weight = ...)`. Its parts are:

- **The probability of the body**, `SeasonalProbability(season = 2)`: ``p(t)`` is a logistic function of a trigonometric polynomial of degree `season`. `MaximumLikelihood()`, the default, fits it by maximum likelihood of the daily counts of the amounts at most ``b`` (Newton's method, as the paper code), and `LogitLeastSquares()` by least squares on the logit of the daily proportions. With `MaximumLikelihood()`, each regime starts from the fit of its station with the regimes pooled, and `shrinkage = λ` subtracts ``\lambda \lVert \theta - \theta_{pooled} \rVert^2`` from the loglikelihood of its coefficients ``\theta``.
- **The tail**, `Seasonal(EGPD; season = 2, ...)`: the excess ``R - b`` follows an extended generalized Pareto law, ``G_t(y) = H_{\kappa(t)}\big(F_{\sigma(t),\xi(t)}(y)\big)``, where ``F_{\sigma,\xi}`` is the cdf of the generalized Pareto distribution and ``H_\kappa`` that of a ``\mathrm{Beta}(\kappa, \kappa)`` law truncated to ``[1/32, 1/2]`` and rescaled to ``[0, 1]``. The parameters ``\kappa`` and ``\sigma`` are exponentials of trigonometric polynomials of degree `season`, and ``\xi`` is a logistic one. The extended generalized Pareto distribution is that of [2016_naveau_ModelingJointlyLowa](@cite).
- **The fit**: one fit of the tail by maximum likelihood for each station and regime, from a first fit of the station with the regimes pooled (`pooled_maxiters`). The `EGPD` has no derivative in ``\kappa``, so `solver` is a derivative-free one, `NelderMead()`. `CurveTarget(:κ; target = 1.0, scale = 0.1)` adds the penalty ``\sum_t w_t \big(\kappa(t) - 1\big)^2 / 0.1`` to the loss, where ``w_t`` is the share of the observations of the day ``t``, to pull ``\kappa`` towards 1. `shrinkage = λ` adds ``\lambda \lVert \theta - \theta_{pooled} \rVert^2`` to the loss of each regime, ``\theta_{pooled}`` being the pooled fit of its station, and `harmonic_shrinkage = (ξ = w,)` adds ``w`` more on the harmonics of ``\xi``; both need `pooled_maxiters`. They are 0 by default, the fit of the paper; the paper code tames the tails with ``\lambda = 1`` and ``w = 10``.

A station and regime with fewer than two wet amounts take the fit of the station over all the regimes, with a warning. Amounts between 0 and ``a`` are left out, with a warning.
With `pool = NearestSites()`, a station and regime with at least 80 % of dry days and fewer than 50 wet amounts adds the wet amounts of its nearest stations on the days of the regime until it has 50, for the probability of the body and the tail; its occurrence and its log-likelihood stay its own. [`NearestSites`](@ref) sets the thresholds and the largest distance, and a `Mixture` takes the same `pool`. It is `nothing` by default, the fit of the paper.
The law of a cell is a `SplicedDistribution` that has `cdf`, `quantile` and `logpdf`: `marginal(swg[:RR], s, k, t)` returns it, and [`pit`](@ref StochasticWeatherGeneratorsBlocks.pit) is the probability integral transform of the amounts under it.

### The conditional rain field

The field ties the amounts of the stations in space and in time through the occurrence. On a day ``n``, let ``X_n`` be a Gaussian vector with unit variance, one value per station. Station ``j`` is wet when its value is above the threshold ``\Phi^{-1}(p^{dry})``, where ``p^{dry}`` is the probability that the station is dry given its regime and the previous days, as computed by the occurrence model. Its amount is the quantile of its margin ``F`` at the level that the value reaches above the threshold:

```math
R_n^j = F^{-1}\left(\frac{\Phi(X_n^j) - p^{dry}}{1 - p^{dry}}\right) \quad \text{if } X_n^j \ge \Phi^{-1}(p^{dry}), \qquad R_n^j = 0 \text{ otherwise.}
```

The covariance of the field between the station at distance ``h`` (in km) and the days at lag ``u`` is the Gneiting-Matérn covariance `GneitingMatern`

```math
C(h, u) = \psi(u)^{-(\delta + \beta)}\, M_\nu\!\left(\frac{h}{c\, \psi(u)^{\beta/2}}\right), \qquad \psi(u) = 1 + (u/a)^{2\alpha},
```

where ``M_\nu(x) = \frac{2^{1-\nu}}{\Gamma(\nu)}\, x^\nu K_\nu(x)`` is the Matérn correlation of smoothness ``\nu``. The parameters are ``(c, a, \alpha, \beta, \delta, \nu)``: the range ``c`` in km, the time scale ``a`` in days, ``\alpha`` and ``\beta`` in ``[0, 1]``, ``\delta \ge 0`` and ``\nu > 0``. The variance is fixed to 1.

- **Simulation**: a day is drawn given its `lag` previous days, from a normal law truncated above the threshold at the wet stations and below it at the dry ones. It is slower than a Gaussian copula, and the days are drawn one after the other. This is `sampler = ForwardSampler()`, the default and the sampler of the paper. It ignores the occurrence of the next days. `sampler = GibbsSampler(sweeps = 3)` then redraws each day `sweeps` times, given its `lag` previous and `lag` next days, which brings the field closer to its law given the whole occurrence; each sweep costs about one forward pass.
- **Fit**: the latent field is rebuilt from the observed amounts, ``X = \Phi^{-1}\big(p^{dry} + (1 - p^{dry})\, F(r)\big)`` with ``F(r)`` clamped to ``[10^{-6}, 1 - 10^{-6}]``, and the dry stations are censored below their threshold. `PairwiseCensored` maximizes the pairwise censored likelihood of the pairs of stations at most `maxdist` apart, a fraction of the largest distance, and at most `maxlag` days apart. Its `start`, `lower` and `upper` are those of the paper code, and so is its solver, `LBFGS(linesearch = BackTracking())` with the relative tolerance `reltol = 1e-12`, unless `solver` or `reltol` is given.
- **Ties**: the amounts are rounded, so the small ones are tied. `ties = :jitter` breaks them with a uniform jitter of step `resolution` (0.1 mm) before the field is rebuilt. It needs `Spliced` amounts.
- `ConditionalField(GneitingMatern(1.0, c, a, α, β, δ, ν))` uses a given covariance and does not fit it.
- **Regimes and seasons**: by default the covariance is the same on every day, as in the paper. With `by = :regime` each regime has its own, and with `season = d` each parameter ``\theta`` is a trigonometric curve of degree ``d`` in the day of the year, ``\theta(t) = \mathrm{link}^{-1}(B(t)\,\beta)``, mapped onto `[lower, upper]` of the estimator, like the parameters of the regimes and of the margins. The two combine: `ConditionalField(season = 2, by = :regime)` gives each regime a seasonal covariance. A pair of days is scored with the covariance of its later day, so the likelihood splits by regime and each regime is fitted apart, starting from the constant fit of all the days. A regime without days takes the fit of all the days. Day ``n`` is drawn with the covariance of its own regime and day of the year. At a change of regime, `switch = :carryover` (the default) keeps the previous `lag` days as they are; `switch = :transport` first moves them by the optimal transport map between the laws of `lag` consecutive days under the two regimes, taken at the nearest of 12 days of the year. The Gibbs sweeps redraw each day with the covariance of that day, an approximation when the covariance changes. `correlation(swg, :RR; regime = k, month = m, lag = u)` reads the covariance on the 15th of month `m`, and [`structure`](@ref StochasticWeatherGeneratorsSpaceTime.structure)`(swg[:RR].copula, k, t)` returns it on any day.

### Fitting the paper model

`fit` takes the data first. The solver given to `fit` is the one of the regimes. The margins use the solver of their specification, `NelderMead()` above, and the covariance that of `PairwiseCensored`, the paper's by default.

```julia
using LineSearches: BackTracking

swg = fit(obs, g22; solver = LBFGS(linesearch = BackTracking()), seed = 0)
sims = simulate(swg, 2010:2019; nsim = 10, seed = 1)
```

The read-outs of the fitted generator are:

| Call | Returns |
|---|---|
| `curve(swg, :RR, :κ; station, regime)` (also `:σ` and `:ξ`) | the seasonal parameter of the tail |
| `curve(swg, :RR, :splice; ...)` | the probability ``\mathbb{P}(R \le b \mid \text{wet})`` of the body |
| `curve(regime_model(swg), :R)` | the ranges ``R_k(t)`` of the spatial regimes |
| `swg[:RR].copula.structure` | the fitted `GneitingMatern` |
| `correlation(swg, :RR; lag = u)` | the ``D \times D`` covariance of the field at the time lag `u` |
| `marginal(swg[:RR], s, k, t)` | the `SplicedDistribution` of a cell |
| [`pit`](@ref StochasticWeatherGeneratorsBlocks.pit)`(swg, :RR; ties = :jitter)` | the dates and the probability integral transform of the wet amounts |

`marginal` and `pit` are `public`, not exported: write `StochasticWeatherGeneratorsBlocks.pit`.
`save_generator` saves the fitted generator, field included. The solvers are saved as placeholders (`Unsaved`): a loaded generator simulates as usual, and fitting its specification again needs the solver again.

### Paper model assumptions and limitations

- The fit is long. The spatial EM, the tails of every station and regime, and the pairwise likelihood are each costly, and the tutorial runs a reduced version of the paper.
- The pairwise likelihood is flat in some directions: the covariance can end on a bound of `lower` or `upper`, and its estimate changes from one data set to another.
- The spatial occurrence and the field need the distances between stations: the columns `LAT` and `LON`, or `distances = ...`.
- A model with the field has a composite likelihood, so `aic`, `bic` and `aicc` are not defined for it. They are also refused when a part is fitted with an `additional_loss`, as the `CurveTarget` of the margins above.
- The field and the spatial occurrence are `Rain` and `Regimes` choices: the other variables are modelled given the regimes as in the `RegimeHMM`.

See the [tutorial](../examples/tuto_paper_rain_field.md), which fits `g22`, compares the four models and runs a simulation study.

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
| Fit the monthly Markov chain by other criteria (sum the likelihood of each month, or fit each month of each year and take the mean or the median) | Typed seasons and estimators | A typed `season` (`Monthly()`, `Seasons(...)`, a basis) and the dependence-estimator protocol (`AbstractDependenceEstimator`) |
| Model selection for `WGEN` | A composite likelihood of the copula | The `likelihood_kind` trait (`:composite`) and the dependence-estimator protocol |
| Local memory per station in the regime HMM | Models with a memory per station through the regimes | `Regimes(hmm, path)` with a `SmoothsARPeriodicHMM` today; a per-station `memory` in `Occurrence` is a new keyword value |
| Another regime model, such as [2021_najibi_IdentifyingWeatherRegimes](@cite) (the model of the author's [repository](https://github.com/cadillac-desert/wgen), to investigate) | Pluggable regime source and chain estimator | A new `AbstractRegimeSource` and the `Regimes` variants; a new class, in the Tier-2 protocol of [Core](../api/core.md) |
| A copula without the rule that the last regime is independent; non-Gaussian copulas | A keyword value of `MultisiteGaussian`; copulas of Copulas.jl | `independent`; a new `AbstractDependence` subtype |
| Estimation with soft weights instead of the Viterbi plug-in | `TwoStage(decode = Posterior())` and a joint EM | The estimation slot of `RegimeHMM` and the `scope` trait of the blocks |

The rewrite of the Markov chain simulation, a former to-do of `WGEN`, is done: every model simulates block by block, in parallel over members.

The model of the paper is done too: EGPD margins in the `amount` slot, the spatial regime HMM as `Regimes(emission = Spatial(...))`, and the conditional space-time field as a dependence of the amounts. See [the spatial rain model of the paper](#The-spatial-rain-model-of-the-paper). The EGPD margins also fill the former to-do of a GWEX-like amount layer [2018_evin_StochasticGenerationMultisite](@cite).

## References

```@bibliography
Pages = ["rain.md"]
```
