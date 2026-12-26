# Rainfall and regimes

```@contents
Pages = ["rain.md"]
Depth = 3
```

Rain is modelled by the [`Rain`](@ref) block, which two classes of models use: [`RegimeHMM`](@ref), where the rain occurrence also defines the weather regimes, and [`Wilks1998`](@ref), where it is the only variable.
This page describes the blocks and the two classes, and the [spatial model of the paper](#The-spatial-rain-model-of-the-paper), a `RegimeHMM` with spatial regimes, heavy-tailed amounts and a space-time dependence of the amounts; the functions are in the [Blocks](../api/blocks.md), [RegimeHMM](../api/regimehmm.md), [Wilks](../api/wilks.md) and [SpaceTime](../api/spacetime.md) API pages.
The blocks say what the model is; how each part is estimated is the algorithm given to `fit`, described in [Fitting: models and algorithms](../fitting.md).

## The `Rain` block

`Rain(; occurrence, amount, dependence)` models the rain of every station given the regime of the day.

- **Occurrence** ([`Occurrence`](@ref)): wet or dry, a seasonal Bernoulli chain per station and regime whose probability depends on the previous `memory` days. It is independent between stations given the regime.
- **Amounts** ([`Mixture`](@ref)): the rain of a wet day is a seasonal mixture of distributions per station and regime, by default two exponentials, `Mixture(Exponential, 2)`; `Mixture(Exponential, Gamma)` mixes other families. A [`Spliced`](@ref) law, a uniform body and an `EGPD` tail, is the heavy-tailed alternative of the [paper model](#Spliced-margins).
- **Dependence between stations** ([`MultisiteGaussian`](@ref)): a Gaussian copula on the amounts of the wet stations, one correlation matrix per regime. With `independent = :last` the driest regime has independent stations. The [conditional rain field](#The-conditional-rain-field) of [SpaceTime](../api/spacetime.md) is the alternative in space and time.
- **Seasonality**: `season` is the degree of the trigonometric expansion of each seasonal parameter (an integer, or a `NamedTuple` with a degree for each parameter, `0` being constant), so a year is fitted at once rather than month by month.

```julia
Rain(occurrence = Occurrence(memory = 2, season = 2),
     amount = Mixture(Exponential, Gamma),
     dependence = MultisiteGaussian(by = :regime, independent = :last))
```

With `amount = nothing` the block simulates the occurrence only, as the variable `RO`.

The estimators of the block go in the slots `(occurrence, amount, dependence)` of the algorithm `TwoStage`. By default the occurrence is fitted by `OccurrenceFit()`, the mixture by EM, `MixtureEM()`, and the correlations from pairwise rank correlations, projected on a correlation matrix, `PairwiseRank()`:

```julia
alg = TwoStage(RR = (occurrence = OccurrenceFit(), amount = MixtureEM(maxiter = 1000), dependence = PairwiseRank()))
g = fit(RegimeHMM(RR = Rain()), obs, alg)
```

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

- `Regimes(; K = 4, season = 1, ...)` is an HMM of the occurrence with `K` regimes, estimated by EM, `BaumWelch()`, then the regime of every day is decoded with the Viterbi algorithm. `K` is a number: to choose it, fit a model for each `K` and compare their criteria, see [Comparing models](../comparing.md).
- `Regimes(pretrained(:france10_K4_d1_m1))` freezes the regimes of the paper: they are not estimated again, and the occurrence is reused when the stations and the memory are those of the file.
- `Regimes(hmm, path)` takes the regimes of an HMM of [SmoothPeriodicStatsModels](https://github.com/dmetivie/SmoothPeriodicStatsModels.jl) and a decoded path, for example its spatial HMM ([`SmoothARPeriodicHMMSpatial`](@extref SmoothPeriodicStatsModels.SmoothARPeriodicHMMSpatial)), as in the [spatial tutorial](../examples/tuto_paper_HMMspatial.md). Models with a memory per station ([`SmoothsARPeriodicHMM`](@extref SmoothPeriodicStatsModels.SmoothsARPeriodicHMM)) are used this way.
- `Regimes(K = 4, emission = Spatial(...))` ties the stations inside each regime by a latent Gaussian field, see the [spatial regimes](#Spatial-regimes) of the paper model.
- `NoRegimes()` is a model without regimes.

### Estimation

`TwoStage()`, the default algorithm, fits the occurrence HMM, decodes the regimes and fits each block given the decoded regimes, the plug-in estimation of the paper. The settings of the EM are those of its estimator, as in `TwoStage(regimes = BaumWelch(starts = 5, maxiter = 10_000, tol = 1e-3))`, where `starts = 5` keeps the best of five fits from random starts.

The fit reports one likelihood term per part: the regimes, with the hidden states summed out (`:marginal`), and each block given the decoded regimes (`:conditional`). The two objectives do not add up, so `bic(g; by = :components)` gives the BIC of each term, `bic(g; by = :RR)` that of a block, to compare seasonal degrees or memories, and `bic(g; by = :regimes)` and `icl(g)` those of the regimes. See [Comparing models](../comparing.md).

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

The models hold the laws:

```@example rain_field
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime
using OptimizationOptimJL: NelderMead, LBFGS

margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0, weight = SeasonalProbability(season = 2))
field = ConditionalField(GneitingMatern; lag = 10, ties = :jitter, resolution = 0.1)

independent = Regimes(K = 4)
spatial = Regimes(K = 4, emission = Spatial(range0 = 500))

g11 = RegimeHMM(regimes = independent, RR = Rain(amount = margins))
g12 = RegimeHMM(regimes = independent, RR = Rain(amount = margins, dependence = field))
g21 = RegimeHMM(regimes = spatial, RR = Rain(amount = margins))
g22 = RegimeHMM(regimes = spatial, RR = Rain(amount = margins, dependence = field))
```

The algorithms hold the estimators of the paper, with the same fits of the tail and of the covariance for the four models:

```@example rain_field
tail = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 10_000,
    pooled_maxiters = 5_000, additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1))
covariance = PairwiseCensored(maxdist = 2 // 3, maxlag = 10, maxiters = 100)

baumwelch = BaumWelch(starts = 5)
spatialem = SpatialEM(init = baumwelch, QMC_m = 30, pair_fraction = 0.3, maxiter = 20, maxiters_R = 100)

alg11 = TwoStage(regimes = baumwelch, RR = (amount = (tail = tail,),))
alg12 = TwoStage(regimes = baumwelch, RR = (amount = (tail = tail,), dependence = covariance))
alg21 = TwoStage(regimes = spatialem, RR = (amount = (tail = tail,),))
alg22 = TwoStage(regimes = spatialem, RR = (amount = (tail = tail,), dependence = covariance))
```

Each fit reports a likelihood term for the regimes and one for the block `RR`, read in `fitinfo(g).likelihood`. The spatial regimes are a `:marginal` term computed by quasi-Monte Carlo (numerics `:mc`), and with the conditional field the term of `RR` is a pairwise likelihood (`:composite`), for which `aic`, `bic` and `aicc` are not defined; the `CurveTarget` of the tail makes the term of `RR` penalized, which refuses them too. See [Comparing models](../comparing.md).
The block log-likelihood of a model with the field counts the margins only.

The Gaussian copula has one free correlation matrix per regime, fitted on the amounts of the wet stations, and the amounts of two days are independent given the regimes.
The conditional field has the six parameters of a single covariance, which also ties a day to the previous ones, and it is conditioned on the occurrence.

### Spatial regimes

With `emission = Spatial(...)`, the occurrence of the stations given the regime ``k`` is a spatial Bernoulli law. A station keeps its probability ``p_{k,j,h}(t)`` of rain, and the stations are tied by a latent Gaussian vector ``U_t`` whose correlation decreases with the distance ``d_{ij}`` between stations (in km):

```math
Y_t^j = \mathbf{1}\big\{U_t^j \le \Phi^{-1}\big(p_{k,j,h}(t)\big)\big\}, \qquad U_t \sim \mathcal{N}\big(0, \Sigma_k(t)\big), \qquad \Sigma_k(t)_{ij} = e^{-d_{ij}/R_k(t)}.
```

The range ``R_k(t)`` is the exponential of a trigonometric polynomial of the day of the year, one curve per regime.
The estimator `SpatialEM` fits the independent HMM first, by its `init = BaumWelch(starts = n)` (the best of `n` fits from random starts), starts the spatial HMM from it with the range `range0` of `Spatial` (in km), and fits it by a modified EM, where the likelihood is estimated by quasi-Monte Carlo with `QMC_m` points. The range is updated on the pairs of stations closer than `pair_fraction` times the largest distance, with `maxiters_R` iterations of the solver, and `maxiter` is the number of EM iterations. Then the regimes are decoded with the Viterbi algorithm, as before.
`TwoStage(regimes = Chain(SpatialEM(), DirectLoglikelihood()))` then maximizes the loglikelihood of the spatial HMM in all its coefficients at once, on a fixed quasi-Monte Carlo estimate (see [Chains](../fitting.md#Chains)).
The distances are those of the coordinates of the stations (the columns `LAT` and `LON`), or `Spatial(distances = ...)`.

### Spliced margins

In the regime ``k``, the amount ``R`` of a wet day at the station ``j`` has a uniform body on ``[a, b]``, the rounding of the gauges, and a heavy tail above ``b``. Writing ``p(t)`` for the probability of the body and ``G_t`` for the law of the tail, on the day of the year ``t``:

```math
\mathbb{P}(R \le r) = \begin{cases} p(t)\, \dfrac{r - a}{b - a}, & a \le r \le b, \\[2mm] p(t) + \big(1 - p(t)\big)\, G_t(r - b), & r > b. \end{cases}
```

This is `Spliced(Uniform(a, b), tail; at = b, weight = ...)`. Its estimators go in the slots `(tail, weight)` of the `amount` of the algorithm, as in `TwoStage(RR = (amount = (tail = MaximumLikelihood(…), weight = LogitLeastSquares()),))`. Its parts are:

- **The probability of the body**, `SeasonalProbability(season = 2)`: ``p(t)`` is a logistic function of a trigonometric polynomial of degree `season`. Its estimator `MaximumLikelihood()`, the default, fits it by maximum likelihood of the daily counts of the amounts at most ``b`` (Newton's method, as the paper code), and `LogitLeastSquares()` by least squares on the logit of the daily proportions. With `MaximumLikelihood()`, each regime starts from the fit of its station with the regimes pooled, and `MaximumLikelihood(shrinkage = Shrink(λ))` subtracts ``\lambda \lVert \theta - \theta_{pooled} \rVert^2`` from the loglikelihood of its coefficients ``\theta``.
- **The tail**, `Seasonal(EGPD; season = 2)`: the excess ``R - b`` follows an extended generalized Pareto law, ``G_t(y) = H_{\kappa(t)}\big(F_{\sigma(t),\xi(t)}(y)\big)``, where ``F_{\sigma,\xi}`` is the cdf of the generalized Pareto distribution and ``H_\kappa`` that of a ``\mathrm{Beta}(\kappa, \kappa)`` law truncated to ``[1/32, 1/2]`` and rescaled to ``[0, 1]``. The parameters ``\kappa`` and ``\sigma`` are exponentials of trigonometric polynomials of degree `season`, and ``\xi`` is a logistic one. The extended generalized Pareto distribution is that of [2016_naveau_ModelingJointlyLowa](@cite).
- **The fit**: the estimator `MaximumLikelihood(…)` of the tail runs one fit by maximum likelihood for each station and regime, from a first fit of the station with the regimes pooled (`pooled_maxiters`). The `EGPD` has no derivative in ``\kappa``, so its `solver` is a derivative-free one, `NelderMead()`. `additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1)` adds the penalty ``\sum_t w_t \big(\kappa(t) - 1\big)^2 / 0.1`` to the loss, where ``w_t`` is the share of the observations of the day ``t``, to pull ``\kappa`` towards 1. `shrinkage = Shrink(λ; extra = (ξ = w,))` adds ``\lambda \lVert \theta - \theta_{pooled} \rVert^2`` to the loss of each regime, ``\theta_{pooled}`` being the pooled fit of its station, and ``w`` more on the harmonics of ``\xi``; it needs `pooled_maxiters`. There is no shrinkage by default, the fit of the paper; the paper code tames the tails with `Shrink(1.0; extra = (ξ = 10.0,))`.
- **The check**: `MaximumLikelihood(guard = TailGuard())` lists in `fitinfo(g).flags` the cells whose shape ``\xi`` or whose extreme quantile is too large, with a warning. There is no guard by default.
- **Lighter tails**: the defaults are those of the paper, where a regime with few wet days can get a shape ``\xi`` above 0.5 and an extreme quantile of several metres. A constant shape, `Seasonal(EGPD; season = (κ = 2, σ = 2, ξ = 0))`, and a pull of each regime toward the fit of its station, `MaximumLikelihood(…, shrinkage = Shrink(10.0))`, avoid it. On 37 stations of France, fitted on 1973–2007 and scored on the wet amounts of 2008–2023, this option raised the log-likelihood of the held-out amounts by 364 over the paper fit, the cells (station, regime) with ``\xi > 0.5`` went from 75 of 148 to 1, and the level of probability ``1 - 10^{-4}`` of the cells from a median of 554 mm and a largest of 70 832 mm to 92 mm and 1 715 mm. `Shrink(10.0)` alone gave +359 and 9 cells.

```julia
gen = RegimeHMM(regimes = Regimes(K = 4, season = 1),
                RR = Rain(amount = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = (κ = 2, σ = 2, ξ = 0)); at = 1.0,
                                           weight = SeasonalProbability(season = 2))))
alg = TwoStage(RR = (amount = (tail = MaximumLikelihood(solver = NelderMead(), shrinkage = Shrink(10.0),
                                                        additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1)),),))
g = fit(gen, data, alg)
```

A station and regime with fewer than two wet amounts take the fit of the station over all the regimes, with a warning. Amounts between 0 and ``a`` are left out, with a warning.
With `pool = NearestSites()`, a station and regime with at least 80 % of dry days and fewer than 50 wet amounts adds the wet amounts of its nearest stations on the days of the regime until it has 50, for the probability of the body and the tail; its occurrence and its log-likelihood stay its own. [`NearestSites`](@ref) sets the thresholds and the largest distance, and a `Mixture` takes the same `pool`. It is `nothing` by default, the fit of the paper.
The law of a cell is a `SplicedDistribution` that has `cdf`, `quantile` and `logpdf`: `marginal(swg, :RR; station, regime, t)` returns it, and [`pit`](@ref StochasticWeatherGeneratorsBlocks.pit) is the probability integral transform of the amounts under it.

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
- **Fit**: the latent field is rebuilt from the observed amounts, ``X = \Phi^{-1}\big(p^{dry} + (1 - p^{dry})\, F(r)\big)`` with ``F(r)`` clamped to ``[10^{-6}, 1 - 10^{-6}]``, and the dry stations are censored below their threshold. `PairwiseCensored`, the estimator of the `dependence` slot of the algorithm, maximizes the pairwise censored likelihood of the pairs of stations at most `maxdist` apart, a fraction of the largest distance, and at most `maxlag` days apart. Its `start`, `lower` and `upper` are those of the paper code, and so is its solver, `LBFGS(linesearch = BackTracking())` with the relative tolerance `reltol = 1e-12`, unless `solver` or `reltol` is given.
- **Ties**: the amounts are rounded, so the small ones are tied. `ties = :jitter` breaks them with a uniform jitter of step `resolution` (0.1 mm) before the field is rebuilt. It needs `Spliced` amounts.
- `ConditionalField(GneitingMatern(1.0, c, a, α, β, δ, ν))` uses a given covariance and does not fit it: it takes no estimator.
- **Regimes and seasons**: by default the covariance is the same on every day, as in the paper. With `by = :regime` each regime has its own, and with `season = d` each parameter ``\theta`` is a trigonometric curve of degree ``d`` in the day of the year, ``\theta(t) = \mathrm{link}^{-1}(B(t)\,\beta)``, mapped onto `[lower, upper]` of the estimator, like the parameters of the regimes and of the margins. The two combine: `ConditionalField(season = 2, by = :regime)` gives each regime a seasonal covariance. A pair of days is scored with the covariance of its later day, so the likelihood splits by regime and each regime is fitted apart, starting from the constant fit of all the days. A regime without days takes the fit of all the days. Day ``n`` is drawn with the covariance of its own regime and day of the year. At a change of regime, `switch = :carryover` (the default) keeps the previous `lag` days as they are; `switch = :transport` first moves them by the optimal transport map between the laws of `lag` consecutive days under the two regimes, taken at the nearest of 12 days of the year. The Gibbs sweeps redraw each day with the covariance of that day, an approximation when the covariance changes. `correlation(swg, :RR; regime = k, month = m, lag = u)` reads the covariance on the 15th of month `m`, and [`structure`](@ref StochasticWeatherGeneratorsSpaceTime.structure)`(swg[:RR].dependence, k, t)` returns it on any day.

### Fitting the paper model

`fit` takes the model first, then the data and the algorithm. The solver given to `fit` is the one of the parts whose estimator has none, here the regimes. The tail uses the solver of its estimator, `NelderMead()` above, and the covariance that of `PairwiseCensored`, the paper's by default.

```julia
using LineSearches: BackTracking

swg = fit(g22, obs, alg22; solver = LBFGS(linesearch = BackTracking()), seed = 0)
sims = simulate(swg, 2010:2019; nsim = 10, seed = 1)
```

`TwoStage(regimes = Chain(spatialem, DirectLoglikelihood()), RR = …)` ends the fit of the spatial regimes by the direct maximization of their loglikelihood.

The read-outs of the fitted generator are:

| Call | Returns |
|---|---|
| `curve(swg, :RR, :κ; station, regime)` (also `:σ` and `:ξ`) | the seasonal parameter of the tail |
| `curve(swg, :RR, :splice; ...)` | the probability ``\mathbb{P}(R \le b \mid \text{wet})`` of the body |
| `curve(regime_model(swg), :R)` | the ranges ``R_k(t)`` of the spatial regimes |
| `swg[:RR].dependence.structure` | the fitted `GneitingMatern` |
| `correlation(swg, :RR; lag = u)` | the ``D \times D`` covariance of the field at the time lag `u` |
| `marginal(swg, :RR; station, regime, t)` | the `SplicedDistribution` of a cell, `t` a date or a day of the year |
| `fitinfo(swg).likelihood` | the likelihood terms of the regimes and of `RR` |
| `fitinfo(swg).flags` | the cells flagged by a `TailGuard` |
| [`pit`](@ref StochasticWeatherGeneratorsBlocks.pit)`(swg, :RR; ties = :jitter)` | the dates and the probability integral transform of the wet amounts |

`marginal` and `pit` are `public`, not exported: write `StochasticWeatherGeneratorsBlocks.pit`.
`save_generator` saves the fitted generator, field included, with its model and its algorithm. The solvers are saved as placeholders (`Unsaved`): a loaded generator simulates as usual, and fitting its model again needs the solvers again.

### Paper model assumptions and limitations

- The fit is long. The spatial EM, the tails of every station and regime, and the pairwise likelihood are each costly, and the tutorial runs a reduced version of the paper.
- The pairwise likelihood is flat in some directions: the covariance can end on a bound of `lower` or `upper`, and its estimate changes from one data set to another.
- The spatial occurrence and the field need the distances between stations: the columns `LAT` and `LON`, or `distances = ...`.
- With the field, the term of `RR` is a composite likelihood, so `aic`, `bic` and `aicc` are not defined for it. They are also refused for a part fitted with an `additional_loss` or a `Shrink`, as the tail with the `CurveTarget` above.
- The field and the spatial occurrence are `Rain` and `Regimes` choices: the other variables are modelled given the regimes as in the `RegimeHMM`.

See the [tutorial](../examples/tuto_paper_rain_field.md), which fits `g22`, compares the four models and runs a simulation study.

## `Wilks1998`: multisite latent Gaussian rain occurrence

[`Wilks1998`](@ref) is the model proposed in [1998_wilks_MultisiteGeneralizationDaily](@cite) and extended to Markov chains of order 4 in [2009_srisrikanthan_NestedMultisiteDaily](@cite). Its package is `StochasticWeatherGeneratorsWilks`, part of the umbrella.

!!! warning "WGEN"
    This model is often called WGEN, but in the literature the name WGEN refers to different models, for example to [1981_richardson_StochasticSimulationDaily](@cite). The class is named after its article to avoid the confusion.

### Wilks1998 model

The occurrence at each station is a Markov chain of order `p`, with transition probabilities estimated for each month (`season = Monthly()`). The chains are coupled by a latent Gaussian vector: in month ``m``, ``Y_t^j = 1`` if ``W_t^j \le \Phi^{-1}\big(p_j(h_t^j, m)\big)``, where ``p_j(h, m)`` is the probability of rain at station ``j`` after the history ``h``, and ``W_t \sim \mathcal{N}(0, \Omega_m)``. The correlation matrices ``\Omega_m`` are fitted by moment matching: they are those for which the simulated correlations of the occurrences equal the observed ones (`MomentMatching()`).

- `Wilks1998(order = p)` sets the order of the chains.
- `Wilks1998(amount = Mixture(Exponential, 2))` adds wet-day amounts, independent between stations.
- `Wilks1998(dependence = nothing)` simulates the stations independently.
- `fit(Wilks1998(), obs, TwoStage(RR = (occurrence = OccurrenceFit(counting = :legacy),)))` reproduces the transition counts of version 1, which join the days of a month across years.

### Wilks1998 assumptions and limitations

- The cost of the Gaussian dependence is ``\mathcal{O}(S^2)`` in the number of stations, which makes it less suitable for dense networks.
- There are no hidden states or regimes, and time and space are fitted separately: it is made for small regions.
- A `Wilks1998` fit reports no likelihood (`loglikelihood(g)` raises an error): the model has no likelihood to select the order with.

```@example rain
using StochasticWeatherGenerators, DataFrames, Dates

obs = example_data(:france10_rr)
three = parse.(Int, pretrained(:france10_K4_d1_m1).stations[1:3])
obs = obs[obs.STAID .∈ Ref(three) .&& Date(1980) .<= obs.DATE .<= Date(2009, 12, 31), :]

g = fit(Wilks1998(order = 1), obs; seed = 1, verbose = false)
expand(spec(g)) # Wilks1998 written as the blocks it is made of
```

## Deferred models

Each model that these pages used to list as a to-do has a place in the architecture: a slot or a protocol of the blocks that is reserved now and filled by an additive 2.x release, so that the models above do not change. The full catalogue is in [`docs/design/00-plan.md`](../design.md) (section 4.3).

| Former to-do | Deferred item | Extension point |
|---|---|---|
| Censored latent Gaussian models: occurrence and amounts from one latent Gaussian field [2020_vaittinadaayar_SpacetimeSimulationPrecipitation, 2009_ailliot_SpaceTimeModelling](@cite) | A censored latent Gaussian class, built on a generic zero atom (`Hurdle(...; zeros = Censored())`) | A new class `…CensoredGaussian` on a new block type; part addressing and constrained sampling `draw!(...; lower, upper)` of the dependence protocol |
| Fit the monthly Markov chain by other criteria (sum the likelihood of each month, or fit each month of each year and take the mean or the median) | Typed seasons and estimators | A typed `season` (`Monthly()`, `Seasons(...)`, a basis), a new estimator of the `occurrence` slot of `TwoStage`, and the dependence-estimator protocol (`AbstractDependenceEstimator`) |
| Model selection for `Wilks1998` | A composite likelihood of the occurrence dependence | A `LikelihoodTerm` of objective `:composite` and the dependence-estimator protocol |
| Local memory per station in the regime HMM | Models with a memory per station through the regimes | `Regimes(hmm, path)` with a `SmoothsARPeriodicHMM` today; a per-station `memory` in `Occurrence` is a new keyword value |
| Another regime model, such as [2021_najibi_IdentifyingWeatherRegimes](@cite) (the model of the author's [repository](https://github.com/cadillac-desert/wgen), to investigate) | Pluggable regime source and chain estimator | A new `AbstractRegimeSource`, a new `emission` of `Regimes` (`AbstractRegimeEmission`) with its estimator in the `regimes` slot of `TwoStage`; a new class, in the Tier-2 protocol of [Core](../api/core.md) |
| A copula without the rule that the last regime is independent; non-Gaussian copulas | A keyword value of `MultisiteGaussian`; copulas of Copulas.jl | `independent`; a new `AbstractDependence` subtype |
| Estimation with soft weights instead of the Viterbi plug-in | A posterior decoding of the regimes and a joint EM | The `decode` slot of `TwoStage`, which takes `Viterbi()` only in this version, and blocks fitted on regime weights |

The rewrite of the Markov chain simulation, a former to-do of `Wilks1998`, is done: every model simulates block by block, in parallel over members.

The model of the paper is done too: EGPD margins in the `amount` slot, the spatial regime HMM as `Regimes(emission = Spatial(...))`, and the conditional space-time field as a dependence of the amounts. See [the spatial rain model of the paper](#The-spatial-rain-model-of-the-paper). The EGPD margins also fill the former to-do of a GWEX-like amount layer [2018_evin_StochasticGenerationMultisite](@cite).

## References

```@bibliography
Pages = ["rain.md"]
```
