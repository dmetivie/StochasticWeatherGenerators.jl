# Changelog

## [1.1.0] - Unreleased

### Changed before the first release
These changes supersede the names below.
- The estimators left the models for the algorithm `TwoStage(; regimes, decode = Viterbi(), blocks...)`, whose block
  entries mirror the slots of the block, as `RR = (occurrence = OccurrenceFit(…), amount = (tail = MaximumLikelihood(…),),
  dependence = …)`. `default_estimator`, `accepts_estimator` and `check_estimator` check the tree when the fit
  starts. The estimators are `BaumWelch`, `SpatialEM`, `OccurrenceFit`, `MixtureEM`, `MaximumLikelihood`, `AR1Fit`,
  `LogitLeastSquares`, `PairwiseRank`, `PearsonResiduals` and `MomentMatching`.
- `Regimes(; K::Int, season, order_by, ref_station, emission = Independent())`: no range of `K`, `criterion`, `init`,
  `em` or `additional_loss`. `Spatial(; range0, season, distances)`: the settings of the EM are those of `SpatialEM`, and
  `finish` is `Chain(SpatialEM(…), DirectLoglikelihood(…))`. `ProductGenerator` and `RegimeHMM` have no `estimation`.
- `copula` is `dependence` everywhere. `marginal(g, var; station, regime = 1, t)`; `curve(g, :TX, :mean)`.
- `inputs` take `v => q` for any quantity that the producer derives (`derived_quantities`, `fitted_quantity`).
- `Shrink(λ; extra)` replaces `shrinkage` and `harmonic_shrinkage`. `TailGuard(; ξmax = 0.5, p = 1e-4, qmax = 1000.0)`,
  given as `MaximumLikelihood(guard = TailGuard())`, lists the tail cells beyond it in `fitinfo(g).flags` with a
  warning; there is no guard by default.
- The fitted occurrence is a `PeriodicOccurrenceParams`, a `DelegatedOccurrenceParams` or a `MonthlyOccurrenceParams`.
- `draw!(rng, x, θ; regime = 1, t = 1, past = nothing, lower = nothing, upper = nothing)` is the one signature of the
  latent draws.
- `scope`, `logdensities!`, `latent_past`, `LatentAR1`, `Posterior`, `StateScope` and `EdgeScope` are internal.
- The months and seasons are read on the period index `period(Leap366())`, and a saved block records its period.
- `TwoStage(decode = Posterior())` (`Posterior` is not exported) fits a `Rain` block with the posterior probabilities of
  the regimes as weights: the occurrence of the regimes, a `Spliced` amount without a pool, no dependence. Its
  block log-likelihood is the expected complete one (`objective = :complete`). Experimental: on 37 stations of
  France it did not improve the held-out log-likelihood of the amounts over Viterbi with `Shrink(10)`.

### Added
- `Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)`, groups of calendar months that may wrap the year, with
  validation (each month in exactly one group), `season_of_index(s, t)`, the group of a period index of the 366-day
  index, runnable `show`, `==`, `hash` and persistence. The blocks still refuse it with "not available".
- `season_basis(season, T = 366)` (public), the time-varying-parameters basis of a season value: an integer degree is the
  trigonometric basis (`0` the constant), `Seasons(…)` and `Monthly()` are the indicator of the group or month of the
  period index (`T = 366` only), a basis is returned as is and a `NamedTuple` maps over its values.
- Spliced amounts for `Rain`: `Spliced(body, tail; at, weight)` is a body on `[a, at]` with a seasonal probability and a
  seasonal tail above `at`; `Seasonal(F; …)` is a distribution family with trigonometric parameters fitted by maximum
  likelihood, `SeasonalProbability` with the estimators `LogitLeastSquares` and `MaximumLikelihood` is the probability of
  the body, and `CurveTarget(name; target, scale, weights)` is an `additional_loss` that pulls a seasonal parameter
  towards a target. `EGPD` and `SplicedDistribution` are the laws.
- `Spatial(; R0, QMC_m, tdist, maxiter, maxiters_R, tol, QMC_E, robust, season, distances, solver, finish)`, the
  emission of `Regimes(emission = Spatial())` that ties the stations by a latent Gaussian field; `Regimes` takes a
  `SmoothARPeriodicHMMSpatial` as `init` with it. `finish = DirectLoglikelihood(; maxiters, rounds)` (SPSM after
  4.2.0) maximizes the loglikelihood of the HMM in all its coefficients after the EM, or in its place with
  `maxiter = 0`; the loglikelihood of the regimes, and so their BIC and ICL, is then its fixed quasi-Monte-Carlo
  estimate. A `Spatial` saved without `finish` loads with none.
- The amount-dependence protocol, so that a package can supply the dependence between the amounts of the stations of a
  `Rain` block: `amount_dependence`, `needs_pdry`, `check_amount_dependence`, `fit_amount_dependence`,
  `simulate_amount_levels!`, `dependence_likelihood_kind`, `dependence_capabilities`, `dependence_correlation`,
  `fit_solver`, with the data carriers `AmountFitData` and `AmountSimData`. `Rain(copula = x)` accepts any `x` with
  `amount_dependence(x) == true`.
- `Unsaved` and `encode_solver`, the placeholder of a solver that is not saved with a generator.
- Fit and simulation of `Spliced` amounts: one fit per station and regime, the probability of the body by
  `MaximumLikelihood` (the default, Newton's method from the fit of the station with the regimes pooled, as the paper
  code at `d025421`) or `LogitLeastSquares`, the tail by `Seasonal` from a pooled start (`pooled_maxiters`) or from
  `init`, a cell with fewer than two wet amounts taking the fit of its station. `Seasonal(EGPD)` rescales the solver
  tolerances to the sum of the log-likelihood (`tolerance_scale = :sum`), so that its Nelder-Mead fit follows the
  iterations of the paper code. The functions of the paper code `rain_distributions`, `fit_egpd`, `fit_rain_margins`,
  `fit_small_rain_probability` and `MixedUniformEGPD` are in the module, not exported. `marginal` returns the cached
  `SplicedDistribution`.
- Shrinkage toward the pooled fit of the station, as in the paper code at `d025421`: `Seasonal(…; shrinkage = λ,
  harmonic_shrinkage = (ξ = w,))` adds `λ‖θ - θ_pooled‖²` to the loss of each regime, `w` more on the harmonics of `ξ`
  (it needs `pooled_maxiters`), and `SeasonalProbability(shrinkage = λ)` subtracts it from the loglikelihood of the
  probability of the body. Both are 0 by default, the fit of the paper.
- `Regimes(starts = n)`: the HMM with independent stations is fitted from `n` random starts of its `SliceEM` init, drawn
  in turn from the stream of the fit, and the one of largest loglikelihood is kept (also before a `Spatial` emission).
  The default, 1, is a single start as before.
- Learned spatial regimes: `Regimes(K; emission = Spatial(…))` fits the HMM with independent stations from `init`, builds
  the spatial HMM from it (initial range `R0`, ranges of the degree of the regimes unless `Spatial(season = …)`) and runs
  the spatial EM with the quasi-Monte-Carlo estimates seeded from the stream of the fit, so that the result does not
  depend on the number of threads. A `SmoothARPeriodicHMMSpatial` as `init` skips the independent stage. The regimes
  are ordered by wetness with their ranges, decoded by the Viterbi path of the spatial HMM from the stream
  `"regimes/viterbi"`, and reused as the spatial occurrence of the `Rain` block. `fitinfo(g).history.regimes` carries
  `best_iteration`, `logtots` and `independent`, and `likelihood_kind` is `:mc_noisy`.
- `Rain` fits and simulates its copula through the amount-dependence protocol; the Gaussian copula and independent
  amounts draw as before, bit for bit. A dependence with `needs_pdry` receives the dry probabilities of the occurrence
  (`dry_probability`, also for memory above 1 and monthly tables) in the fit and in the simulation, where they are
  stored in `out.derived[:pdry]`. A Bool occurrence given as noise is the occurrence itself, also for a spatial one.
  `Rain` resolves with `check_amount_dependence`.
- `pit(d::AmountFitData; ties, rng, resolution)` and `pit(g, v[, data]; ties, rng, resolution)` return the probability
  integral transform of the wet amounts of a Rain block; `ties = :jitter` breaks the ties of rounded amounts of a
  `Spliced` body with `spread_small_amounts`.
- Persistence: generators with `Spliced` amounts and with spatial regimes, learned or frozen, are saved and loaded (the
  spatial HMM with its distances and quasi-Monte-Carlo budget). Solvers and automatic-differentiation backends of the
  specs are saved as an `Unsaved("NelderMead()")` placeholder: a loaded generator simulates as usual and refitting it
  throws until the solver is passed again. Distributions of `Uniform`, `EGPD` and `Bernoulli` and a `CurveTarget` are
  saved as fields; generators saved without the regime emission load with independent stations, and those saved without
  `starts` or the shrinkage load with one start and no shrinkage.
- Read-outs: `curve(g, v, :κ | :σ | :ξ | :splice; station)` for a spliced amount, `correlation(g, v; lag)` for a dependence
  in time, and `aic`/`aicc`/`bic` refuse a block with a composite likelihood.
- `NearestSites(; min_values = 50, dry_fraction = 0.8, maxdist = Inf)` (exported, re-exported by the umbrella), the
  pooling of the dry cells of a margin: a cell with at least `dry_fraction` of its values at or below its lower bound and
  fewer than `min_values` above it adds the values above the bound of its nearest sites, in order of distance and on the
  same days, until it has `min_values`, from sites at most `maxdist` away (km, or the unit of X and Y for projected
  data). Validated, printed as runnable code, `==`, `hash` and saved. `pooled_values(pool, X, s, days, above,
  distances)` (public) is the rule, which the margins of MSTWeatherGen call as well.
- `Mixture(…; pool)` and `Spliced(…; pool)`: with `pool = NearestSites(…)` a (regime, station) cell that meets the rule is
  fitted on its wet amounts and those of its nearest stations on the days of the regime, each at the period index of its
  day (both the probability of the body and the tail of a `Spliced` law); the occurrence, the number of observations and
  the log-likelihood stay the station's own, and a cell that still has fewer than two amounts takes the fit of its
  station as before. The default, `pool = nothing`, is the fit as before, bit for bit, and specs saved without `pool`
  load with it. `RainParams.amount_npooled[k, s]` records the number of stations each cell was fitted on (1 for its
  own only; `nothing` without `pool`), and is saved.

### Changed
- `Rain` takes `amount = Spliced(…)` besides `Mixture(…)`; its likelihood kind and capabilities follow its dependence.
- `past` holds observations only: a date is no longer accepted (it read the training data and the decoded regime of that
  day), and `simulate_regimes!` always draws the first regime from the climatological frequency at the first period
  index, unless `given` imposes the path.
- Faster simulation and fits, with the same numbers bit for bit: `BlockOutput` is parametric in its values, the per-day
  loops of `Temperature`, `Rain` (occurrence and amount levels) and `Difference` run in functions of concrete types, the
  correlated normals of `MultisiteGaussian` are drawn without allocating (same random stream), the amounts of a
  `Mixture` are fitted on threads, and moment matching draws all its normals in the order of the pairs, then solves the
  pairs on threads. The results do not depend on the number of threads.

### Fixed
- A `Mixture` cell that falls back to the fit of all regimes (fewer than two wet amounts) counted the wet amounts of its
  station a second time in `amount_nobs` and `amount_loglik`; it now scores its own amounts with that fit.
- `MultisiteGaussian(independent = :last)` with `by = :month` or `:pooled` made the last group independent without a
  word; it is refused, as is an `independent` index outside the groups of the fitted dependence.
- `Spliced(…; pool)` refused a station with fewer than two wet days before pooling, while `Mixture(…; pool)` fitted it
  from its neighbours; with a pool, only a cell that still falls back to its station is refused.
- `Spliced` refuses a body whose parameters are not `Float64` (a `Float32` lower bound of 0.1 left the amounts of 0.1
  out).
- `Mixture` refuses a single component at construction (it could not be fitted).
- The `Occurrence` takes the fit of all regimes for a regime with fewer than two days, as the other blocks do, not only for
  a regime without days.
- A `past` with a missing value in a variable that no block with memory reads (a variable of the data that is not
  simulated, or a `Difference`) no longer refuses the simulation.
- A `Rain` block without amounts under another name than `RR` reads its own observed past, as `RR` does.
- `Regimes(emission = Spatial())` on a single station is refused when resolved, not after the independent fit.
- A `NamedTuple` season is kept in the order of the parameters, so that equal specs are `==` with equal hashes.
- `transitions(g)` returns a copy of the transition matrices that the simulation reads.
- A given HMM as `init` must have the seasons of the fit (`Regimes(season)`, `Occurrence(season)` and, for a spatial
  HMM, `Spatial(season)`): its bases replaced them without a word.

## [1.0.0] - Unreleased

### Added
- Block protocol (`public`, experimental): `AbstractBlock`, `AbstractPart`, `fit_block`, `simulate_block!`, `outputs`,
  `inputs`, `memory`, `scope`, `innovations`, `nparams`, `FitContext`, `BlockSimContext`, `BlockOutput`.
- Spec types: `Regimes`, `NoRegimes`, `FrozenRegimes`, `Rain`, `Occurrence`, `Mixture`, `Variable`, `Temperature`,
  `AR1`, `Difference`, `MultisiteGaussian`, `PairwiseRank`, `PearsonResiduals`, `MomentMatching`, `Monthly`,
  `TwoStage`, `ProductGenerator`, with validation, runnable `show` and field-wise `==` and `hash`.
- Product engine on `AbstractProductClass` (`product`, `expand`, `with_regimes`): resolve-time validation (unique
  outputs, dependency order, cycles, learned regimes need one `Rain`, `independent = :last`), `fit_generator`,
  `simulate_member!`, conditioning on `given` values, and the test hooks `simulate_noise` and `simulate_block_noise`.
- Regime sources: none, frozen from a SmoothPeriodicStatsModels HMM and its path (overlap with the data, `Leap366`),
  learned by Baum-Welch with `K` selected by BIC over a range and regimes ordered by wetness.
- Blocks: `Rain` (occurrence reused from the regimes or refitted given them, seasonal exponential and heterogeneous
  amount mixtures, Gaussian copula by regime, month or pooled), `Variable`/`Temperature` (seasonal AR(1), `clip`,
  Pearson-residual dependence) and `Difference` (Gamma difference coupled to the innovation of its parent).
- `additional_loss` keyword on `Occurrence`, `Mixture`, `Variable`, `Difference` and `Regimes`, passed to the
  SmoothPeriodicStatsModels fits; `aic`/`aicc`/`bic` are refused when it is set.
- Read-outs: `component`, `transitions`, `regime_model`, `decode(g[, data])`, `curve`, `correlation`,
  `bic(g; by = :block)`, `marginal`.
- JSON persistence of generators (`save_generator`/`load_generator`): spec types, coefficients and every cache are
  rebuilt on load; the training data and spatial regimes are not saved.
- Reserved slots that raise "not available": `Seasons`, `LatentAR1`, `ICL`, `Posterior`, node-based seasons,
  structured dependence, soft weights, `curve(…; history = true)`.

### Differences from the legacy implementation
- The residual correlation of AR(1) blocks no longer includes the artificial zero first residual and no longer bridges
  gaps (`cov_ar1`); the regime order of the difference fits follows the regime labels, not the order of the data.
- The AR(1) burn-in starts at the stationary law of the first regime; a regime without observations falls back, with a
  warning, to the fit of all days.
- Amount quantiles of exponential mixtures use a safeguarded Newton-bisection (relative precision 1e-13).
