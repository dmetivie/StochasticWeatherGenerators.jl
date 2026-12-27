# Changelog

All notable changes to this package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow
[Semantic Versioning](https://semver.org/).

## [2.0.0] - Unreleased

**Breaking.** The package is now an umbrella over four packages in `lib/`, and the fitting and sampling code of
version 1 is removed.

### Changed before the first release

These changes come from a design review of 2.0. They supersede the names in the rest of this entry and in the
changelogs of the libraries.

- `fit(model, data, alg = default_algorithm(model); window, seed, solver, verbose)`: the model comes first and the
  algorithm second, as in SciML's `solve(prob, alg)`. The model holds the law, and the algorithm holds every estimator:
  `TwoStage(; regimes, decode, blocks...)` for `RegimeHMM` and `ProductGenerator`, `MSTFit(; covariance, shrinkage)`
  for `MSTWeatherGen`. `Chain(a, b)` runs two estimators of one part in turn, as
  `Chain(SpatialEM(), DirectLoglikelihood())`. `fitalgorithm(g)` is the algorithm with every default filled in; it is
  saved with the generator (file format 2, and files of format 1 are refused).
- The estimators are the algorithm's: `BaumWelch`, `SpatialEM`, `OccurrenceFit`, `MixtureEM`, `MaximumLikelihood`,
  `AR1Fit`, `PairwiseRank`, `PearsonResiduals`, `MomentMatching` and `PairwiseCensored`. `Regimes(K = 2:6, criterion)`
  is removed: compare the models with `bic`, `aic` and `icl`.
- Each part of a fit reports a likelihood term with its objective (`:marginal`, `:conditional`, `:complete`,
  `:composite`) and its numerics (`:exact`, `:mc`, `:approx`). `loglikelihood(g)` totals the terms of one objective
  only, and asks for `by = :components` otherwise; `bic` and `aic` refuse composite and penalized terms. `icl(g)` is the
  integrated completed likelihood of the regimes.
- `WGEN` is `Wilks1998`, in the package `StochasticWeatherGeneratorsWilks`; its `counting` is a keyword of
  `OccurrenceFit`.
- `copula` is `dependence` everywhere; `marginal(g, var; station, regime, t)`; `curve(g, :TX, :mean)`.
- `Shrink(λ; extra)` is the shrinkage of `MaximumLikelihood` and `MSTFit`. `TailGuard(; ξmax, p, qmax)` lists the
  tail cells of a spliced amount with a large shape or quantile in `fitinfo(g).flags`, with a warning; it is off by
  default (`MaximumLikelihood(guard = TailGuard())`).
- Requires SmoothPeriodicStatsModels 4.3 or 5.

### Changed

- `past` holds the past observations only, a table ending the day before the first simulated day; the hidden state of
  the first day is drawn from its law on that day, or imposed with `given`. A date as `past` is an error. The tutorials
  start from the observed days before the first simulated day, or from a burn-in when there are not enough of them.
- The tutorial of `MSTWeatherGen` sets the rain at or below 0.1 mm to 0 before fitting: 0.1 mm is a common wet-day
  threshold, and the resolution of the data.
- Monorepo architecture: `StochasticWeatherGenerators` re-exports
  [`StochasticWeatherGeneratorsCore`](lib/StochasticWeatherGeneratorsCore) (data, `fit`, `simulate`, read-outs,
  persistence, climate indices), [`StochasticWeatherGeneratorsBlocks`](lib/StochasticWeatherGeneratorsBlocks)
  (blocks and the product engine), [`StochasticWeatherGeneratorsRegimeHMM`](lib/StochasticWeatherGeneratorsRegimeHMM)
  and [`StochasticWeatherGeneratorsWGEN`](lib/StochasticWeatherGeneratorsWGEN). Each library has its own tests and
  changelog.
- Class interface: `fit(data, RegimeHMM(...))` and `fit(data, WGEN(...))` return a `FittedGenerator`;
  `simulate(g, dates | years; nsim, seed, ...)` returns a `WeatherSimulation` (a Tables.jl table). Read-outs:
  `curve`, `transitions`, `correlation`, `regime_model`, `decode`, `spec`, `expand`, `bic(g; by = :block)`;
  `save_generator` and `load_generator` replace `JLD.save`. The defaults of `RegimeHMM()` reproduce the model of
  the paper tutorial.
- Requires Julia 1.12. `Copulas`, `NearestCorrelationMatrix`, `NonlinearSolve`,
  `OrderedCollections`, `Random` and `RollingFunctions` are no longer dependencies, and `StatsBase` is a weak
  dependency of the Makie extension. The solver stack (`ForwardDiff`, `Optimization`, `OptimizationOptimJL`,
  `SimpleNonlinearSolve`) is a dependency, so the fits work after `using StochasticWeatherGenerators`.

### Added

- `read_stations(ECA(), ...)` also reads files lying directly in `path`, with or without a `STAID` column, and finds
  the line of the column names when `header` is not given.
- `read_stations(INRAE() | ECA(), ...)`, `pretrained(:france10_K4_d1_m1)` and `example_data(:france10_rr)`.
  `read_stations(MeteoFrance(), ...)` raises an error: that reader is not available.
- Tutorials on the 2.0 API in `examples/v2/`.
- [`StochasticWeatherGeneratorsValidation`](lib/StochasticWeatherGeneratorsValidation) 0.1, re-exported: statistics of
  observed and simulated data (`wet_probability`, `mean_spell`, `region_share_pmf`, ...), `compare`, the scores `crps`,
  `energy_score` and `variogram_score`, and `split_years`.
- [`StochasticWeatherGeneratorsNonParametrics`](lib/StochasticWeatherGeneratorsNonParametrics) 0.1, re-exported:
  `KNNResampler` and `KNNFit`, the multisite k-nearest-neighbour bootstrap.
- The names of the spliced rain amounts and of the spatial emission of
  [`StochasticWeatherGeneratorsBlocks`](lib/StochasticWeatherGeneratorsBlocks) 1.1 are exported: `Spliced`, `Seasonal`,
  `SeasonalProbability`, `LogitLeastSquares`, `MaximumLikelihood`, `CurveTarget`, `EGPD` and `Spatial`, with `Uniform`
  from Distributions. Requires Blocks 1.1.
- `DirectLoglikelihood` of SmoothPeriodicStatsModels is exported: the stage after `SpatialEM` in
  `Chain(SpatialEM(), DirectLoglikelihood())`.
- [`StochasticWeatherGeneratorsSpaceTime`](lib/StochasticWeatherGeneratorsSpaceTime) (`ConditionalField`,
  `PairwiseCensored`, `GneitingMatern`, `ForwardSampler`, `GibbsSampler`) is not a dependency of this package: load it next to it with
  `using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime`. It keeps the nonlinear solvers and the
  Bessel functions out of the load time of `using StochasticWeatherGenerators`. It is in the CI and TagBot matrices, and in
  the test and documentation environments.

### Removed

The functions of version 1 are not kept, and the fitting and sampling code is gone (`src/rain`, `src/AR1`,
`src/temperature`, `src/climate_indices.jl`, `ext/SmoothPeriodicStatsModelsExt`).

| Removed | Replacement |
|---|---|
| `fit_mle_RO`, `fit_mle_RR`, `mix_ini`, `cov_RR`, `cor_RR`, `rand_RR` | `Rain()` block (`Occurrence`, `Mixture`, `MultisiteGaussian`) in `RegimeHMM` |
| `Σ_Spearman2Pearson`, `joint_rain` | `MultisiteGaussian(estimator = PairwiseRank())` |
| `Σ_Kendall2Pearson`, `corTail` | none |
| `fit_AR1`, `cov_ar1` | `Temperature()` or `Variable(Normal; dynamics = AR1())`, with `PearsonResiduals()` |
| `fit_TN`, `cor_groupby`, `cor_groupbyTXTN`, `rand_cond` | `Difference(:TX, Gamma)` |
| `wgen`, `fit_wgen`, `fit_markov_chain`, `fit_Ω`, `simulate_markov_gaussian` | `Wilks1998()` (`MomentMatching()` for Ω) |
| `rand(hmm, ...)`, `rand(ar1s, ...)`, `viterbi(...)` | `simulate(g, ...)`, `decode(g)` |
| `longuest_spell` | `longest_spell` |

### Fixed

- `cov_ar1` bridged gaps and included an artificial first residual.
- The regime labels of the `TN` fit depended on the order of `groupby(:z)`.
- The default start `y₁` of the AR(1) sampler read `σ[1,1]` whatever the first regime.
- `rand(::AR1{<:AbstractMatrix}, N)` threw a `MethodError`.
- WGEN counted transitions across year boundaries.
- The root-finding of the WGEN `Ω` advanced the random number generator, so its objective was noisy. It now uses
  common random numbers.
- `distance_x_to_y` used the longitude of the second station for the first.
- The ECA&D reader passes the comma delimiter: CSV.jl guessed a space for some files and read them into ten columns.

### Documentation

The documentation site is rewritten for version 2: the tutorials of `examples/v2/`, the pages of the models, the data
readers and penalized fits (`additional_loss`), one API page for each of the five packages, a
[migration guide](docs/src/migration.md) with a row for every name exported by SWG 1.3.1, SWG 1.4.0 and
SmoothPeriodicStatsModels 4.1.0 (generated by `docs/migration/make_migration.jl`, checked by `test/migration.jl`), and
a page on the design documents. The tutorials of version 1 in `examples/` are kept as they were.

## [1.4.0] - Unreleased

This version follows [SmoothPeriodicStatsModels.jl](https://github.com/dmetivie/SmoothPeriodicStatsModels.jl)
version 4: the seasonal fits of this package are now fits of its models, and they take the same
conventions. The API of the previous versions is not kept.

### Changed

- Requires SmoothPeriodicStatsModels 4.1 and Julia 1.12.
- Observations are `D × N` matrices, sites in rows and days in columns, in every function:
  `wgen`, `fit_wgen`, `fit_markov_chain`, `fit_Ω`, `simulate_markov_gaussian` and `cov_ar1`.
  The initial condition of `rand(::wgen, ...)` and `simulate_markov_gaussian` is the keyword
  `Y_past` (it was `Y_ini`, as `Y_past` is called in SmoothPeriodicStatsModels), a `D × p`
  matrix, and the simulation it returns is `D × N`. Matrices in the former layout must be
  transposed.
- The fits through SmoothPeriodicStatsModels (`fit_AR1`, `fit_TN`, `fit_mle_RO`, `fit_mle_RR`,
  `cor_groupby`, `cor_groupbyTXTN`) take the optimization algorithm as a `solver` keyword, and
  forward their other keywords to the fit. `cor_groupby` and `cor_groupbyTXTN` no longer
  hard-code Ipopt. The solver stack is a weak dependency of SmoothPeriodicStatsModels: load it
  and the package of your solver, for example
  `using Optimization, SimpleNonlinearSolve, OptimizationOptimJL` and `solver = LBFGS()`.
- `fit_AR1` fits a `SmoothAR1` and returns the evaluated `AR1`. The JuMP-based fit is gone.
- `fit_TN` returns one `TimeVaryingFit` per hidden state instead of a raw solution. `fit(t)` is
  the `Gamma` of day `t`, and `coef` and `curve` read its coefficients.
- `rand_cond` reads the marginal of each hidden state from `θ_uni[k](t)`, which is what `fit_TN`
  returns, instead of rebuilding a `Gamma` from a coefficient vector.
- `mix_ini` returns a `SmoothSeasonalMixture` instead of the tuple `(mixtures, θ_al0, θ_Y0)`,
  and `fit_mle_RR` fits it with `SmoothPeriodicStatsModels.fit_mle`. Its `silence` and
  `warm_start` keywords are gone. The degree is read off the length of `θσ10`.
- `joint_rain`, `Σ_Spearman2Pearson`, `Σ_Kendall2Pearson` and `corTail` take `dims`, as
  `Statistics.cor` does. The default `dims = 1` is the layout they had. A `cor_method` passed to
  the correlation functions of the rain amounts is called as `cor_method(M; dims = 2)`, so it
  must accept `dims`.
- `monthly_agg(df, col)` returns one row per calendar year from the first to the last year of
  `df`, with `missing` for the months it does not contain. It used to stack the years it found,
  which shifted the rows or threw a `DimensionMismatch` when the first or last year was
  incomplete. The keyword is `matrixform`; the misspelled `maxtrixform` still works.
- `VCX3(y, idxs; nb = 3)` takes `nb` as a keyword, as `VCX3(df)` already did. `VCX3(y, idxs, nb)`
  still works.
- `simulate_markov_gaussian` and `rand(::wgen, ...)` do not modify `Y_past` anymore, and accept
  years that are not consecutive.

### Added

- A random number generator can be given first to `rand(::wgen, ...)`, `fit_wgen`, `fit_Ω`,
  `simulate_markov_gaussian`, `rand_RR` and `rand_cond`. Without one they use the global
  generator, as before.
- Plot functions, defined when Makie is loaded (`MakieExt`): `errorline`, `errorscatter`,
  `errorlinehist`, `errorscatterhist` and their `!` forms. `map_with_stations` is defined when
  GeoMakie and NaturalEarth are loaded as well (`GeoMakieExt`). Called without a backend, they
  point to the package to load.
- `init` in `fit_AR1`, the starting point of the fit as in `SmoothAR1`. By default it is read
  off the data: from the zero start, a series far from zero such as a temperature ended at
  `ρ = 1`, where the fit cannot move.
- Tests (`test/runtests.jl`).
- Documentation: a Get started page, the tutorial of multisite rainfall with a hidden Markov
  model and a Gaussian latent variable, and `seasonal_family` mixtures in the rainfall page.

### Removed

- `collect_data_MeteoFrance` and `download_data_MeteoFrance` are commented out: the data.gouv.fr
  API changed in 2024 and they no longer worked. The package also downloaded a file from
  data.gouv.fr when it was loaded, which is gone.

### Fixed

- `cor_groupby` and `cor_groupbyTXTN` could return a correlation of ±1 for a state whatever the
  data, with a successful solver status: the fit minimized the sum of the squared errors, and its
  first step landed where `ρ(t)` is saturated. It minimizes the mean now. In the multivariate
  tutorial, 10 of the 16 (station, state) correlations between `TX` and `TX - TN` were affected.
- `fit_AR1` ended at a poor optimum, with a `ρ(t)` carrying the seasonal cycle, for a series with
  a strong seasonal mean. Its default start now follows the seasonal mean of the series.
- `cov_ar1`: the residuals of every station were computed from the series of the first station
  (linear indexing into the matrix), so the covariances did not describe the stations.
- `rand_cond` drew the other normal variable with `1 - ρ²` as its standard deviation instead of
  its variance, which gave the wrong conditional spread.
- `rand_cond` read the coefficients of `fit_TN` as degree 1, whatever degree was fitted.
- `fit_mle_RO` and `fit_mle_RR` did not forward their extra keywords: `kwargs...` stood among
  the positional arguments of the `DataFrame` methods.
- `wgen(p, D)` and `wgen(p, D, idxs)` built a model for one site instead of `D`.
- `distance_x_to_y` and `distance_x_to_all_stations` threw a `MethodError` (`LLA` with a
  `Float64` and an `Int` field), and `distance_x_to_y` used the longitude of the second station
  for the first.
- `cor_RR(dfs)` and `cov_RR(dfs)` threw an error when two stations had one rain day in common,
  and `cov_RR` threw one whenever a covariance was `missing`; they return `missing` now, or
  `impute_missing` when it is given.
- `Σ_Spearman2Pearson` and `Σ_Kendall2Pearson` returned `[1 missing; 1 missing]` for fewer than
  two observations: the diagonal is 1 now.
- `fit_TN`, `cor_groupby` and `cor_groupbyTXTN` return their fits in the order of the hidden
  states, and warn when a state of `1:K` is missing from the data.
