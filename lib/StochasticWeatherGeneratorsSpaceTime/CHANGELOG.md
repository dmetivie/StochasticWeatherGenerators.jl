# Changelog

## [0.1.0] - Unreleased

### Changed before the first release
These changes supersede the names below.
- `ConditionalField` has no `estimator`: `PairwiseCensored(…)` is given in the algorithm, as
  `TwoStage(RR = (dependence = PairwiseCensored(…),))`. A `Rain` takes the field as `dependence`, not `copula`.
- `draw!(rng, x, θ; regime, t, past, lower, upper)`, the signature of Blocks, for the stationary and the seasonal
  fields.

### Added
- `season`, `by` and `switch`, keywords of `ConditionalField`: a covariance per regime (`by = :regime`) whose parameters
  change with the day of the year as trigonometric curves of degree `season`, on the links onto the bounds of the
  estimator. Each regime is fitted apart on the pairs whose later day is in it, from the stationary fit; the fitted field
  is a `SeasonalFieldParams` (`structure(θ, k, t)`, `parameters_at(θ, k, t)`), saved with the generator. A day is drawn
  with the covariance of its regime and day of the year; at a change of regime `switch = :transport` moves the last `lag`
  days by the optimal transport map between the two regimes (at 12 days of the year), and `:carryover`, the default,
  keeps them. `simulate_seasonal_field` and `simulate_seasonal_field_gibbs` draw the field alone. The defaults
  (`season = 0, by = :pooled`) give the stationary field as before, with the same numbers.
- `ConditionalField`, a dependence of the amounts of a `Rain` block (a `copula`): a Gneiting-Matern latent Gaussian field
  conditioned on the occurrence through the dry probability, drawn day by day given its `lag` previous days. It implements the
  amount-dependence protocol of `StochasticWeatherGeneratorsBlocks` 1.1: it needs `pdry`, has the likelihood kind `:composite`
  when it is fitted, and its sampler runs sequentially. `ConditionalField(GneitingMatern(...))` uses a given covariance.
- `sampler`, a keyword of `ConditionalField`: `ForwardSampler()`, the default and the sampler of the codepaper, draws each
  day given its `lag` previous days; `GibbsSampler(sweeps = 3)` starts from that draw and then redraws each day `sweeps`
  times given its `lag` previous and `lag` next days. `simulate_latent_field_gibbs` is the Gibbs sampler alone, a port of
  the codepaper's (`d025421`). The fitted field builds the regressions of the Gibbs sampler once, at their first use,
  and its members and threads share them, with the same numbers bit for bit.
- `PairwiseCensored`, its estimator: the pairwise censored likelihood of the latent field rebuilt from the amounts, with the
  settings of the codepaper by default. `solver = nothing` is the codepaper's `LBFGS(linesearch = BackTracking())`
  (`default_covariance_solver()`, defined when OptimizationOptimJL is loaded, as it is by `StochasticWeatherGenerators`),
  and `reltol = 1e-12` is its tolerance on the loglikelihood; `reltol = nothing` leaves the solver's own.
- `ConditionalFieldParams`: the fitted field, with its covariance, the distances, the composite loglikelihood and the number of
  pairs. Runnable `show` for the specs, and `==`/`hash` field by field.
- `GneitingMatern`, `covariance`, `simulate_latent_field`, `rain_amounts`, `latent_field`, `pairwise_loglikelihood` and
  `fit_covariance`: a port of the latent Gaussian field of `HMM_Spatial_codepaper` (`david_proj/gaussian_field.jl`), with the
  random number generator of the sampler injected and a fixed number of chunks (`nchunks = 16`) in the pairwise
  likelihood, so that the sums do not depend on the number of threads. As in the codepaper at `d025421`, the bivariate
  normal cdf of a pair is computed from constants of its correlation, with the same values bit for bit.
- `norm_cdf_2d_vfast`, the bivariate normal cdf approximation of SmoothPeriodicStatsModels, copied because that package does
  not make it public.
- Persistence: the specs, `GneitingMatern` and `ConditionalFieldParams` are saved with `save_generator` and loaded with
  `load_generator`. The solver and the automatic-differentiation backend of a `PairwiseCensored` are saved as `Unsaved`
  placeholders: a loaded generator simulates as usual, and refitting asks for the solver again.
- The sampler clamps the threshold of a site to ±6 when its occurrence disagrees with a dry probability of 0 or 1, where the
  codepaper code throws. The rebuild of the latent field lowers a dry probability within 1e-12 of 1 at a wet site to 1 - 1e-10
  and warns.
- `MultivariateGneitingMatern`, the space-time cross-covariance of several variables of MSTWeatherGen (R package,
  `R/Covariance_and_loglikelihood.R`) with unit variances: 15 temporal parameters, `c, ν, A, B, C, w` per variable and the
  correlation matrices `R¹`, `R²`, built from their canonical partial correlations (C-vine) by
  `MultivariateGneitingMatern(θ::NamedTuple)`, of which `params(m)` is the inverse. `default_start` and `default_bounds` give
  the names, the starts of the R code and the bounds of the parameter space; `nvariables`, `covariance(m, h, u, i, j)` and
  `lag_covariances(m, distances, M)` (variable-major rows) read it out, and have `GneitingMatern` methods. It is generic in its
  number type, for ForwardDiff.
- `pairwise_loglikelihood(::MultivariateGneitingMatern, X, threshold, distances; ...)`: the pairwise censored likelihood of a
  multivariate field, with a threshold per value and day, one structure per group of days (`group`), a selection of days
  (`keep`), and `given = :none` (unconditional, with the symmetrized bivariate normal cdf of `norm_cdf_2d_vfast`) or
  `given = :occurrence` (the kernel of `PairwiseCensored`). It is summed by the chunked accumulator of the codepaper's
  likelihood, now general in its kernel, groups and selection, and does not depend on the number of threads. The pair
  parameters of each structure and lag are computed in parallel tasks.
- The pair designs `AllPairs(; maxdist = 2//3)`, the codepaper's, and `SampledPairs(; ncenters = 15, npartners = 15,
  scale = 100.0)`, MSTWeatherGen's (centres by k-means of the site coordinates, partners drawn with the weight
  `1 / ((h / scale)² + 1)`); `site_pairs` draws the site pairs of a design, and `item_pairs` expands them to pairs of
  (variable, site) items.
- `PairwiseCensored` takes `pairs = AllPairs(…)` in place of `maxdist`; `start`, `lower` and `upper` default to `nothing`,
  the structure's (the codepaper's for `GneitingMatern`), and also take a NamedTuple of some of the parameters; `given`
  defaults to `nothing`, the conditioning of the model (`:occurrence` for `ConditionalField`, which refuses `:none` and
  `SampledPairs`). A spec written before these settings loads with its behaviour, its codepaper values as `nothing`.
- `censored_latent(u, p₀)` and `censored_level(z, p₀)`, the latent value of a level of a margin with an atom `p₀` and its
  inverse, as used by `latent_field` and `rain_amounts`.
- `norm_cdf_2d_genz(x₁, x₂, ρ)`, the bivariate normal cdf of Genz (2004, `bvnu`): the Drezner-Wesolowsky integral by
  Gauss-Legendre quadrature with 6, 12 or 20 points, and a transformed integral for |ρ| ≥ 0.925. Its largest absolute
  error is 2.3e-16 against a 128-bit quadrature on thresholds -8:0.5:8 and |ρ| ≤ 0.9999, where the approximation of
  `norm_cdf_2d_vfast` reaches 6.4e-4. It is symmetric in its arguments bit for bit, differentiable by ForwardDiff in ρ and
  the thresholds, and does not allocate.
- `bivariate_cdf`, the bivariate normal cdf of the pairs where both values are censored: a keyword of both methods of
  `pairwise_loglikelihood` and of `fit_covariance`, `:tsay_ke` (the default, `norm_cdf_2d_vfast` in both orders) or
  `:genz`, chosen once per call so that the sum over the pairs specializes on it; and a field of `PairwiseCensored`,
  `nothing` by default for the model's choice, `:tsay_ke` for a `ConditionalField`, whose likelihood stays the codepaper's
  bit for bit. A `PairwiseCensored` saved without it loads with `nothing`.
- `nstart`, a keyword of `SampledPairs` (default 10): the k-means that places the centres runs from `nstart` k-means++
  starts drawn in turn from the generator and keeps the one with the smallest within-cluster sum of squares, as R's
  `kmeans(nstart = …)`, so that two centres seldom share a cluster. A design saved without it loads with `nstart = 1`, the
  single start of the versions without it.
- `schedule`, a field of `PairwiseCensored`: the order of the steps of the fit, `:stepwise` (groups of parameters in
  turn) or `:joint` (all the parameters in one step), `nothing` by default for the model's choice. A `ConditionalField`
  fits its six parameters in one step: it takes `nothing` or `:joint`, refuses `:stepwise`, and its fit is unchanged. A
  `PairwiseCensored` saved without it loads with `nothing`.

### Fixed (against the codepaper and the first version of the multivariate field)
- The temporal factor ψ(0) = 1 of `GneitingMatern` has zero derivatives: the codepaper's `1 + (0 / a)^(2α)` gives a NaN
  gradient for α < 1/2, so that its fits stop on α = 1/2 and report convergence, or fail from a start below it. The values
  are unchanged; the codepaper fits with the default solver are unchanged bit for bit, and a fit whose line search tried
  α < 1/2 moves in its last digits.
- The square roots of `w`, `1 - w` and the C-vine of `MultivariateGneitingMatern` have a zero derivative at 0: a `w` at 0
  or 1, or a partial correlation at ±1, gave a NaN gradient.
- `ConditionalField` refuses two stations at one place (the field is singular), `α = 0` and a variance other than 1, in
  its structure or its estimator; `pairwise_loglikelihood` of a `GneitingMatern` refuses an infinite threshold; equal
  specs that differ by the sign of a zero have equal hashes.

### Verified against the codepaper
The tests compare with the fixtures of `test/reference/codepaper`, produced by `david_proj` of `HMM_Spatial_codepaper`
(`1f782e0` and its working tree) with the package versions of its Manifest (TruncatedMVN 1.1.0, NonlinearSolve 4.32.0,
BesselK 0.5.9, SpecialFunctions 2.9.2): the pairwise loglikelihood, the covariance fit, the sampler (alone and through
a `Rain` block, with an injected field and with an injected generator), the PIT with the jitter, the latent field, and the
pipeline from the spatial HMM and regimes of the paper code to the margins and the covariance all agree bit for bit; the number
of threads (1, 2 or 4) does not change a bit. Those fixtures were made with `LBFGS()` and the solver's tolerance, which the
tests pass explicitly. The supplementary fixtures of `fixtures_d025421`, from the codepaper at `d025421`, check the Gibbs
sampler (alone and through a `Rain` block) and the covariance fit with the default solver and tolerance.
