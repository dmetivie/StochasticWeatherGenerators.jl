# Changelog

## [0.1.0] - Unreleased

### Added
- `ConditionalField`, a dependence of the amounts of a `Rain` block (a `copula`): a Gneiting-Matern latent Gaussian field
  conditioned on the occurrence through the dry probability, drawn day by day given its `lag` previous days. It implements the
  amount-dependence protocol of `StochasticWeatherGeneratorsBlocks` 1.1: it needs `pdry`, has the likelihood kind `:composite`
  when it is fitted, and its sampler runs sequentially. `ConditionalField(GneitingMatern(...))` uses a given covariance.
- `sampler`, a keyword of `ConditionalField`: `ForwardSampler()`, the default and the sampler of the codepaper, draws each
  day given its `lag` previous days; `GibbsSampler(sweeps = 3)` starts from that draw and then redraws each day `sweeps`
  times given its `lag` previous and `lag` next days. `simulate_latent_field_gibbs` is the Gibbs sampler alone, a port of
  the codepaper's (`d025421`).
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

### Verified against the codepaper
The tests compare with the fixtures of `test/reference/codepaper`, produced by `david_proj` of `HMM_Spatial_codepaper`
(`1f782e0` and its working tree) with the package versions of its Manifest (TruncatedMVN 1.1.0, NonlinearSolve 4.32.0,
BesselK 0.5.9, SpecialFunctions 2.9.2): the pairwise loglikelihood, the covariance fit, the sampler (alone and through
a `Rain` block, with an injected field and with an injected generator), the PIT with the jitter, the latent field, and the
pipeline from the spatial HMM and regimes of the paper code to the margins and the covariance all agree bit for bit; the number
of threads (1, 2 or 4) does not change a bit. Those fixtures were made with `LBFGS()` and the solver's tolerance, which the
tests pass explicitly. The supplementary fixtures of `fixtures_d025421`, from the codepaper at `d025421`, check the Gibbs
sampler (alone and through a `Rain` block) and the covariance fit with the default solver and tolerance.
