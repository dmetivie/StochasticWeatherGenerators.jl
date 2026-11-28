# Changelog

## [0.1.0] - Unreleased

### Added
- `ConditionalField`, a dependence of the amounts of a `Rain` block (a `copula`): a Gneiting-Matern latent Gaussian field
  conditioned on the occurrence through the dry probability, drawn day by day given its `lag` previous days. It implements the
  amount-dependence protocol of `StochasticWeatherGeneratorsBlocks` 1.1: it needs `pdry`, has the likelihood kind `:composite`
  when it is fitted, and its sampler runs sequentially. `ConditionalField(GneitingMatern(...))` uses a given covariance.
- `PairwiseCensored`, its estimator: the pairwise censored likelihood of the latent field rebuilt from the amounts, with the
  settings of the codepaper by default. The solver is that of the fit unless given.
- `ConditionalFieldParams`: the fitted field, with its covariance, the distances, the composite loglikelihood and the number of
  pairs. Runnable `show` for the specs, and `==`/`hash` field by field.
- `GneitingMatern`, `covariance`, `simulate_latent_field`, `rain_amounts`, `latent_field`, `pairwise_loglikelihood` and
  `fit_covariance`: a port of the latent Gaussian field of `HMM_Spatial_codepaper` (`david_proj/gaussian_field.jl`), with the
  random number generator of the sampler injected and a fixed number of chunks (`nchunks = 16`) in the pairwise
  likelihood, so that the sums do not depend on the number of threads.
- `norm_cdf_2d_vfast`, the bivariate normal cdf approximation of SmoothPeriodicStatsModels, copied because that package does
  not make it public.
- The sampler clamps the threshold of a site to ±6 when its occurrence disagrees with a dry probability of 0 or 1, where the
  codepaper code throws. The rebuild of the latent field lowers a dry probability within 1e-12 of 1 at a wet site to 1 - 1e-10
  and warns.
