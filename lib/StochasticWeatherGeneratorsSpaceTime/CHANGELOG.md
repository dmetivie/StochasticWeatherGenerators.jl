# Changelog

## [0.1.0] - Unreleased

### Added
- `GneitingMatern`, its `covariance`, `simulate_latent_field`, `rain_amounts`, `latent_field`, `pairwise_loglikelihood` and
  `fit_covariance`: a port of the latent Gaussian field of `HMM_Spatial_codepaper` (`david_proj/gaussian_field.jl`), with the
  random number generator of the sampler injected and a fixed number of chunks (`nchunks = 16`) in the pairwise
  likelihood, so that the sums do not depend on the number of threads.
- `norm_cdf_2d_vfast`, the bivariate normal cdf approximation of SmoothPeriodicStatsModels, copied because that package does
  not make it public.
- The sampler clamps the threshold of a site to ±6 when its occurrence disagrees with a dry probability of 0 or 1, where the
  codepaper code throws.
