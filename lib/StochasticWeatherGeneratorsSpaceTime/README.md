# StochasticWeatherGeneratorsSpaceTime.jl

Space-time dependence of the rain amounts for [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl):
a latent Gaussian field with a Gneiting-Matern covariance, conditioned on the rain occurrence through the dry probability.
It follows the rain model of the `HMM_Spatial_codepaper` repository and extends the `Rain` block of
`StochasticWeatherGeneratorsBlocks`. It is not loaded by `using StochasticWeatherGenerators`:

```julia
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime
using OptimizationOptimJL: LBFGS, NelderMead

margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2, init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(),
                                              additional_loss = CurveTarget(:κ)); at = 1.0)
field = ConditionalField(GneitingMatern; ties = :jitter, estimator = PairwiseCensored(solver = LBFGS()))
swg = fit(data, RegimeHMM(K = 4, RR = Rain(amount = margins, copula = field)); seed = 0)
```

- **The dependence.** `ConditionalField` is a `copula` of a `Rain` block with a `Spliced` or `Mixture` amount. A site is wet when
  its latent value is above `Φ⁻¹(pdry)`, `pdry` being the dry probability of the occurrence given the previous days, and a day
  is drawn given its `lag` previous days. `ConditionalField(GneitingMatern(...))` freezes the covariance.
- **The samplers.** `sampler = ForwardSampler()`, the default, draws the days one after the other, as the codepaper.
  `sampler = GibbsSampler(sweeps = 3)` then redraws each day given its `lag` previous and `lag` next days.
- **The estimator.** `PairwiseCensored` maximizes the pairwise censored likelihood of the latent field rebuilt from the amounts,
  with the settings of the codepaper by default, its solver `LBFGS(linesearch = BackTracking())` and `reltol = 1e-12`
  included. Its sums run over a fixed number of chunks, so a fit does not depend on the number of threads.
- **Saving.** A generator with a fitted field is saved and loaded with `save_generator` and `load_generator`. Solvers are not
  saved: a loaded generator simulates as usual, and refitting needs `solver = ...` again.
- **Building blocks.** `GneitingMatern`, `covariance`, `simulate_latent_field`, `simulate_latent_field_gibbs`, `rain_amounts`, `latent_field`,
  `pairwise_loglikelihood` and `fit_covariance` mirror `david_proj/gaussian_field.jl` of the codepaper repository, with the
  changes marked `# SWG:`; the test suite compares them with the codepaper's outputs in `test/reference/codepaper`.
