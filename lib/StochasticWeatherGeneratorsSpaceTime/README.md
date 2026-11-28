# StochasticWeatherGeneratorsSpaceTime.jl

Space-time dependence of the rain amounts for [StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl):
a latent Gaussian field with a Gneiting-Matern covariance, conditioned on the rain occurrence through the dry probability.
It follows the rain model of the `HMM_Spatial_codepaper` repository and extends the `Rain` block of
`StochasticWeatherGeneratorsBlocks`. It is not loaded by `using StochasticWeatherGenerators`:

```julia
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime
```

- **Covariance.** `GneitingMatern(σ², c, a, α, β, δ, ν)` is the space-time covariance of the latent field, and
  `covariance(model, distances, lag)` its matrix between sites `lag` days apart.
- **Field.** `simulate_latent_field` draws the field given which sites are wet and their dry probabilities, and
  `rain_amounts` and `latent_field` map the field to the amounts and back through the margins.
- **Fit.** `pairwise_loglikelihood` is the pairwise censored likelihood of the field and `fit_covariance` maximizes it with
  an Optimization.jl solver.

The code mirrors `david_proj/gaussian_field.jl` of the codepaper repository (`gaussian_field.jl` here, with the changes marked
`# SWG:`), and the test suite compares it with the codepaper's outputs in `test/reference/codepaper`.
