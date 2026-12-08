# StochasticWeatherGeneratorsMSTWeatherGen.jl

The multisite space-time weather generator of the R package
[MSTWeatherGen](https://github.com/chair-geolearning/MSTWeatherGen) as a model class of
[StochasticWeatherGenerators.jl](https://github.com/dmetivie/StochasticWeatherGenerators.jl), in Julia: weather types
with seasonal transitions, a margin per variable, site, weather type and season, and a latent Gaussian field. It is not
loaded by `using StochasticWeatherGenerators`.

```julia
using StochasticWeatherGeneratorsMSTWeatherGen
using Distributions: Gamma, Normal

model = MSTWeatherGen(regimes = (DATE = dates, z = weather_types),
                      variables = (TX = Empirical(), RR = ZeroInflated(Empirical()), WS = Parametric(Gamma; season = 2)))
```

This release holds the specification and the fits that do not involve the latent field; fitting and simulating the
generator come next.

- **The specification.** `MSTWeatherGen(; regimes, season, variables, transitions, order, nodes)` with the margins
  `Empirical(; standardize)`, `Parametric(F; season)` and `ZeroInflated(margin; lower, season)`, and `Window(L)` for the
  transitions. The specs print as the code that builds them, compare field by field, and their errors say what to
  change.
- **The labels.** `labels(model, data)` gives the weather type of each data day on the 366-day calendar, from a given
  path (`nothing` is one weather type). A smooth season needs every weather type in every month.
- **The transitions.** `fit_transitions` and `fitted_regimes` estimate the K×K×366 transitions of the weather types
  from the transitions between consecutive days: within `L` days of each day of the year for `Window(L)`, the paper's
  estimator; per level of an indicator season; or by a seasonal multinomial logit of SmoothPeriodicStatsModels.
  `fitted_regimes` returns the `FittedRegimes` that `StochasticWeatherGeneratorsBlocks` simulates.
- **The margins.** `fit_margins` fits each variable per site, weather type and season level. `Empirical` is the
  truncated ordered quantile normalization of the R package, with logistic tails beyond the data; `Empirical(standardize = d)`
  first removes a smooth daily mean and standard deviation. `Parametric(F)` is a seasonal law of SmoothPeriodicStatsModels.
  `ZeroInflated` adds an atom at `lower` (dry days), with a latent threshold Φ⁻¹(p₀); a dry site pools the values of its
  nearest sites as in the R package.
- **The latent field.** `latent_field` maps the data to the (p·D)×N latent Gaussian values, NaN on censored values, with
  their thresholds; `from_latent!` maps latent values back to the data scale without allocating.
