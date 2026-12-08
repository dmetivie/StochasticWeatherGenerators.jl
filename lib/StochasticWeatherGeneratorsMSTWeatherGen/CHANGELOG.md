# Changelog

## [0.1.0] - Unreleased

### Added
- `MSTWeatherGen(; regimes, season, variables, transitions, order, nodes)`, the specification of the multisite space-time
  weather generator of the R package MSTWeatherGen: given weather types (`regimes`, a date and label table or `nothing`),
  the model season (`Seasons`, `Monthly()`, an integer degree or a basis), a margin per variable and the estimator of the
  transitions. `Empirical(; standardize)`, `Parametric(F; season)`, `ZeroInflated(margin; lower, season)` and `Window(L)`.
  Runnable `show`, `==`/`hash` field by field, and errors that name the problem and the fix. `Seasons` and `Monthly` are
  re-exported from `StochasticWeatherGeneratorsBlocks`.
- `labels`: the weather type and the period index of each data day (Leap366 calendar), with errors naming the days
  without a label, the labels absent from the data, and, with a smooth season, the months without a label.
- `transition_counts`, `fit_transitions` and `fitted_regimes`: the K×K×366 transitions between consecutive calendar days,
  by counts within `L` days on the cyclic calendar (`Window(L)`), counts per level of an indicator season, or a seasonal
  multinomial logit solved by SmoothPeriodicStatsModels; an empty row takes the next-day label frequencies.
  `fitted_regimes` returns a `StochasticWeatherGeneratorsBlocks.FittedRegimes` with the source `WeatherTypes`.
- `fit_margins`, `fit_margin` and `FittedMargin`: the margins per site, weather type and season level. `Empirical` is the
  truncated ordered quantile normalization of the R package (`EmpiricalTables`): plotting positions of mid-ranks, linear
  between the data and logistic tails beyond them, fitted by maximum likelihood; nonnegative data and censored variables
  have a floor. `Empirical(standardize = d)` standardizes by a seasonal Normal (`fit_standardization`, `Standardization`).
  `Parametric(F)` fits a SmoothPeriodicStatsModels `SmoothDistribution` given the weather types (`ParametricCurves`).
  `ZeroInflated` adds the atom at `lower`, its probability in closed form per level or by a seasonal Bernoulli, and a cell
  with at least 80 % of its values at `lower` pools its nearest sites until it has 50 values above it.
- `latent_field`, `from_latent!` and `from_latent`: the (p·D)×N latent Gaussian values of the data, NaN at a censored
  `lower`, with their thresholds Φ⁻¹(p₀), and the inverse, which allocates nothing per day.

### Changed from the R package
- The tails of `Empirical` hold the mass of the atom: above the largest value, P(Y > y) = (1 - p₀)(1 - F(y)), where
  the R package left out p₀ and made the cdf jump at the data's ends.
- The logistic tails are fitted to the plotting positions, which always have a solution, and below the smallest value the
  law goes down to the floor (0 for nonnegative data) instead of stopping at the smallest value.
- Tied values take the same level forward and back, and constant data give a constant without jitter.
- Dry sites pool their nearest sites by great-circle distance in km.
