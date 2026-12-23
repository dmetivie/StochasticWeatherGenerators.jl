# Changelog

## [0.1.0] - Unreleased

### Changed before the first release
These changes supersede the names below.
- `MSTFit(; covariance = PairwiseCensored(…), shrinkage = (;))` is the algorithm: `MSTWeatherGen` has no `estimator`
  and `Parametric` no `shrinkage`, which is `shrinkage = (TX = Shrink(λ),)` by variable. The algorithm is checked
  against the model when the fit starts.
- `marginal(g, var; station, regime, t)`, with `regime` in place of `label`.
- The likelihood of a fit is one `:composite` term named `covariance`.

### Added
- `fit(data, MSTWeatherGen(…); seed)` and `simulate(g, dates)`: the generator end to end (`fit_generator`,
  `simulate_member!`), with the transitions of the labels, the margins, and a `MultivariateGneitingMatern` covariance of
  the latent field per label fitted by the censored pairwise likelihood of StochasticWeatherGeneratorsSpaceTime
  (`fit_covariance`, `CovarianceFit`). The likelihood kind is `:composite`. The site pairs are drawn once from the fit
  stream, a pair of days is scored when both days have the label, and the latent values that the margins leave
  uncensored have the threshold -Inf.
- The covariance parameters θ_k(t) = link⁻¹(B(t) β_k) follow the model season (a NamedTuple season names some of them,
  the others are constant), through a TimeVaryingParameters `ParamSpec` (`covariance_spec`) whose links map onto the
  bounds of the estimator: log for ranges, `c` and `ν`, an interval for the exponents, `A`, `B`, `C`, `w` and the
  partial correlations, a constant where `lower = upper`. An indicator or constant season fits each (label, level) cell
  on the pairs whose later day is in the level (a level without days of the label takes the label's fit over all its
  days); a smooth season fits each label at once with one structure per period index of its days (per common level when
  a NamedTuple season has only indicators). The fit follows the
  stepwise schedule of the R package in link space: a Matérn start per variable, a spatial step at lag 0, then twice a
  temporal step and a spatial step; `c` starts at half the median distance of the site pairs. The bivariate normal cdf
  is the estimator's `bivariate_cdf`, Genz's (`:genz`) when it is `nothing`.
- `MSTWeatherGen(; estimator)`, a `PairwiseCensored` (default `PairwiseCensored(pairs = SampledPairs(ncenters = 15,
  npartners = 15), maxlag = 1)`, `given = :none`, unit variance) whose `start`, `lower` and `upper` name parameters
  or groups (`covariance_settings`); the bounds narrow the parameter space. `PairwiseCensored`, `SampledPairs` and
  `AllPairs` are re-exported from StochasticWeatherGeneratorsSpaceTime, which also gives the latent transform.
- The `schedule` of the estimator: `PairwiseCensored(schedule = :joint)` keeps the Matérn starts and the spatial step at
  lag 0, then fits all the free coefficients in one step on all the lags (`:joint` in the `history`), in place of the
  two rounds of temporal and spatial steps. `schedule = nothing` is `:stepwise` (`DEFAULT_SCHEDULE`), the fit as before,
  bit for bit.
- The simulation: the label path from the transitions (or `given = (regime = z,)`, without `past`), then the latent
  field by a vector autoregression of order `order` on the factors of each (label, node) cell that the labels can
  visit (`latent_factors`, `LatentFactors`, `visited_labels`, `simulate_latent!`), built once and shared by the members;
  the nodes are the levels of an indicator season (the common levels of a NamedTuple of them), else `nodes` evenly
  spaced period indices. The first `order` days
  come from the stationary law of the first cell. The output
  does not depend on the number of threads; `show(g)` prints the memory of the factors. A member holds its latent field
  365 days at a time, the state of the autoregression carried from one block to the next (1 MB instead of 95 MB for 100
  years at the size of the vignette). MSTWeatherGen does not use
  `past`, as data or as a date (an `ArgumentError`): its first day is drawn from its law on day 1, and it declares
  `given_without_past`.
- Read-outs: `transitions(g)`, `covariance(g, k, t; lag)`, `marginal(g, v; label, station, t)` (a `MarginLaw` with
  `cdf` and `quantile`) and `parameters(g, k)`, the curves θ_k(t).
- `save_generator`/`load_generator`: the spec with its season values, the margins as typed arrays and coefficients, the
  covariance coefficients and the transitions; the factors are rebuilt on load. A user function in an `IndicatorBasis`
  cannot be saved: use `Seasons(…)` or `Monthly()`.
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
- The pooling of dry cells is shared by `ZeroInflated(Empirical())` and `ZeroInflated(Parametric(F))`: a (label, site)
  cell of a `Parametric` fit (per level when its season is an indicator) with at least 80 % of its values at `lower` and
  fewer than 50 above it adds the values above `lower` of its nearest sites on the days of its label, each at the period
  index of its day, until it has 50; p₀ stays the site's own, and a label without a pooled cell at a site is fitted
  there as before, bit for bit.
  `ParametricCurves` records `npooled[l, k, s]` and the `level` of each period index, as `EmpiricalTables` records its
  `npooled`, and both print their number of pooled cells. A `ParametricCurves` saved without them loads with one level
  and no site pooled. A `Parametric` fit that fails (a `DomainError` of the family) raises an `ArgumentError` naming the
  label, the site and its number of values, with the advice of a smaller season or another family.
- `ZeroInflated(margin; lower, season, pool = NearestSites())`: the pooling of the dry cells is the rule `NearestSites` of
  StochasticWeatherGeneratorsBlocks (re-exported), through its `pooled_values`. Its default is the rule of the R package,
  bit for bit; `NearestSites(; min_values, dry_fraction, maxdist)` sets the thresholds and the distance of the farthest
  site a cell may borrow from, and `pool = nothing` fits each cell on its own values. `pool` is printed when it is not
  the default, compared, hashed and saved; a spec saved without it loads with the default.
- `Parametric(F; season, shrinkage = 0.0)`: `shrinkage = λ` adds λ‖θ - θ₀‖² to the loss of the fit of each (label, site),
  θ₀ the coefficients of the fit of the site over all its labels on its own values, which also starts the fit of each
  label (through the `additional_loss` of SmoothPeriodicStatsModels); a site with fewer than two values of its own
  takes θ₀ from the values it pools, with a warning. It combines with `pool`; `shrinkage = 0` is the fit as before, bit for bit. It is printed, compared,
  hashed and saved, and a spec saved without it loads with 0. `Empirical` refuses it, and any keyword other than
  `standardize`, with an `ArgumentError`.
- `latent_field`, `from_latent!` and `from_latent`: the (p·D)×N latent Gaussian values of the data, NaN at a censored
  `lower`, with their thresholds Φ⁻¹(p₀), and the inverse, which allocates nothing per day.

### Changed from the R package
- At each change of cell (label, season level or node), the state of the last `order` days is moved by the optimal
  transport map between the stationary laws of the two cells (`transport_map`, cached per reachable pair of cells in
  `LatentFactors.maps`, counted by `factor_bytes` and `show`), so every day has the law of its cell. The paper carries
  the state over, which gives the first day of a cell the covariance C_k(0) + W_k (C_k′(0) - C_k(0)) W_kᵀ: about 500
  instead of 1 for the latent rain of Marseille in summer, and three times the observed summer rain there.
  `MSTWeatherGen(...; switch = :carryover)` keeps the paper's scheme, for comparison; it builds no maps.
- The simulation adds 1e-8 to the diagonal of C_k(0) before it builds the factors and the maps, so that a covariance
  singular in floating point (the rain of an almost always dry weather type, two sites at one place) simulates
  accurately.
- The tails of `Empirical` hold the mass of the atom: above the largest value, P(Y > y) = (1 - p₀)(1 - F(y)), where
  the R package left out p₀ and made the cdf jump at the data's ends.
- The logistic tails are fitted to the plotting positions, which always have a solution, and below the smallest value the
  law goes down to the floor (0 for nonnegative data) instead of stopping at the smallest value.
- Tied values take the same level forward and back, and constant data give a constant without jitter.
- Dry sites pool their nearest sites by great-circle distance in km.
- The covariance is fitted in link space, without box bounds, by a quasi-Newton solver on the loglikelihood scaled to 1 at
  the start of each step, and the range `c` starts at half the median distance of the site pairs rather than 1 km. A
  structure with a smoothness ν above 50 has loglikelihood -Inf, since BesselK's recurrence takes ⌊ν⌋ steps.
