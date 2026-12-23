# Temperature and other variables

The variables other than rain are modelled by two blocks of `RegimeHMM`, [`Variable`](@ref) (`Temperature` is `Variable(Normal; ...)`) and [`Difference`](@ref), given the regimes of the day.
For a showcase on a multivariable example see the [Multivariate SWG: application to a crop model](@ref TutoCrop) tutorial. The functions are in the [Blocks](../api/blocks.md) API page.

## `Variable` and `Temperature`

`Variable(Normal; dynamics = AR1(), season = 1, dependence, clip)` is a seasonal AR(1) per station and regime (a [`SmoothAR1`](@extref SmoothPeriodicStatsModels.SmoothAR1) of SmoothPeriodicStatsModels):

```math
Y_t = \mu_{k}(t) + \rho_{k}(t)\, Y_{t-1} + \sigma_{k}(t)\, \varepsilon_t, \qquad k = Z_t,
```

where ``\mu``, ``\rho`` and ``\sigma`` are seasonal functions of the day of the year (trigonometric polynomials) and the innovations ``\varepsilon_t`` of the stations are correlated by a Gaussian copula, with one correlation matrix per regime estimated on the standardized residuals (`PearsonResiduals()`).

- `season` is the degree of the trigonometric expansion: an integer, or a `NamedTuple` with a degree for each parameter, as in `Temperature(season = (μ = 2, ρ = 0, σ = 1))`.
- `clip = 0.0` returns `max(y, 0)` for a positive variable (solar irradiance, evapotranspiration). The recursion itself stays unclipped. It is a modelling shortcut, not a model of positive variables.
- `dependence = nothing` simulates the stations independently.

`Temperature(; kw...)` is `Variable(Normal; kw...)`. By default `RegimeHMM` uses `Temperature()` for temperature, and a clipped `Variable(Normal)` for the positive kinds.

The estimators of a `Variable` go in the slots `(dynamics, dependence)` of the algorithm: `AR1Fit()` fits the AR(1) by maximum likelihood given the regimes, and `PearsonResiduals()` the correlations, as in `fit(model, obs, TwoStage(TX = (dynamics = AR1Fit(additional_loss = RidgePenalty(1.0)),)))`. See [Fitting: models and algorithms](../fitting.md).

## `Difference`

`Difference(parent, Gamma; season = 1)` models a variable as a parent minus a positive difference, as the minimum temperature `TN = TX - Δ`, where the difference ``\Delta`` is a seasonal Gamma per station and regime. The difference is coupled to the innovation of the parent by a seasonal correlation (`coupling_season`), on the raw scale of the correlation between the parent and the difference; the stations are independent given the innovation of the parent. A `TN` above `TX` in the data is refused. It is fitted by `MaximumLikelihood()`, of which it uses `solver` and `additional_loss`, as in `TwoStage(TN = MaximumLikelihood(additional_loss = RidgePenalty(1.0)))`.

```julia
RegimeHMM(TX = Temperature(season = (μ = 2, ρ = 0, σ = 1)),
          TN = Difference(:TX, Gamma; season = 1),
          QQ = Variable(Normal; dynamics = AR1(), clip = 0.0))
```

## Others

Other variables are modelled as `Variable(Normal; dynamics = AR1())`. Declare the kind of an extra column with `RegimeHMM(kinds = (WIND = :positive,))`, or fit only the variables that have a block with `others = :ignore`.

For positive variables, clipping a Gaussian AR(1) is a pragmatic approach (it works when in a hurry), not a convincing model.

## Deferred models

Each model these pages used to list as a to-do has a place in the architecture: a slot or a protocol of the blocks that is reserved now and filled by an additive 2.x release. A value of a slot that is not implemented raises "not available in this version", never a silent fallback. The full catalogue is in [`docs/design/00-plan.md`](../design.md) (section 4.3); the models of the rain are on the [rainfall page](rain.md#Deferred-models).

| Former to-do | Deferred item | Extension point |
|---|---|---|
| A true truncated AR model for positive variables | Positive variables as a censored latent AR(1) with an exact marginal, and a zero policy (`:atom`, `:suspect`) | A future latent AR(1) value of the `dynamics` slot of `Variable` (`SmoothLatentAR1` in SPSM 5.x), with the latent lags derived from `past` |
| Variables with a mass at zero other than rain | A generic atom at zero, `Hurdle(G; zeros = TwoPart(Occurrence) \| Censored())` | A new block type, with the parts of a variable addressable separately and constrained sampling |
| `AR(p)` models with `p > 1` | Not in the catalogue: a new `dynamics` value | The `dynamics` slot of `Variable` and the `memory` trait of the block protocol |
| State-of-the-art temperature models with good extremes | Coupling on the innovation scale and a site copula on the difference; non-Gaussian copulas | New values of `coupling` and `dependence` of `Difference`; a new `AbstractDependence` subtype (Copulas.jl) |
| Domain-specific models and other multivariate models [2018_sparks_IMAGEMultivariateMultisite, 2010_flecher_StochasticDailyWeather](@cite) | A seasonal, improved MSTWeatherGen on a space-time structure | `AbstractDependence` over (variable, site) indexes and the `structure` slot; a new class `…MSTWeatherGen` |

The seasonal MSTWeatherGen is done, as a class of its own package: see [MSTWeatherGen](mstweathergen.md).

## References

```@bibliography
Pages = ["others.md"]
```
