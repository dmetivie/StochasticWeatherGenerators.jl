# Fitting: models and algorithms

A fit has two parts. The **model** says what the weather generator is: its regimes, its blocks and their laws. The
**algorithm** says how to estimate it: the estimator of each part and its settings. They are separate arguments of
`fit`, the model first, as in SciML's `solve(prob, alg)`:

```julia
g = fit(model, data)                       # the default algorithm of the model
g = fit(model, data, alg; window, seed, solver, verbose)
```

`fit` returns a [`FittedGenerator`](@ref). `fitalgorithm(g)` is the algorithm that was run, with every default filled
in: a fit is reproduced from `spec(g)`, `fitalgorithm(g)` and `fitinfo(g).seed`, and the three are saved with
[`save_generator`](@ref).

## The default algorithms

| Model | `default_algorithm(model)` |
|---|---|
| `RegimeHMM`, `ProductGenerator` | `TwoStage()`: the regimes by `BaumWelch()` (`SpatialEM()` for `Regimes(emission = Spatial())`), the Viterbi path, then each block given the path |
| `Wilks1998` | `TwoStage()`: closed-form transition tables and a dependence fitted by `MomentMatching()` |
| `MSTWeatherGen` | `MSTFit()`: the transitions of the labels, the margins, then the covariance of each label by `PairwiseCensored(…)` |

`solver` is the optimizer of every part that needs one and is not given one in the algorithm (`nothing` is
`default_solver()`).

## The tree of `TwoStage`

`TwoStage(; regimes, decode = Viterbi(), blocks...)` takes the estimator of the regimes and, for each block, the
estimators of its parts in a NamedTuple that mirrors the slots of the block. A part that is not given gets its
default estimator.

```julia
model = RegimeHMM(regimes = Regimes(K = 4, emission = Spatial(range0 = 500, season = 1, distances = D)),
    RR = Rain(amount = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0,
                               weight = SeasonalProbability(season = 2)),
              dependence = ConditionalField(GneitingMatern; lag = 10)))

alg = TwoStage(
    regimes = Chain(SpatialEM(init = BaumWelch(starts = 5)), DirectLoglikelihood()),
    RR = (amount = (tail = MaximumLikelihood(solver = NelderMead(), shrinkage = Shrink(0.1)),),
          dependence = PairwiseCensored()))

g = fit(model, data, alg; seed = 1)
```

| Part of the model | Its estimators (the default first) |
|---|---|
| `Regimes()` | `BaumWelch(; init, starts, maxiter, tol, robust, additional_loss)` |
| `Regimes(emission = Spatial())` | `SpatialEM(; init = BaumWelch(), QMC_m, QMC_E, pair_fraction, maxiter, maxiters_R, tol, robust, solver, additional_loss)`, then `DirectLoglikelihood(…)` in a `Chain` |
| `Occurrence` | `OccurrenceFit(; from, counting, additional_loss, dependence)` |
| `Mixture` | `MixtureEM(; maxiter, tol, robust, additional_loss)` |
| `Seasonal`, `Difference` | `MaximumLikelihood(; init, solver, adtype, maxiters, pooled_maxiters, shrinkage, tolerance_scale, solve_kwargs, additional_loss, guard)` |
| `SeasonalProbability` | `MaximumLikelihood(…)`, `LogitLeastSquares()` |
| `AR1` | `AR1Fit(; additional_loss)` |
| `MultisiteGaussian` | `PairwiseRank()`, `PearsonResiduals()`, `MomentMatching(…)` |
| `ConditionalField` | `PairwiseCensored(…)` |

The slots are `(occurrence, amount, dependence)` for a `Rain`, `(tail, weight)` for a `Spliced` amount and
`(dynamics, dependence)` for a `Variable`. A single estimator in place of the NamedTuple goes to the one slot that
takes it: `RR = PairwiseCensored()` is `RR = (dependence = PairwiseCensored(),)`.

`fit` checks the tree before it fits anything, and an error lists the valid choices when a key names no part, when a
part does not take the estimator, or when a `Chain` cannot run (a `DirectLoglikelihood` after an independent
emission, for example).

## Chains

`Chain(a, b)` runs `b` from the result of `a`. `Chain(SpatialEM(), DirectLoglikelihood())` fits the spatial HMM by
EM and then maximizes its loglikelihood in all its coefficients; `Chain(SpatialEM(maxiter = 0),
DirectLoglikelihood())` skips the EM.

## Penalties and checks

Penalties are settings of the algorithm. `additional_loss` adds a loss such as `RidgePenalty` or `CurveTarget` to
the fit of a part (see [Penalized fits](@ref)). `Shrink(λ; extra = (ξ = w,))` pulls each regime of a `Seasonal`
family toward the fit of its station over all regimes. A penalized fit has no `bic` or `aic`.

`MaximumLikelihood(guard = TailGuard(; ξmax = 0.5, p = 1e-4, qmax = 1000.0))` lists in `fitinfo(g).flags` the cells
(regime, station) of a spliced tail whose shape exceeds `ξmax` or whose quantile of level `1 - p` exceeds `qmax`, and
warns. There is no guard by default.

## The algorithm of `MSTWeatherGen`

```julia
alg = MSTFit(covariance = PairwiseCensored(pairs = SampledPairs(ncenters = 15, npartners = 15), maxlag = 1),
             shrinkage = (TX = Shrink(1.0),))
g = fit(MSTWeatherGen(regimes = path, variables = (RR = ZeroInflated(Empirical()), TX = Parametric(Normal))), data, alg)
```

`shrinkage` names the variables whose `Parametric` margin is pulled toward the fit of its site over all labels.
