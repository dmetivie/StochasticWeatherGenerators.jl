# Penalized fits

`additional_loss` adds a term to the negative log-likelihood that a block optimizes, for a penalized likelihood. Use it to keep seasonal curves smooth, to get finite coefficients in cells with few observations, or to put a prior on the coefficients (a MAP estimate). It is a keyword of the estimators, the settings of the algorithm of a fit (see [Fitting: models and algorithms](fitting.md)), with the name and the calling convention of the `additional_loss` of NeuralPDE.jl.

## What it is

An `additional_loss` is a function `additional_loss(phi, θ, p)` called for each subproblem of the M-step of a fit, one per seasonal part of the model (a cell of the occurrence, the scale of a mixture component, the mean of an AR(1), ...):

- `phi(t, θ)` evaluates the seasonal parameters of the subproblem at the period index (or indices) `t`, on their natural scale;
- `θ` holds the coefficients of the subproblem;
- `p = (; part, index, T)` says which subproblem it is: `part` is the kind of part, `index` its position (for example `(k, s, h)` for the Bernoulli cell of regime `k`, station `s` and previous days `h`), and `T` the period, 366.

The result is added, without weight, to the sum of the negative log-likelihoods of the subproblem, so a multiplier `λ` is on the scale of the summed log-likelihood.
The fits that have a closed form switch to the optimizer when an `additional_loss` is given, and the EM fits increase the penalized likelihood.

### Ready-made terms

- `RidgePenalty(λ)` shrinks the coefficients: `λ` times their sum of squares.
- `DifferencePenalty(λ; order = 2, cyclic = true)` penalizes the finite differences of the coefficients of a cyclic B-spline basis, the P-splines of the penalized likelihood literature.
- `CurvePenalty(λ; order = 2)` penalizes the differences of the curve evaluated over the year, for any basis.

They are exported by `StochasticWeatherGenerators`, see the [API](api/umbrella.md#Penalties), and defined in SmoothPeriodicStatsModels.

### Where it goes

The model stays the same; the keyword goes on the estimator of the part, in the algorithm `TwoStage` given to `fit`:

| Part | Estimator |
|---|---|
| the regimes, `Regimes()` | `BaumWelch(additional_loss = …)` |
| the spatial regimes, `Regimes(emission = Spatial())` | `SpatialEM(additional_loss = …)` |
| the occurrence of a `Rain`, `Occurrence` | `OccurrenceFit(additional_loss = …)` |
| the amounts of a `Rain`, `Mixture` | `MixtureEM(additional_loss = …)` |
| the tail of a `Spliced` amount, `Seasonal` | `MaximumLikelihood(additional_loss = …)` |
| the dynamics of a `Variable` (and `Temperature`), `AR1` | `AR1Fit(additional_loss = …)` |
| a `Difference` | `MaximumLikelihood(additional_loss = …)` |

A block with several parts takes one estimator per part, named by its slot:

```julia
alg = TwoStage(regimes = BaumWelch(additional_loss = RidgePenalty(1.0)),
               RR = (occurrence = OccurrenceFit(additional_loss = DifferencePenalty(100.0)),
                     amount = MixtureEM(additional_loss = CurvePenalty(10.0))),
               TX = (dynamics = AR1Fit(additional_loss = RidgePenalty(1.0)),),
               TN = MaximumLikelihood(additional_loss = RidgePenalty(1.0)))
g = fit(RegimeHMM(), obs, alg)   # obs with the columns RR, TX and TN
```

A single estimator goes to the one slot that takes it: `TX = AR1Fit(…)` is `TX = (dynamics = AR1Fit(…),)`.
`Occurrence(season = Monthly())` does not take an `additional_loss`: the monthly tables are closed form.

## An example: a smoother occurrence in a sparse cell

Fit the rain occurrence of three stations on five years, with a seasonal degree of 6, so that the cells of a regime that is rarely visited have few days. Without a penalty the probability of rain of a cell reaches exactly 0 or 1.

```@example penalty
using StochasticWeatherGenerators, DataFrames, Dates

obs = example_data(:france10_rr)
three = parse.(Int, pretrained(:france10_K4_d1_m1).stations[1:3])
obs = obs[obs.STAID .∈ Ref(three) .&& Date(2000) .<= obs.DATE .<= Date(2004, 12, 31), :]

model = RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1)),
    RR = Rain(occurrence = Occurrence(season = 6), amount = nothing, dependence = nothing))
penalized(loss) = TwoStage(RR = OccurrenceFit(from = :data, additional_loss = loss))

plain = fit(model, obs, penalized(nothing); seed = 1, verbose = false)
smooth = fit(model, obs, penalized(DifferencePenalty(100.0)); seed = 1, verbose = false)
nothing # hide
```

`OccurrenceFit(from = :data)` fits the occurrence given the frozen regimes, rather than taking it from their HMM.

The probability of rain of the first station in regime 1, after a dry day (`h = 1`), over the year:

```@example penalty
p_plain = curve(plain, :RO, :p; station = three[1], regime = 1, h = 1)
p_smooth = curve(smooth, :RO, :p; station = three[1], regime = 1, h = 1)
extrema(p_plain), extrema(p_smooth)
```

The penalized curve does not reach 0 or 1.

## What changes in the results

- `loglikelihood(g)` is the likelihood of the data at the penalized estimate, without the penalty.
- The likelihood term of a part fitted with an `additional_loss` is penalized (`fitinfo(g).likelihood.RR.penalized`). `aic`, `aicc` and `bic` raise an error for a penalized term and for a total that includes one, because the effective degrees of freedom are not computed in this version: compare penalized fits by a held-out likelihood (see [Comparing models](comparing.md)).

```@example penalty
try
    bic(smooth)
catch e
    e
end
```

- `fitalgorithm(g)` and `save_generator` keep the three helpers above. A function you wrote cannot be saved: `save_generator` raises an error, so refit instead.

## A function of your own

```julia
# a Gaussian prior with standard deviation 2 on the coefficients of every part of the AR(1) of TX
prior(phi, θ, p) = sum(abs2, θ) / (2 * 2.0^2)
g = fit(RegimeHMM(TX = Temperature()), obs, TwoStage(TX = AR1Fit(additional_loss = prior)))
```

A covariate GLM or GAM needs the covariates of a later release, and shrinking cells towards each other needs a joint fit: see the [deferred models](models/rain.md#Deferred-models). The cells of `Spliced` amounts can already be shrunk towards the fit of their station with the regimes pooled, with the `shrinkage = Shrink(λ)` of their `MaximumLikelihood` estimators (see [the spliced margins](models/rain.md#Spliced-margins)).
