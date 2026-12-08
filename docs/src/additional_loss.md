# Penalized fits

`additional_loss` adds a term to the negative log-likelihood that a block optimizes, for a penalized likelihood. Use it to keep seasonal curves smooth, to get finite coefficients in cells with few observations, or to put a prior on the coefficients (a MAP estimate). It is a keyword of the blocks and of the regimes, with the name and the calling convention of the `additional_loss` of NeuralPDE.jl.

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

The keyword is in `Occurrence`, `Mixture`, `Variable` (and `Temperature`), `Difference` and `Regimes`. A block with several parts takes it in each part:

```julia
Rain(occurrence = Occurrence(additional_loss = DifferencePenalty(100.0)),
     amount = Mixture(Exponential, 2; additional_loss = CurvePenalty(10.0)))
Temperature(additional_loss = RidgePenalty(1.0))
```

`Occurrence(season = Monthly())` does not take an `additional_loss`: the monthly tables are closed form.

## An example: a smoother occurrence in a sparse cell

Fit the rain occurrence of three stations on five years, with a seasonal degree of 6, so that the cells of a regime that is rarely visited have few days. Without a penalty the probability of rain of a cell reaches exactly 0 or 1.

```@example penalty
using StochasticWeatherGenerators, DataFrames, Dates

obs = example_data(:france10_rr)
three = parse.(Int, pretrained(:france10_K4_d1_m1).stations[1:3])
obs = obs[obs.STAID .∈ Ref(three) .&& Date(2000) .<= obs.DATE .<= Date(2004, 12, 31), :]

occurrence(loss) = RegimeHMM(
    regimes = Regimes(pretrained(:france10_K4_d1_m1)),
    RR = Rain(occurrence = Occurrence(season = 6, additional_loss = loss), amount = nothing, copula = nothing))

plain = fit(obs, occurrence(nothing); seed = 1, verbose = false)
smooth = fit(obs, occurrence(DifferencePenalty(100.0)); seed = 1, verbose = false)
nothing # hide
```

The probability of rain of the first station in regime 1, after a dry day (`h = 1`), over the year:

```@example penalty
p_plain = curve(plain, :RO, :p; station = three[1], regime = 1, h = 1)
p_smooth = curve(smooth, :RO, :p; station = three[1], regime = 1, h = 1)
extrema(p_plain), extrema(p_smooth)
```

The penalized curve does not reach 0 or 1.

## What changes in the results

- `loglikelihood(g)` is the likelihood of the data at the penalized estimate, without the penalty.
- `aic`, `aicc` and `bic` raise an error for a generator that has an `additional_loss` in a block or in the regimes, because the effective degrees of freedom are not computed in this version: compare penalized fits by a held-out likelihood.

```@example penalty
try
    bic(smooth)
catch e
    e
end
```

- `spec(g)` and `save_generator` keep the three helpers above. A function you wrote cannot be saved: refit after loading.

## A function of your own

```julia
# a Gaussian prior with standard deviation 2 on the coefficients of every part of the TX model
prior(phi, θ, p) = sum(abs2, θ) / (2 * 2.0^2)
RegimeHMM(TX = Temperature(additional_loss = prior))
```

A covariate GLM or GAM needs the covariates of a later release, and shrinking cells towards each other needs a joint fit: see the [deferred models](models/rain.md#Deferred-models). The cells of `Spliced` amounts can already be shrunk towards the fit of their station with the regimes pooled, with the `shrinkage` of `Seasonal` and `SeasonalProbability` (see [the spliced margins](models/rain.md#Spliced-margins)).
