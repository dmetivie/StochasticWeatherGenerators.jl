```@meta
EditURL = "../../../examples/v2/tuto_mstweathergen.jl"
```

# [Several variables in space and time: the MSTWeatherGen model](@id TutoMST)

This tutorial fits the multivariate space-time weather generator of [2024_obakrim_MultivariateSpacetimeStochastic](@citet) with `StochasticWeatherGenerators.jl`, on the data of the vignette of the R package [MSTWeatherGen](https://github.com/Chair-Geolearning/MSTWeatherGen): three variables (rain, wind and maximum temperature) at 108 SAFRAN cells in the south of France, from 2018 to 2021.
It follows the vignette step by step, prints a few statistics of the simulations against the data instead of plotting them, and ends with two variants: the label path imposed in the simulation, and smooth daily seasons.
The model is described on the [MSTWeatherGen page](../models/mstweathergen.md).

!!! note "This page is not run by the documentation"
    The fit takes several minutes, so the documentation shows the code without running it.
    Run the script with `julia --project=docs -t auto examples/v2/tuto_mstweathergen.jl`.
    With the environment variable `SWG_TUTO_SMALL=true`, it runs a very small case (12 cells, one year, few iterations) in a few minutes.

## Set up

### Packages

The model is in its own package, `StochasticWeatherGeneratorsMSTWeatherGen.jl`, loaded next to `StochasticWeatherGenerators.jl`. Its read-outs `covariance`, `parameters` and `marginal` are `public`, not exported: we call them through the short name `MST`.

````julia
using CSV, DataFrames # File read and DataFrames

using Dates, Statistics, Random

using StochasticWeatherGenerators, StochasticWeatherGeneratorsMSTWeatherGen

using StochasticWeatherGenerators: dayofyear_Leap # the period index of a date, public but not exported

import StochasticWeatherGeneratorsMSTWeatherGen as MST

using Distributions: cdf
````

### Small or full run

The full run is the vignette's: 108 cells, 2018-2021 and at most 100 iterations of each step of the covariance fit.
`SWG_TUTO_SMALL=true` keeps the 12 cells nearest to Marseille, the year 2021 and 5 iterations, to check that the script runs.

````julia
const SMALL = get(ENV, "SWG_TUTO_SMALL", "false") == "true"

first_day, last_day = SMALL ? (Date(2021), Date(2021, 12, 31)) : (Date(2018), Date(2021, 12, 31))

maxiters = SMALL ? 5 : 100

nsim = SMALL ? 3 : 5

Random.seed!(123)
````

````
TaskLocalRNG()
````

## Data

The files of `assets/mstweathergen` are the data of the R package, converted once to CSV (see the README of the folder):
- `safran.csv` has the columns `DATE, STAID, RR, FF, TX`: the daily precipitation `RR` (mm), the wind speed `FF` (m/s) and the maximum temperature `TX` (°C) of each SAFRAN cell, from 2011 to 2021, without missing values;
- `stations.csv` has the coordinates `LON, LAT` of each cell (`STAID`);
- `weather_types.csv` has the weather type `z` (1 to 4) of each day.

````julia
data_dir = pkgdir(StochasticWeatherGenerators, "assets", "mstweathergen")

safran = CSV.read(joinpath(data_dir, "safran.csv"), DataFrame);

first(safran, 5)
````

```@raw html
<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;"><table class = "data-frame" style = "margin-bottom: 6px;"><thead><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;">Row</th><th style = "text-align: left;">DATE</th><th style = "text-align: left;">STAID</th><th style = "text-align: left;">RR</th><th style = "text-align: left;">FF</th><th style = "text-align: left;">TX</th></tr><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;"></th><th title = "Dates.Date" style = "text-align: left;">Date</th><th title = "Int64" style = "text-align: left;">Int64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th></tr></thead><tbody><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">1</td><td style = "text-align: left;">2011-01-01</td><td style = "text-align: right;">227</td><td style = "text-align: right;">0.0</td><td style = "text-align: right;">0.8</td><td style = "text-align: right;">7.7</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">2</td><td style = "text-align: left;">2011-01-01</td><td style = "text-align: right;">228</td><td style = "text-align: right;">0.0</td><td style = "text-align: right;">1.4</td><td style = "text-align: right;">7.8</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">3</td><td style = "text-align: left;">2011-01-01</td><td style = "text-align: right;">229</td><td style = "text-align: right;">0.0</td><td style = "text-align: right;">1.5</td><td style = "text-align: right;">7.8</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">4</td><td style = "text-align: left;">2011-01-01</td><td style = "text-align: right;">230</td><td style = "text-align: right;">0.0</td><td style = "text-align: right;">1.4</td><td style = "text-align: right;">7.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">5</td><td style = "text-align: left;">2011-01-01</td><td style = "text-align: right;">231</td><td style = "text-align: right;">0.0</td><td style = "text-align: right;">1.8</td><td style = "text-align: right;">5.7</td></tr></tbody></table></div>
```

The rain at or below 0.1 mm is set to 0: 0.1 mm is a common wet-day threshold, and the resolution of the data.

````julia
safran.RR[safran.RR.<=0.1] .= 0.0

cells = CSV.read(joinpath(data_dir, "stations.csv"), DataFrame)

weather_types = CSV.read(joinpath(data_dir, "weather_types.csv"), DataFrame);
````

The vignette validates the simulations at the cell nearest to Marseille.

````julia
marseille = cells.STAID[argmin(@. (cells.LON - 5.37)^2 + (cells.LAT - 43.2965)^2)]

kept = SMALL ? cells.STAID[sortperm(@. (cells.LON - 5.37)^2 + (cells.LAT - 43.2965)^2)[1:12]] : cells.STAID
````

````
108-element Vector{Int64}:
 227
 228
 229
 230
 231
 232
 233
 234
 235
 236
 255
 256
 257
 258
 259
 260
 261
 262
 263
 264
 284
 285
 286
 287
 288
 289
 290
 291
 292
 293
 312
 313
 314
 315
 316
 317
 318
 319
 320
 321
 339
 340
 341
 342
 343
 344
 345
 346
 347
 348
 366
 367
 368
 369
 370
 371
 372
 373
 374
 375
 393
 394
 395
 396
 397
 398
 399
 400
 401
 402
 420
 421
 422
 423
 424
 425
 426
 427
 428
 429
 443
 444
 445
 446
 447
 448
 449
 450
 451
 452
 461
 462
 463
 464
 465
 466
 467
 468
 475
 476
 477
 478
 479
 480
 488
 489
 490
 496
````

The table that `fit` takes has a date, a station id, the coordinates `LAT` and `LON` (the latent field needs the distances between the cells) and the variables.

````julia
obs = innerjoin(safran, cells; on = :STAID)

obs = obs[(first_day .<= obs.DATE .<= last_day) .& in.(obs.STAID, Ref(Set(kept))), :]

println("$(length(kept)) cells, $(length(unique(obs.DATE))) days from $first_day to $last_day")
````

````
108 cells, 1461 days from 2018-01-01 to 2021-12-31

````

### The weather types

The R package computes its weather types in the fit: per season, a principal component analysis of the variables and a Gaussian mixture.
Here the weather types are given, as a path of dates and labels. The file holds the Viterbi path of the rain-occurrence HMM of `StochasticWeatherGenerators` (`Regimes(K = 4, season = 1)`), fitted to the wet days of the 108 cells (the script `make_weather_types.jl` of the same folder).
A label means the same weather type all year, and each of the four labels occurs in every month.

````julia
display(combine(groupby(weather_types[first_day .<= weather_types.DATE .<= last_day, :], :z), nrow => :days))
````

````
4×2 DataFrame
 Row │ z      days
     │ Int64  Int64
─────┼──────────────
   1 │     1    352
   2 │     2    226
   3 │     3    349
   4 │     4    534

````

## The model

`MSTWeatherGen` takes the label path (`regimes`), the season of the model, a margin per variable, the estimator of the transitions, and the order of the vector autoregression of the simulation. The estimator of the covariance goes in the algorithm, `MSTFit(covariance = …)`, the third argument of `fit`. The vignette's call maps to it as follows:

| R (`MSTWeatherGen_Estim`, `calculate_AR_coefficients_matrices`) | here |
|:---|:---|
| `seasons = list(s1 = …, s4 = …)`, `by_season = TRUE` | `season = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)` |
| `precipitation = TRUE`, `names[1] = "Precipitation"` | `RR = ZeroInflated(Empirical())`, any name |
| `scale = TRUE` | `FF = Empirical(standardize = 2)`, `TX = Empirical(standardize = 2)` |
| `names_weather_types = names` (clustering in the fit) | `regimes = weather_types` (given) |
| the window counts of the transitions | `transitions = Window(30)` |
| `n1 = 3`, `n2 = 3` | `SampledPairs(ncenters = 3, npartners = 3)` |
| `tmax = 1`, `max_it = 100` | `MSTFit(covariance = PairwiseCensored(...; maxlag = 1, maxiters = 100))` |
| `AR_lag = 1` | `order = 1` |

Each margin has one table per season, weather type and cell:
- `ZeroInflated(Empirical())` is the transform of the R package for the rain: the dry days are an atom at 0 with probability $p_0$, the wet amounts have the empirical cdf $F$ with logistic tails, and the latent Gaussian value of an amount $y$ is $\Phi^{-1}(p_0 + (1 - p_0) F(y))$, censored below the threshold $\Phi^{-1}(p_0)$ on a dry day;
- `Empirical(standardize = 2)` first removes a smooth daily mean and standard deviation of each cell (trigonometric polynomials of degree 2, fitted on all the days), as the R package does with `scale = TRUE` and a moving average. The R package skips this step, with a warning, when the data have 5 years or fewer, so the vignette's run on 2018-2021 is in fact not standardized; here it is.

The covariance of the latent field of each weather type and season is a multivariate Gneiting-Matérn function of the distance and the time lag, fitted by the censored pairwise likelihood of `PairwiseCensored` on the pairs of cells drawn by `SampledPairs`: 3 centres spread over the cells by k-means, each with 3 partners drawn near it. Pairs of days are at most `maxlag = 1` day apart.

````julia
season = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)

estimator = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = maxiters)
# To fix a covariance parameter, give it the same lower and upper bound; e.g. without the regional term of the rain:
# PairwiseCensored(pairs = ..., lower = (w_1 = 0.0,), upper = (w_1 = 0.0,))

alg = MSTFit(covariance = estimator)

model = MSTWeatherGen(regimes = weather_types, season = season,
    variables = (RR = ZeroInflated(Empirical()), FF = Empirical(standardize = 2), TX = Empirical(standardize = 2)),
    transitions = Window(30), order = 1)
````

````
MSTWeatherGen(regimes = #= labels 1:4 on 4018 days, 2011-01-01 … 2021-12-31 =# nothing, variables = (RR = ZeroInflated(Empirical()), FF = Empirical(standardize = 2), TX = Empirical(standardize = 2)))
````

## Fit

`fit` takes the model, the data and the algorithm. `seed` fixes the draw of the pairs of cells, the only random part of the fit. The covariance is fitted for each (weather type, season) cell by the stepwise schedule of the R package: a Matérn start per variable, then spatial and temporal steps. `verbose = true` prints each cell. Each step runs at most `maxiters` iterations; the fit warns when some steps stop before converging.

````julia
@time "Fit" swg = fit(model, obs, alg; seed = 0, verbose = true)
````

````
FittedGenerator{MSTWeatherGen}: 108 stations, variables RR, FF, TX
  window: 2018-01-01 to 2021-12-31, Leap366()
  spec: MSTWeatherGen(regimes = #= labels 1:4 on 4018 days, 2011-01-01 … 2021-12-31 =# nothing, variables = (RR = ZeroInflated(Empirical()), FF = Empirical(standardize = 2), TX = Empirical(standardize = 2)))
  loglikelihood covariance: -770536.4087848729 (composite)
  seed: 0
  latent factors: 16 (label, node) cells of order 1 and 112 maps of the changes of cell, 128.14 MiB
````

Printing the fitted generator shows the model as code, and the memory of the factors of the vector autoregression of the simulation (one set per weather type and season):

````julia
display(swg)
````

````
FittedGenerator{MSTWeatherGen}: 108 stations, variables RR, FF, TX
  window: 2018-01-01 to 2021-12-31, Leap366()
  spec: MSTWeatherGen(regimes = #= labels 1:4 on 4018 days, 2011-01-01 … 2021-12-31 =# nothing, variables = (RR = ZeroInflated(Empirical()), FF = Empirical(standardize = 2), TX = Empirical(standardize = 2)))
  loglikelihood covariance: -770536.4087848729 (composite)
  seed: 0
  latent factors: 16 (label, node) cells of order 1 and 112 maps of the changes of cell, 128.14 MiB

````

`loglikelihood(swg)` is the composite log-likelihood of the pairs, summed over the (weather type, season) cells. Its term in `fitinfo(swg).likelihood` has the objective `:composite`, so `aic` and `bic` are not defined.

````julia
display(fitinfo(swg).likelihood.covariance)
````

````
LikelihoodTerm(-770536.4087848729, 624, 1461; objective = :composite)

````

`params(swg).covariance` is the fitted covariance, a `CovarianceFit`; printing it gives the number of steps that stopped before converging.

````julia
display(params(swg).covariance)
````

````
CovarianceFit(3 variables, 4 labels, season = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11), 156 coefficients per label, 57 of 128 steps not converged)

````

## The fitted parameters

### Transitions

`transitions(swg)` is the `K × K × 366` array of the transition probabilities of the weather types, counted on the consecutive days within 30 days of each day of the year. The probability that a type persists, in mid-January and mid-July:

````julia
Q = transitions(swg)

mid_season = Dict("DJF" => dayofyear_Leap(Date(2000, 1, 15)), "MAM" => dayofyear_Leap(Date(2000, 4, 15)),
    "JJA" => dayofyear_Leap(Date(2000, 7, 15)), "SON" => dayofyear_Leap(Date(2000, 10, 15)))

seasons = ["DJF", "MAM", "JJA", "SON"]

display(DataFrame(weather_type = 1:4, January = [round(Q[k, k, mid_season["DJF"]], digits = 2) for k in 1:4],
    July = [round(Q[k, k, mid_season["JJA"]], digits = 2) for k in 1:4]))
````

````
4×3 DataFrame
 Row │ weather_type  January  July
     │ Int64         Float64  Float64
─────┼────────────────────────────────
   1 │            1     0.46     0.07
   2 │            2     0.33     0.24
   3 │            3     0.43     0.19
   4 │            4     0.5      0.72

````

### Margins

`MST.marginal(swg, v; station, regime, t)` is the law of the variable `v` at a cell, for a weather type and a period index: it has `cdf` and `quantile`. For the rain at Marseille, the dry probability $p_0$ and the 99 % quantile in mid-season, per weather type:

````julia
rain_law(k, s) = MST.marginal(swg, :RR; station = marseille, regime = k, t = mid_season[s])

display(DataFrame(:season => seasons,
    (Symbol("p0_type$k") => [round(cdf(rain_law(k, s), 0.0), digits = 2) for s in seasons] for k in 1:4)...,
    (Symbol("q99_type$k") => [round(quantile(rain_law(k, s), 0.99), digits = 1) for s in seasons] for k in 1:4)...))
````

````
4×9 DataFrame
 Row │ season  p0_type1  p0_type2  p0_type3  p0_type4  q99_type1  q99_type2  q99_type3  q99_type4
     │ String  Float64   Float64   Float64   Float64   Float64    Float64    Float64    Float64
─────┼────────────────────────────────────────────────────────────────────────────────────────────
   1 │ DJF         0.08      0.9       0.92      0.99       62.5        0.9        1.3        0.0
   2 │ MAM         0.09      0.79      0.89      1.0        36.4        3.1        6.1        0.0
   3 │ JJA         0.11      0.85      0.86      1.0        48.6        2.2        6.3        0.0
   4 │ SON         0.06      0.69      0.79      1.0        76.2        1.4        2.7        0.0

````

### The latent field

`MST.parameters(swg, k)` are the covariance parameters $\theta_k(t)$ of the weather type `k`, one vector over the period indices `1:366` per parameter: with seasons, they are constant within a season. `c_v` is the spatial range (km) of the variable `v` (in the order `RR, FF, TX`), `ν_v` its smoothness and `w_v` the weight of its purely temporal part.

````julia
θ = MST.parameters(swg, 1)

display(DataFrame(:season => seasons,
    (name => [round(θ[name][mid_season[s]], sigdigits = 3) for s in seasons] for name in (:c_1, :c_2, :c_3, :ν_1, :ν_2, :ν_3, :w_1, :w_2, :w_3))...))
````

````
4×10 DataFrame
 Row │ season  c_1      c_2      c_3      ν_1      ν_2      ν_3      w_1      w_2      w_3
     │ String  Float64  Float64  Float64  Float64  Float64  Float64  Float64  Float64  Float64
─────┼─────────────────────────────────────────────────────────────────────────────────────────
   1 │ DJF        4.98     91.1    368.0   10.2      0.331    0.382    0.681    0.261   0.177
   2 │ MAM        1.36     58.0    128.0   50.0      0.609    0.682    0.752    0.264   0.203
   3 │ JJA       31.5     107.0     75.7    0.836    0.311    0.8      0.241    0.112   0.451
   4 │ SON       96.4      58.0    178.0    0.449    0.415    0.555    0.534    0.422   0.0754

````

`MST.covariance(swg, k, t; lag)` is the `(p D) × (p D)` covariance of the latent field of the weather type `k` at the period index `t`, between days `lag` apart: its row `(v - 1) D + s` is the variable `v` at the cell `s`. At Marseille, the correlations between the variables on the same day and the correlation of each variable with the next day, per weather type in July:

````julia
D = length(stations(swg))

s_m = findfirst(==(string(marseille)), string.(stations(swg)))

row(v, s) = (v - 1) * D + s

let t = mid_season["JJA"]
    C0 = [MST.covariance(swg, k, t) for k in 1:4]
    C1 = [MST.covariance(swg, k, t; lag = 1) for k in 1:4]
    display(DataFrame(weather_type = 1:4,
        RR_FF = [round(C0[k][row(1, s_m), row(2, s_m)], digits = 2) for k in 1:4],
        RR_TX = [round(C0[k][row(1, s_m), row(3, s_m)], digits = 2) for k in 1:4],
        FF_TX = [round(C0[k][row(2, s_m), row(3, s_m)], digits = 2) for k in 1:4],
        RR_lag1 = [round(C1[k][row(1, s_m), row(1, s_m)], digits = 2) for k in 1:4],
        FF_lag1 = [round(C1[k][row(2, s_m), row(2, s_m)], digits = 2) for k in 1:4],
        TX_lag1 = [round(C1[k][row(3, s_m), row(3, s_m)], digits = 2) for k in 1:4]))
end
````

````
4×7 DataFrame
 Row │ weather_type  RR_FF    RR_TX    FF_TX    RR_lag1  FF_lag1  TX_lag1
     │ Int64         Float64  Float64  Float64  Float64  Float64  Float64
─────┼────────────────────────────────────────────────────────────────────
   1 │            1    -0.03    -0.41    -0.26     0.03     0.45     0.15
   2 │            2    -0.35     0.06    -0.29     0.29     0.62     0.6
   3 │            3    -0.24    -0.06    -0.48     0.51     0.25     0.67
   4 │            4     0.04    -0.31    -0.49     0.52     0.43     0.7

````

## Simulation

`simulate` draws the weather types from their transitions, then the latent field day by day by a vector autoregression of order 1 whose matrices come from the covariance of the weather type and season of the day, and maps it to the variables through the margins.
As in the vignette, we simulate the days of the data, here `nsim` members. `seed` fixes the ensemble, whatever the number of threads.

````julia
sim_dates = first_day:last_day

@time "Simulation" sims = simulate(swg, sim_dates; nsim = nsim, seed = 1)
````

````
WeatherSimulation{Float64}: 5 members × 108 stations × 1461 days (2018-01-01 to 2021-12-31)
  variables: RR, FF, TX, regime
  members: 1:5, seed 1, generator MSTWeatherGen
````

`sims[:RR]` is the array of the rain of size `D × N × nsim`, in the order of `stations(sims)`, and `sims[:regime]` the weather types.
The data are put in the same shape, with one member, through a `WeatherData`; `variables` keeps `FF`, a name without a known kind, as `fit` does.

````julia
obs_data = WeatherData(obs; variables = [:RR, :FF, :TX], verbose = false)

@assert stations(obs_data) == stations(sims)

Y_obs = (RR = reshape(Matrix{Float64}(obs_data[:RR]), D, :, 1), FF = reshape(Matrix{Float64}(obs_data[:FF]), D, :, 1),
    TX = reshape(Matrix{Float64}(obs_data[:TX]), D, :, 1))

Y_sim = (RR = sims[:RR], FF = sims[:FF], TX = sims[:TX]);
````

## Results

We compare the simulations with the data by season, with the statistics of the validation plots of the vignette:
- the monthly means of the three variables at Marseille;
- the wet-day frequency, averaged over the cells;
- the lengths of the dry and wet spells, over all the cells;
- a few quantiles of each variable at Marseille.

The statistics of the simulations pool the members.

````julia
season_of(d) = month(d) in (12, 1, 2) ? "DJF" : month(d) in 3:5 ? "MAM" : month(d) in 6:8 ? "JJA" : "SON"

days_of(s) = findall(d -> season_of(d) == s, sim_dates)
````

````
days_of (generic function with 1 method)
````

### Monthly means at Marseille

````julia
monthly_mean(Y, v, m) = round(mean(Y[v][s_m, month.(sim_dates) .== m, :]), digits = 2)

display(DataFrame(month = 1:12, season = season_of.(Date.(2000, 1:12)),
    RR_obs = [monthly_mean(Y_obs, :RR, m) for m in 1:12], RR_sim = [monthly_mean(Y_sim, :RR, m) for m in 1:12],
    FF_obs = [monthly_mean(Y_obs, :FF, m) for m in 1:12], FF_sim = [monthly_mean(Y_sim, :FF, m) for m in 1:12],
    TX_obs = [monthly_mean(Y_obs, :TX, m) for m in 1:12], TX_sim = [monthly_mean(Y_sim, :TX, m) for m in 1:12]))
````

````
12×8 DataFrame
 Row │ month  season  RR_obs   RR_sim   FF_obs   FF_sim   TX_obs   TX_sim
     │ Int64  String  Float64  Float64  Float64  Float64  Float64  Float64
─────┼─────────────────────────────────────────────────────────────────────
   1 │     1  DJF        1.48     1.32     4.2      3.79    10.71    10.98
   2 │     2  DJF        0.64     1.77     3.55     3.97    11.99    12.19
   3 │     3  MAM        0.61     1.03     4.04     4.08    14.56    14.72
   4 │     4  MAM        2.33     1.62     3.45     3.91    17.86    17.43
   5 │     5  MAM        1.62     1.94     3.83     3.88    21.11    21.37
   6 │     6  JJA        0.68     0.99     3.63     3.89    26.82    26.46
   7 │     7  JJA        0.34     0.54     3.73     3.84    29.95    29.72
   8 │     8  JJA        0.8      0.5      3.65     3.7     29.35    29.36
   9 │     9  SON        1.91     2.49     3.16     3.92    25.66    25.57
  10 │    10  SON        4.5      3.35     3.82     3.31    19.77    19.85
  11 │    11  SON        4.6      4.17     3.36     3.37    14.74    14.79
  12 │    12  DJF        1.93     1.58     3.39     3.46    11.68    11.57

````

### Wet-day frequency

The frequency of the days with `RR > 0`, averaged over the cells, and the largest difference between the data and the simulations at a cell:

````julia
wet_frequency(R, idx) = vec(mean(R[:, idx, :] .> 0, dims = (2, 3))) # one value per cell

mean_wet_frequency(R, s) = round(mean(wet_frequency(R, days_of(s))), digits = 3)

display(DataFrame(season = seasons,
    obs = [mean_wet_frequency(Y_obs.RR, s) for s in seasons],
    sim = [mean_wet_frequency(Y_sim.RR, s) for s in seasons],
    max_cell_difference = [round(maximum(abs.(wet_frequency(Y_sim.RR, days_of(s)) .- wet_frequency(Y_obs.RR, days_of(s)))), digits = 3) for s in seasons]))
````

````
4×4 DataFrame
 Row │ season  obs      sim      max_cell_difference
     │ String  Float64  Float64  Float64
─────┼───────────────────────────────────────────────
   1 │ DJF       0.344    0.354                0.025
   2 │ MAM       0.34     0.344                0.018
   3 │ JJA       0.179    0.167                0.029
   4 │ SON       0.371    0.357                0.029

````

### Dry and wet spells

The lengths of the runs of dry (`RR = 0`) and wet (`RR > 0`) days, with `pmf_spell`, at every cell. The days of a season are split into their runs of consecutive days (a winter is December to February), so a spell that crosses the end of a season is cut there.

````julia
consecutive_runs(idx) = [idx[a:b] for (a, b) in zip([1; findall(diff(idx) .> 1) .+ 1], [findall(diff(idx) .> 1); length(idx)])]

function spell_lengths(R, idx, wet::Bool)
    out = Int[]
    for run in consecutive_runs(idx), m in axes(R, 3), s in axes(R, 1)
        append!(out, pmf_spell(view(R, s, run, m) .> 0, wet))
    end
    return out
end

function spell_statistics(R, s, wet) # the mean, the 90 % quantile and the maximum of the lengths
    x = spell_lengths(R, days_of(s), wet)
    return (round(mean(x), digits = 2), quantile(x, 0.9), maximum(x))
end

let rows = [(s, wet ? "wet" : "dry", spell_statistics(Y_obs.RR, s, wet), spell_statistics(Y_sim.RR, s, wet)) for s in seasons for wet in (false, true)]
    display(DataFrame(season = [r[1] for r in rows], spell = [r[2] for r in rows],
        mean_obs = [r[3][1] for r in rows], mean_sim = [r[4][1] for r in rows],
        q90_obs = [r[3][2] for r in rows], q90_sim = [r[4][2] for r in rows],
        max_obs = [r[3][3] for r in rows], max_sim = [r[4][3] for r in rows]))
end
````

````
8×8 DataFrame
 Row │ season  spell   mean_obs  mean_sim  q90_obs  q90_sim  max_obs  max_sim
     │ String  String  Float64   Float64   Float64  Float64  Int64    Int64
─────┼────────────────────────────────────────────────────────────────────────
   1 │ DJF     dry         3.74      3.72      8.0      8.0       27       43
   2 │ DJF     wet         1.93      2.04      4.0      4.0       11       16
   3 │ MAM     dry         4.58      4.18     10.0     10.0       32       38
   4 │ MAM     wet         2.38      2.26      5.0      5.0       14       18
   5 │ JJA     dry         7.33      7.72     17.0     19.0       76       79
   6 │ JJA     wet         1.67      1.62      3.0      3.0        8       14
   7 │ SON     dry         3.9       3.84      8.0      8.0       29       34
   8 │ SON     wet         2.37      2.17      5.0      4.0       21       14

````

### Quantiles at Marseille

The 10 %, 50 % and 90 % quantiles of the maximum temperature and of the wind, and the 50 % and 90 % quantiles of the rain of the wet days:

````julia
function marseille_quantile(Y, v, s, p; wet = false)
    x = vec(Y[v][s_m, days_of(s), :])
    return round(quantile(wet ? filter(>(0), x) : x, p), digits = 1)
end

both_quantiles(v, s, p; wet = false) = (marseille_quantile(Y_obs, v, s, p; wet), marseille_quantile(Y_sim, v, s, p; wet))

display(DataFrame(season = seasons,
    TX_q10 = [both_quantiles(:TX, s, 0.1) for s in seasons],
    TX_q50 = [both_quantiles(:TX, s, 0.5) for s in seasons],
    TX_q90 = [both_quantiles(:TX, s, 0.9) for s in seasons],
    FF_q50 = [both_quantiles(:FF, s, 0.5) for s in seasons],
    FF_q90 = [both_quantiles(:FF, s, 0.9) for s in seasons],
    RR_wet_q50 = [both_quantiles(:RR, s, 0.5; wet = true) for s in seasons],
    RR_wet_q90 = [both_quantiles(:RR, s, 0.9; wet = true) for s in seasons]))
````

````
4×8 DataFrame
 Row │ season  TX_q10        TX_q50        TX_q90        FF_q50      FF_q90      RR_wet_q50  RR_wet_q90
     │ String  Tuple…        Tuple…        Tuple…        Tuple…      Tuple…      Tuple…      Tuple…
─────┼────────────────────────────────────────────────────────────────────────────────────────────────────
   1 │ DJF     (7.4, 7.3)    (11.6, 11.7)  (15.3, 15.3)  (3.2, 3.2)  (6.8, 7.0)  (1.9, 1.9)  (10.8, 11.7)
   2 │ MAM     (12.6, 12.5)  (17.6, 17.9)  (23.5, 23.3)  (3.0, 3.1)  (7.1, 7.4)  (1.8, 1.9)  (13.6, 12.0)
   3 │ JJA     (24.6, 24.4)  (28.9, 28.8)  (32.6, 32.3)  (3.0, 3.1)  (6.8, 7.1)  (1.2, 1.4)  (10.5, 11.2)
   4 │ SON     (12.8, 13.1)  (19.6, 19.9)  (27.6, 27.4)  (2.8, 2.8)  (6.6, 6.7)  (2.2, 2.2)  (25.3, 24.5)

````

Each entry is `(data, simulations)`.

## Simulation with the observed weather types

`given = (regime = z,)` imposes the label path `z` of the simulated days, instead of drawing it from the transitions. MSTWeatherGen takes no `past`: the latent field of the first day is drawn from its law on that day.
With the observed path, the simulations follow the sequence of weather types of the data period. The wet-day frequency per season, with the drawn and with the observed weather types:

````julia
z_obs = weather_types.z[first_day .<= weather_types.DATE .<= last_day]

@time "Simulation given the weather types" sims_z = simulate(swg, sim_dates; nsim = nsim, seed = 2, given = (regime = z_obs,))

@assert all(sims_z[:regime] .== z_obs)

display(DataFrame(season = seasons,
    obs = [mean_wet_frequency(Y_obs.RR, s) for s in seasons],
    sim_drawn_types = [mean_wet_frequency(Y_sim.RR, s) for s in seasons],
    sim_given_types = [mean_wet_frequency(sims_z[:RR], s) for s in seasons]))
````

````
Simulation given the weather types: 4.839472 seconds (1.60 M allocations: 111.921 MiB, 133.81% compilation time)
4×4 DataFrame
 Row │ season  obs      sim_drawn_types  sim_given_types
     │ String  Float64  Float64          Float64
─────┼───────────────────────────────────────────────────
   1 │ DJF       0.344            0.354            0.342
   2 │ MAM       0.34             0.344            0.333
   3 │ JJA       0.179            0.167            0.177
   4 │ SON       0.371            0.357            0.372

````

## Smooth daily seasons

Every seasonal quantity of the model is a function of the period index `t` (1 to 366). With `season = 1`, the parameters are trigonometric polynomials of degree 1 in `t` instead of constants per season: the margins, the dry probabilities, the transitions (unless `Window`) and the covariance parameters of each weather type change smoothly through the year.
The `Empirical` margins have one table per season, so they need seasons: with a smooth season, the margins are parametric, here a zero-inflated LogNormal law for the rain, a Weibull law for the wind and a Normal law for the temperature, each with seasonal parameters per weather type and cell.
A Gamma law for the rain still fails at 6 of the 108 cells, five of the driest weather type and one of the next: a cell where a weather type has only a few wet days adds the wet days of its nearest cells, as the `Empirical` tables do (`ZeroInflated(…; pool = NearestSites())`, the default), but in these six cells more than four in five of these wet days have 0.2 mm, the smallest rain above the threshold, and the fit drives the shape of the law to zero. The LogNormal law raises no error there, but its seasonal scale degenerates in 43 of the 108 cells of the driest weather type.

````julia
smooth_model = MSTWeatherGen(regimes = weather_types, season = 1,
    variables = (RR = ZeroInflated(Parametric(LogNormal)), FF = Parametric(Weibull), TX = Parametric(Normal)),
    order = 1, nodes = 12)
````

````
MSTWeatherGen(regimes = #= labels 1:4 on 4018 days, 2011-01-01 … 2021-12-31 =# nothing, season = 1, variables = (RR = ZeroInflated(Parametric(LogNormal)), FF = Parametric(Weibull), TX = Parametric(Normal)))
````

This fit is much slower: the likelihood of each weather type evaluates one covariance structure per period index of its days, up to 366, against one per season. For the simulation, the factors of the vector autoregression are built at `nodes = 12` period indices spread over the year, and each day takes the nearest one.
The script fits it in the small run only; `SWG_TUTO_SMOOTH=true` fits it in the full run too.

````julia
const RUN_SMOOTH = get(ENV, "SWG_TUTO_SMOOTH", string(SMALL)) == "true"

if RUN_SMOOTH
    @time "Fit, smooth seasons" swg_smooth = fit(smooth_model, obs, alg; seed = 0, verbose = false)
    sims_smooth = simulate(swg_smooth, sim_dates; nsim = nsim, seed = 1)
    display(DataFrame(season = seasons,
        obs = [mean_wet_frequency(Y_obs.RR, s) for s in seasons],
        sim_seasons = [mean_wet_frequency(Y_sim.RR, s) for s in seasons],
        sim_smooth = [mean_wet_frequency(sims_smooth[:RR], s) for s in seasons]))
    display(DataFrame(month = 1:12,
        TX_obs = [monthly_mean(Y_obs, :TX, m) for m in 1:12], TX_seasons = [monthly_mean(Y_sim, :TX, m) for m in 1:12],
        TX_smooth = [monthly_mean((TX = sims_smooth[:TX],), :TX, m) for m in 1:12]))
end
````

## Save and load the generator

`save_generator` writes the fitted generator as a JSON file, and `load_generator` reads it back; the factors of the simulation are rebuilt on load, so the loaded generator simulates the same members.

````julia
let file = joinpath(mktempdir(), "mstweathergen.swg.json")
    save_generator(file, swg)
    swg_loaded = load_generator(file)
    a = simulate(swg, Date(2021, 1, 1):Date(2021, 3, 31); nsim = 2, seed = 7)
    b = simulate(swg_loaded, Date(2021, 1, 1):Date(2021, 3, 31); nsim = 2, seed = 7)
    display((same_simulation = a[:RR] == b[:RR] && a[:TX] == b[:TX],))
end
````

````
(same_simulation = true,)

````

## Reproducibility

````julia
using InteractiveUtils
InteractiveUtils.versioninfo()
````

````
Julia Version 1.13.5
Commit f7631d1875 (2026-12-10 07:42 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Windows (x86_64-w64-mingw32)
  CPU: 28 × 13th Gen Intel(R) Core(TM) i7-13850HX
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, raptorlake)
  GC: Built with stock GC
Threads: 4 default, 1 interactive, 4 GC (on 28 virtual cores)

````

Package list and version

````julia
import Pkg;
Pkg.status()
````

````
Status `.\docs\Project.toml`
⌃ [336ed68f] CSV v0.10.17
  [13f3f980] CairoMakie v0.15.17
  [a93c6f00] DataFrames v1.8.3
  [1313f7d8] DataFramesMeta v0.15.7
⌃ [31c24e10] Distributions v0.25.134
  [e30172f5] Documenter v1.20.0
  [daee34ce] DocumenterCitations v1.5.0
  [d12716ef] DocumenterInterLinks v1.1.0
  [db073c08] GeoMakie v0.7.18
  [4138dd39] JLD v0.13.5
  [b964fa9f] LaTeXStrings v1.4.1
  [d3d80556] LineSearches v7.8.2
  [98b081ad] Literate v2.21.1
  [436b0209] NaturalEarth v0.1.1
⌃ [7f7a1694] Optimization v5.9.1
⌃ [36348300] OptimizationOptimJL v0.4.24
  [3d8e1505] SmoothPeriodicStatsModels v4.3.0 `..\SmoothPeriodicStatsModels`
  [2913bbd2] StatsBase v0.34.14
  [3eadb0b9] StochasticWeatherGenerators v2.0.0 `.`
  [5d2e8c4a] StochasticWeatherGeneratorsBlocks v1.1.0 `lib\StochasticWeatherGeneratorsBlocks`
  [f9e87b90] StochasticWeatherGeneratorsCore v1.0.0 `lib\StochasticWeatherGeneratorsCore`
  [d528aed6] StochasticWeatherGeneratorsMSTWeatherGen v0.1.0 `lib\StochasticWeatherGeneratorsMSTWeatherGen`
  [b17f4e92] StochasticWeatherGeneratorsRegimeHMM v1.0.1 `lib\StochasticWeatherGeneratorsRegimeHMM`
  [4d62a1f8] StochasticWeatherGeneratorsSpaceTime v0.1.0 `lib\StochasticWeatherGeneratorsSpaceTime`
  [24886db2] StochasticWeatherGeneratorsWilks v1.0.0 `lib\StochasticWeatherGeneratorsWilks`
  [bd369af6] Tables v1.14.0
  [ade2ca70] Dates v1.11.0
  [b77e0a4c] InteractiveUtils v1.11.0
  [9a3f8284] Random v1.11.0
Info Packages marked with ⌃ have new versions available and may be upgradable.

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

