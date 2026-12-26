using Markdown#src
import Pkg;#src
cd(@__DIR__)#src
Pkg.activate("../../docs/");#src

md"""
# [Several variables in space and time: the MSTWeatherGen model](@id TutoMST)
"""

md"""
This tutorial fits the multivariate space-time weather generator of [2024_obakrim_MultivariateSpacetimeStochastic](@citet) with `StochasticWeatherGenerators.jl`, on the data of the vignette of the R package [MSTWeatherGen](https://github.com/Chair-Geolearning/MSTWeatherGen): three variables (rain, wind and maximum temperature) at 108 SAFRAN cells in the south of France, from 2018 to 2021.
It follows the vignette step by step, prints a few statistics of the simulations against the data instead of plotting them, and ends with two variants: the label path imposed in the simulation, and smooth daily seasons.
The model is described on the [MSTWeatherGen page](../models/mstweathergen.md).

!!! note "This page is not run by the documentation"
    The fit takes several minutes, so the documentation shows the code without running it.
    Run the script with `julia --project=docs -t auto examples/v2/tuto_mstweathergen.jl`.
    With the environment variable `SWG_TUTO_SMALL=true`, it runs a very small case (12 cells, one year, few iterations) in a few minutes.
"""

md"""
## Set up
"""

md"""
### Packages

The model is in its own package, `StochasticWeatherGeneratorsMSTWeatherGen.jl`, loaded next to `StochasticWeatherGenerators.jl`. Its read-outs `covariance`, `parameters` and `marginal` are `public`, not exported: we call them through the short name `MST`.
"""

using CSV, DataFrames # File read and DataFrames

using Dates, Statistics, Random

using StochasticWeatherGenerators, StochasticWeatherGeneratorsMSTWeatherGen

using StochasticWeatherGenerators: dayofyear_Leap # the period index of a date, public but not exported

import StochasticWeatherGeneratorsMSTWeatherGen as MST

using Distributions: cdf

md"""
### Small or full run

The full run is the vignette's: 108 cells, 2018-2021 and at most 100 iterations of each step of the covariance fit.
`SWG_TUTO_SMALL=true` keeps the 12 cells nearest to Marseille, the year 2021 and 5 iterations, to check that the script runs.
"""

const SMALL = get(ENV, "SWG_TUTO_SMALL", "false") == "true"

first_day, last_day = SMALL ? (Date(2021), Date(2021, 12, 31)) : (Date(2018), Date(2021, 12, 31))

maxiters = SMALL ? 5 : 100

nsim = SMALL ? 3 : 5

Random.seed!(123)

md"""
## Data

The files of `assets/mstweathergen` are the data of the R package, converted once to CSV (see the README of the folder):
- `safran.csv` has the columns `DATE, STAID, RR, FF, TX`: the daily precipitation `RR` (mm), the wind speed `FF` (m/s) and the maximum temperature `TX` (°C) of each SAFRAN cell, from 2011 to 2021, without missing values;
- `stations.csv` has the coordinates `LON, LAT` of each cell (`STAID`);
- `weather_types.csv` has the weather type `z` (1 to 4) of each day.
"""

data_dir = pkgdir(StochasticWeatherGenerators, "assets", "mstweathergen")

safran = CSV.read(joinpath(data_dir, "safran.csv"), DataFrame);

first(safran, 5)

md"""
The rain at or below 0.1 mm is set to 0: 0.1 mm is a common wet-day threshold, and the resolution of the data.
"""

safran.RR[safran.RR.<=0.1] .= 0.0

cells = CSV.read(joinpath(data_dir, "stations.csv"), DataFrame)

weather_types = CSV.read(joinpath(data_dir, "weather_types.csv"), DataFrame);

md"""
The vignette validates the simulations at the cell nearest to Marseille.
"""

marseille = cells.STAID[argmin(@. (cells.LON - 5.37)^2 + (cells.LAT - 43.2965)^2)]

kept = SMALL ? cells.STAID[sortperm(@. (cells.LON - 5.37)^2 + (cells.LAT - 43.2965)^2)[1:12]] : cells.STAID

md"""
The table that `fit` takes has a date, a station id, the coordinates `LAT` and `LON` (the latent field needs the distances between the cells) and the variables.
"""

obs = innerjoin(safran, cells; on = :STAID)

obs = obs[(first_day .<= obs.DATE .<= last_day) .& in.(obs.STAID, Ref(Set(kept))), :]

println("$(length(kept)) cells, $(length(unique(obs.DATE))) days from $first_day to $last_day")

md"""
### The weather types

The R package computes its weather types in the fit: per season, a principal component analysis of the variables and a Gaussian mixture.
Here the weather types are given, as a path of dates and labels. The file holds the Viterbi path of the rain-occurrence HMM of `StochasticWeatherGenerators` (`Regimes(K = 4, season = 1)`), fitted to the wet days of the 108 cells (the script `make_weather_types.jl` of the same folder).
A label means the same weather type all year, and each of the four labels occurs in every month.
"""

display(combine(groupby(weather_types[first_day .<= weather_types.DATE .<= last_day, :], :z), nrow => :days))

md"""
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
"""

season = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)

estimator = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = maxiters)
## To fix a covariance parameter, give it the same lower and upper bound; e.g. without the regional term of the rain:
## PairwiseCensored(pairs = ..., lower = (w_1 = 0.0,), upper = (w_1 = 0.0,))

alg = MSTFit(covariance = estimator)

model = MSTWeatherGen(regimes = weather_types, season = season,
    variables = (RR = ZeroInflated(Empirical()), FF = Empirical(standardize = 2), TX = Empirical(standardize = 2)),
    transitions = Window(30), order = 1)

md"""
## Fit

`fit` takes the model, the data and the algorithm. `seed` fixes the draw of the pairs of cells, the only random part of the fit. The covariance is fitted for each (weather type, season) cell by the stepwise schedule of the R package: a Matérn start per variable, then spatial and temporal steps. `verbose = true` prints each cell. Each step runs at most `maxiters` iterations; the fit warns when some steps stop before converging.
"""

@time "Fit" swg = fit(model, obs, alg; seed = 0, verbose = true)

md"""
Printing the fitted generator shows the model as code, and the memory of the factors of the vector autoregression of the simulation (one set per weather type and season):
"""

display(swg)

md"""
`loglikelihood(swg)` is the composite log-likelihood of the pairs, summed over the (weather type, season) cells. Its term in `fitinfo(swg).likelihood` has the objective `:composite`, so `aic` and `bic` are not defined.
"""

display(fitinfo(swg).likelihood.covariance)

md"""
`params(swg).covariance` is the fitted covariance, a `CovarianceFit`; printing it gives the number of steps that stopped before converging.
"""

display(params(swg).covariance)

md"""
## The fitted parameters

### Transitions

`transitions(swg)` is the `K × K × 366` array of the transition probabilities of the weather types, counted on the consecutive days within 30 days of each day of the year. The probability that a type persists, in mid-January and mid-July:
"""

Q = transitions(swg)

mid_season = Dict("DJF" => dayofyear_Leap(Date(2000, 1, 15)), "MAM" => dayofyear_Leap(Date(2000, 4, 15)),
    "JJA" => dayofyear_Leap(Date(2000, 7, 15)), "SON" => dayofyear_Leap(Date(2000, 10, 15)))

seasons = ["DJF", "MAM", "JJA", "SON"]

display(DataFrame(weather_type = 1:4, January = [round(Q[k, k, mid_season["DJF"]], digits = 2) for k in 1:4],
    July = [round(Q[k, k, mid_season["JJA"]], digits = 2) for k in 1:4]))

md"""
### Margins

`MST.marginal(swg, v; station, regime, t)` is the law of the variable `v` at a cell, for a weather type and a period index: it has `cdf` and `quantile`. For the rain at Marseille, the dry probability $p_0$ and the 99 % quantile in mid-season, per weather type:
"""

rain_law(k, s) = MST.marginal(swg, :RR; station = marseille, regime = k, t = mid_season[s])

display(DataFrame(:season => seasons,
    (Symbol("p0_type$k") => [round(cdf(rain_law(k, s), 0.0), digits = 2) for s in seasons] for k in 1:4)...,
    (Symbol("q99_type$k") => [round(quantile(rain_law(k, s), 0.99), digits = 1) for s in seasons] for k in 1:4)...))

md"""
### The latent field

`MST.parameters(swg, k)` are the covariance parameters $\theta_k(t)$ of the weather type `k`, one vector over the period indices `1:366` per parameter: with seasons, they are constant within a season. `c_v` is the spatial range (km) of the variable `v` (in the order `RR, FF, TX`), `ν_v` its smoothness and `w_v` the weight of its purely temporal part.
"""

θ = MST.parameters(swg, 1)

display(DataFrame(:season => seasons,
    (name => [round(θ[name][mid_season[s]], sigdigits = 3) for s in seasons] for name in (:c_1, :c_2, :c_3, :ν_1, :ν_2, :ν_3, :w_1, :w_2, :w_3))...))

md"""
`MST.covariance(swg, k, t; lag)` is the `(p D) × (p D)` covariance of the latent field of the weather type `k` at the period index `t`, between days `lag` apart: its row `(v - 1) D + s` is the variable `v` at the cell `s`. At Marseille, the correlations between the variables on the same day and the correlation of each variable with the next day, per weather type in July:
"""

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

md"""
## Simulation

`simulate` draws the weather types from their transitions, then the latent field day by day by a vector autoregression of order 1 whose matrices come from the covariance of the weather type and season of the day, and maps it to the variables through the margins.
As in the vignette, we simulate the days of the data, here `nsim` members. `seed` fixes the ensemble, whatever the number of threads.
"""

sim_dates = first_day:last_day

@time "Simulation" sims = simulate(swg, sim_dates; nsim = nsim, seed = 1)

md"""
`sims[:RR]` is the array of the rain of size `D × N × nsim`, in the order of `stations(sims)`, and `sims[:regime]` the weather types.
The data are put in the same shape, with one member, through a `WeatherData`; `variables` keeps `FF`, a name without a known kind, as `fit` does.
"""

obs_data = WeatherData(obs; variables = [:RR, :FF, :TX], verbose = false)

@assert stations(obs_data) == stations(sims)

Y_obs = (RR = reshape(Matrix{Float64}(obs_data[:RR]), D, :, 1), FF = reshape(Matrix{Float64}(obs_data[:FF]), D, :, 1),
    TX = reshape(Matrix{Float64}(obs_data[:TX]), D, :, 1))

Y_sim = (RR = sims[:RR], FF = sims[:FF], TX = sims[:TX]);

md"""
## Results

We compare the simulations with the data by season, with the statistics of the validation plots of the vignette:
- the monthly means of the three variables at Marseille;
- the wet-day frequency, averaged over the cells;
- the lengths of the dry and wet spells, over all the cells;
- a few quantiles of each variable at Marseille.

The statistics of the simulations pool the members.
"""

season_of(d) = month(d) in (12, 1, 2) ? "DJF" : month(d) in 3:5 ? "MAM" : month(d) in 6:8 ? "JJA" : "SON"

days_of(s) = findall(d -> season_of(d) == s, sim_dates)

md"""
### Monthly means at Marseille
"""

monthly_mean(Y, v, m) = round(mean(Y[v][s_m, month.(sim_dates) .== m, :]), digits = 2)

display(DataFrame(month = 1:12, season = season_of.(Date.(2000, 1:12)),
    RR_obs = [monthly_mean(Y_obs, :RR, m) for m in 1:12], RR_sim = [monthly_mean(Y_sim, :RR, m) for m in 1:12],
    FF_obs = [monthly_mean(Y_obs, :FF, m) for m in 1:12], FF_sim = [monthly_mean(Y_sim, :FF, m) for m in 1:12],
    TX_obs = [monthly_mean(Y_obs, :TX, m) for m in 1:12], TX_sim = [monthly_mean(Y_sim, :TX, m) for m in 1:12]))

md"""
### Wet-day frequency

The frequency of the days with `RR > 0`, averaged over the cells, and the largest difference between the data and the simulations at a cell:
"""

wet_frequency(R, idx) = vec(mean(R[:, idx, :] .> 0, dims = (2, 3))) # one value per cell

mean_wet_frequency(R, s) = round(mean(wet_frequency(R, days_of(s))), digits = 3)

display(DataFrame(season = seasons,
    obs = [mean_wet_frequency(Y_obs.RR, s) for s in seasons],
    sim = [mean_wet_frequency(Y_sim.RR, s) for s in seasons],
    max_cell_difference = [round(maximum(abs.(wet_frequency(Y_sim.RR, days_of(s)) .- wet_frequency(Y_obs.RR, days_of(s)))), digits = 3) for s in seasons]))

md"""
### Dry and wet spells

The lengths of the runs of dry (`RR = 0`) and wet (`RR > 0`) days, with `pmf_spell`, at every cell. The days of a season are split into their runs of consecutive days (a winter is December to February), so a spell that crosses the end of a season is cut there.
"""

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

md"""
### Quantiles at Marseille

The 10 %, 50 % and 90 % quantiles of the maximum temperature and of the wind, and the 50 % and 90 % quantiles of the rain of the wet days:
"""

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

md"""
Each entry is `(data, simulations)`.
"""

md"""
## Simulation with the observed weather types

`given = (regime = z,)` imposes the label path `z` of the simulated days, instead of drawing it from the transitions. MSTWeatherGen takes no `past`: the latent field of the first day is drawn from its law on that day.
With the observed path, the simulations follow the sequence of weather types of the data period. The wet-day frequency per season, with the drawn and with the observed weather types:
"""

z_obs = weather_types.z[first_day .<= weather_types.DATE .<= last_day]

@time "Simulation given the weather types" sims_z = simulate(swg, sim_dates; nsim = nsim, seed = 2, given = (regime = z_obs,))

@assert all(sims_z[:regime] .== z_obs)

display(DataFrame(season = seasons,
    obs = [mean_wet_frequency(Y_obs.RR, s) for s in seasons],
    sim_drawn_types = [mean_wet_frequency(Y_sim.RR, s) for s in seasons],
    sim_given_types = [mean_wet_frequency(sims_z[:RR], s) for s in seasons]))

md"""
## Smooth daily seasons

Every seasonal quantity of the model is a function of the period index `t` (1 to 366). With `season = 1`, the parameters are trigonometric polynomials of degree 1 in `t` instead of constants per season: the margins, the dry probabilities, the transitions (unless `Window`) and the covariance parameters of each weather type change smoothly through the year.
The `Empirical` margins have one table per season, so they need seasons: with a smooth season, the margins are parametric, here a zero-inflated LogNormal law for the rain, a Weibull law for the wind and a Normal law for the temperature, each with seasonal parameters per weather type and cell.
A Gamma law for the rain still fails at 6 of the 108 cells, five of the driest weather type and one of the next: a cell where a weather type has only a few wet days adds the wet days of its nearest cells, as the `Empirical` tables do (`ZeroInflated(…; pool = NearestSites())`, the default), but in these six cells more than four in five of these wet days have 0.2 mm, the smallest rain above the threshold, and the fit drives the shape of the law to zero. The LogNormal law raises no error there, but its seasonal scale degenerates in 43 of the 108 cells of the driest weather type.
"""

smooth_model = MSTWeatherGen(regimes = weather_types, season = 1,
    variables = (RR = ZeroInflated(Parametric(LogNormal)), FF = Parametric(Weibull), TX = Parametric(Normal)),
    order = 1, nodes = 12)

md"""
This fit is much slower: the likelihood of each weather type evaluates one covariance structure per period index of its days, up to 366, against one per season. For the simulation, the factors of the vector autoregression are built at `nodes = 12` period indices spread over the year, and each day takes the nearest one.
The script fits it in the small run only; `SWG_TUTO_SMOOTH=true` fits it in the full run too.
"""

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

md"""
## Save and load the generator

`save_generator` writes the fitted generator as a JSON file, and `load_generator` reads it back; the factors of the simulation are rebuilt on load, so the loaded generator simulates the same members.
"""

let file = joinpath(mktempdir(), "mstweathergen.swg.json")
    save_generator(file, swg)
    swg_loaded = load_generator(file)
    a = simulate(swg, Date(2021, 1, 1):Date(2021, 3, 31); nsim = 2, seed = 7)
    b = simulate(swg_loaded, Date(2021, 1, 1):Date(2021, 3, 31); nsim = 2, seed = 7)
    display((same_simulation = a[:RR] == b[:RR] && a[:TX] == b[:TX],))
end

md"""
## Reproducibility
"""

using InteractiveUtils
InteractiveUtils.versioninfo()

md"""
Package list and version
"""

import Pkg;
Pkg.status()

println("peak memory (maxrss): ", Base.format_bytes(Sys.maxrss())) #src
