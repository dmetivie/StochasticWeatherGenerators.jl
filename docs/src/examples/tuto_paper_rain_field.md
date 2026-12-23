```@meta
EditURL = "../../../examples/v2/tuto_paper_rain_field.jl"
```

````julia
import Pkg;
````

# [Rain amounts with a conditional latent field (the paper model)](@id TutoRainField)

This tutorial fits the whole rain model of the paper [**Spatio-temporal generation of precipitation using a Hidden Markov Model, extended extreme distributions and conditional Gaussian fields**](https://hal.science/hal-05523768/) with `StochasticWeatherGenerators.jl`.
It extends the [spatial occurrence tutorial](@ref TutoSHMMSpa) with the rainfall amounts, in three steps that one `fit` call performs:
1. the **regimes**: a seasonal HMM with `K = 4` hidden states whose emission is the *spatial* Bernoulli model (stations are tied by a latent Gaussian field inside each regime), `Regimes(K = 4, emission = Spatial(...))`;
2. the **margins**: at each station and in each regime, the wet-day amounts follow a uniform law on `[0.1, 1]` mm (the rounding of the gauges) with a seasonal probability, and `1 + EGPD` above 1 mm, where the extended generalized Pareto distribution (EGPD) has seasonal parameters, `Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; ...))`;
3. the **dependence of the amounts**: a Gaussian field with a Gneiting-Matérn space-time covariance, conditioned on the occurrence through the dry probability $p^{dry}$ of each site, `ConditionalField(GneitingMatern; ...)`.

The four combinations of an independent or spatial occurrence with a Gaussian copula or the conditional field form a 2 × 2 grid of models, which we fit and compare at the end.

The conditional field is in a separate package, `StochasticWeatherGeneratorsSpaceTime.jl`, because it needs heavier dependencies (`TruncatedMVN.jl`, `BesselK.jl`). It is loaded next to `StochasticWeatherGenerators.jl`.

## Set up

### Packages and functions

````julia
using CSV, DataFrames # File read and DataFrames

using Dates, Logging

using StatsBase, Random

using Distributions
````

The main package is `StochasticWeatherGenerators.jl`. The conditional field is `StochasticWeatherGeneratorsSpaceTime.jl` (`ConditionalField`, `PairwiseCensored`, `GneitingMatern`).
The tail of the amounts (the `EGPD`) has no derivative in its parameter $\kappa$, so it is fitted by a derivative-free solver, `NelderMead`. The spatial regimes are fitted with a quasi-Newton solver with a backtracking line search, `LBFGS(linesearch = BackTracking())`, and so is the covariance of the field (the default of `PairwiseCensored`).

````julia
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime

using StochasticWeatherGenerators: my_color, dayofyear_Leap, vec_triu, shortname # plot and data utilities, public but not exported

using OptimizationOptimJL: LBFGS, NelderMead # the optimization algorithms

using LineSearches: BackTracking

import SmoothPeriodicStatsModels as SPSM # the regime model (`curve(hmm, :R)`)

import StochasticWeatherGeneratorsBlocks as Blocks # `marginal` and `pit`, public but not exported

import StochasticWeatherGeneratorsCore as SWGC # `member`, public but not exported
````

### Fast or full run

The paper fits 26 stations over 1973-2023 with the full number of iterations, which takes a long time.
By default (`FAST = true`) this tutorial uses the 10 stations of `example_data(:france10_rr)` over 1990-2019 and fewer iterations, and runs in about 15 to 20 minutes on 28 threads (a third of it is compilation).
Start Julia with `julia -t auto` to use all the threads, and set the environment variable `SWG_TUTO_FAST=false` for the full run.

````julia
const FAST = get(ENV, "SWG_TUTO_FAST", "true") == "true"

Random.seed!(123)
````

````
TaskLocalRNG()
````

### Settings for plotting

Plots are made with [Makie.jl](https://docs.makie.org/) and its `CairoMakie` backend.

````julia
using CairoMakie, LaTeXStrings

plots_colors = [RGBf(0.0, 0.606, 0.979), RGBf(0.889, 0.436, 0.278), RGBf(0.242, 0.643, 0.304), RGBf(0.764, 0.444, 0.824),
    RGBf(0.676, 0.556, 0.094), RGBf(0.0, 0.666, 0.681), RGBf(0.931, 0.367, 0.576), RGBf(0.777, 0.51, 0.146)] # Plots.jl default colors

set_theme!(theme_latexfonts(); fontsize=16, palette=(color=plots_colors,))

my_palette(K) = plots_colors[my_color.(1:K, K)] # blue for k = 1 (∼wetter) and orange for k = K (∼driest)

month_days = vcat(dayofyear_Leap.(Date.(2000, 1:12)), 366) # x ticks for day of the year plots

month_letters = vcat(string.(first.(monthabbr.(1:12))), "");
````

### Global parameters

The period of the seasonal models is the number of days in a year of 366 days, February 29 included. The number of hidden states is `K = 4`.

````julia
T = 366

K = 4

my_pal = my_palette(K);
````

## Data

### The stations and the rainfall data

In the full run, the data are the ECA&D files of `weather_files/ECA_blend_rr`, from 1973-01-01 to 2023-12-31. The files have a few missing days.
A generator of version 2 needs complete data, so we keep the stations with at most 50 missing days and set their missing amounts to 0.0 (a dry day), printing the counts. The paper's code instead drops any station with a gap.
The fast run reads `example_data(:france10_rr)` (100% valid data) and restricts it to 1990-2019, with the same treatment.

````julia
files = pkgdir(StochasticWeatherGenerators, "weather_files")

all_staid = sort(parse.(Int, [m.captures[1] for f in readdir(joinpath(files, "ECA_blend_rr")) for m in [match(r"^RR_STAID0*(\d+)\.txt$", f)] if m !== nothing]))

first_day, last_day = FAST ? (Date(1990), Date(2019, 12, 31)) : (Date(1973), Date(2023, 12, 31))

raw = if FAST
    df = example_data(:france10_rr)
    df[first_day.<=df.DATE.<=last_day, :]
else
    Logging.with_logger(Logging.NullLogger()) do # one warning per station with missing values, summarised below
        read_stations(ECA(), all_staid, files; var="RR", dates=(first_day, last_day), stations_file=joinpath(files, "stations.txt"))
    end
end

max_missing = 50

nmissing = combine(groupby(raw, :STAID), :RR => (r -> count(ismissing, r)) => :missing)

keep = nmissing.STAID[nmissing.missing.<=max_missing]

obs = transform(raw[raw.STAID.∈Ref(keep), :], :RR => ByRow(x -> coalesce(x, 0.0)) => :RR)

println("stations kept: $(length(keep)) of $(nrow(nmissing)); dropped for more than $max_missing missing days: ", setdiff(nmissing.STAID, keep))
for r in eachrow(nmissing[0 .< nmissing.missing.<=max_missing, :])
    println("STAID $(r.STAID): $(r.missing) missing days set to 0.0")
end
````

````
stations kept: 10 of 10; dropped for more than 50 missing days: Int64[]

````

The station names are in the file `stations.txt`. We keep the stations of the data, in the order of the data, and shorten their names.

````julia
STAID = unique(obs.STAID)

D = length(STAID)

station_all = CSV.read(joinpath(files, "stations.txt"), DataFrame, header=18, normalizenames=true, ignoreemptyrows=true)

station_name = [shortname(rstrip(station_all.STANAME[findfirst(==(id), station_all.STAID)])) for id in STAID]

LAT_idx = [first(df.LAT) for df in groupby(obs, :STAID)] # decimal degrees, already in the data

LON_idx = [first(df.LON) for df in groupby(obs, :STAID)]

staid_lat = sortperm(LAT_idx, rev=true); # from North to South
````

### Date range

The model is fitted on the days of `window`. The first day of the data is not in the window: it is the initial condition of the first day, `Y_past`.
Both the occurrence (a Bernoulli chain of memory one day) and the dry probability $p^{dry}$ of the field need the previous day. This is the `order = 1` of the paper's code.

````julia
every_day = sort(unique(obs.DATE))

window = (first(every_day)+Day(1)):last(every_day)

N = length(window)

RR = stack([df.RR for df in groupby(obs, :STAID)]; dims=1) # D × (N + 1), in mm

@assert size(RR, 2) == N + 1

RRwin = RR[:, 2:end]; # D × N, the days of the window

println("$D stations, $N days from $(first(window)) to $(last(window))")
````

````
10 stations, 10956 days from 1990-01-02 to 2019-12-31

````

### Map of stations

````julia
p_stations = let
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel="Longitude", ylabel="Latitude", aspect=DataAspect(), width=400, height=350)
    scatter!(ax, LON_idx, LAT_idx, markersize=10, color=plots_colors[1])
    text!(ax, LON_idx, LAT_idx, text=station_name, fontsize=10, offset=(5, 5))
    xlims!(ax, minimum(LON_idx) - 1, maximum(LON_idx) + 3)
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-25.png)

## The model

A generator is described by its specification. Here `RegimeHMM` has the regimes and one rain block `RR`, whose parts are the occurrence (default: a smooth Bernoulli chain of memory one and degree one), the amounts and the dependence of the amounts (`dependence`).
The specification holds only the law. How each part is estimated is the algorithm, `TwoStage(regimes = …, RR = (occurrence = …, amount = …, dependence = …))`, the third argument of `fit`; the parts it does not name get their default estimator.

### The margins

The amount of a wet day is uniform on `[0.1, 1.0]` mm with a seasonal probability $p(t)$ (a logit of degree 2 fitted by maximum likelihood of the daily counts, by Newton's method, as the paper's code does now; the paper fitted it by least squares on the daily proportions, the estimator `weight = LogitLeastSquares()`), and above 1 mm it is `1 + EGPD(κ, σ, ξ)`.
The three parameters of the EGPD are smooth periodic functions of degree 2 of the day of the year, fitted by Nelder-Mead on the likelihood with a penalty that pulls $\kappa(t)$ towards 1 (`CurveTarget`): this is the estimator `MaximumLikelihood` of the `tail`.
A first fit of the station with the regimes pooled (`pooled_maxiters`) starts the fit of each regime and station.

````julia
margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season=2); at=1.0, weight=SeasonalProbability(season=2))

margins_estimator = (tail=MaximumLikelihood(init=(κ=1.0, σ=5.0, ξ=0.8), solver=NelderMead(),
    maxiters=FAST ? 2000 : 10_000, pooled_maxiters=FAST ? 1000 : 5_000,
    additional_loss=CurveTarget(:κ; target=1.0, scale=0.1)),)
````

````
(tail = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 2000, pooled_maxiters = 1000, additional_loss = CurveTarget(:κ)),)
````

### The conditional field

On a day, a site is wet when a latent Gaussian variable is above the threshold $\Phi^{-1}(p^{dry})$, where $p^{dry}$ is the dry probability of the occurrence model at that site (given its regime and previous day). The amount is the quantile of its margin at the level that the variable has *above* the threshold.
The latent field has a Gneiting-Matérn covariance in space and time, and each day is drawn given its `lag = 10` previous days: this is `sampler = ForwardSampler()`, the default and the sampler of the paper. `sampler = GibbsSampler(sweeps = 3)` would then redraw each day given its `lag` previous and `lag` next days. Its six parameters (the range `c` in km and `a` in days, `α`, `β`, `δ` and the smoothness `ν`) are fitted by a pairwise censored likelihood (`PairwiseCensored`), on the amounts rebuilt with the margins.
Rounded small amounts have ties, which `ties = :jitter` breaks with a uniform jitter of step `resolution = 0.1` before building the latent field.

````julia
field = ConditionalField(GneitingMatern; lag=10, ties=:jitter, resolution=0.1)

field_estimator = PairwiseCensored(maxdist=2 // 3, maxlag=10, maxiters=FAST ? 20 : 100)
````

````
PairwiseCensored(maxiters = 20)
````

The estimator starts from the constants of the paper's code (`default_start`), within the bounds `default_bounds` (`(lower, upper)` for each parameter); `PairwiseCensored(start = …, lower = …, upper = …)` changes them:

````julia
display((start=StochasticWeatherGeneratorsSpaceTime.default_start(GneitingMatern), bounds=StochasticWeatherGeneratorsSpaceTime.default_bounds(GneitingMatern)))
````

````
(start = (c = 280.0, a = 0.6666666666666666, α = 1.0, β = 0.5, δ = 0.1, ν = 0.5), bounds = (c = (200.0, 1000.0), a = (0.1, 10.0), α = (0.0, 1.0), β = (0.0, 1.0), δ = (0.0, 10.0), ν = (0.1, 10.0)))

````

!!! note
    The default starting point puts $\alpha = 1$ on its upper bound, as the paper's code does. The bounded optimizer (`Fminbox`) then warns "Initial position cannot be on the boundary of the box" and moves it to the interior. This warning is expected.

### The regimes

`Regimes(K = 4, emission = Spatial(range0 = 500))` is a seasonal HMM whose emission is the spatial Bernoulli model, started with the range $R_k(t) = R_0 = 500$ km. The range of each regime is a smooth periodic curve of degree 1.
Its estimator `SpatialEM(init = BaumWelch(starts = 5), ...)` first fits the independent HMM (the best of `starts = 5` random slice-by-slice starts, each followed by Baum-Welch), then starts the spatial HMM from it and fits it by the modified EM of the paper.
The spatial likelihood is estimated by quasi-Monte Carlo with `QMC_m` points, and the range is updated on the pairs closer than `pair_fraction` times the largest distance. The fast run only does one start and `maxiter = 3` spatial EM iterations (5 and 20 in the paper's code).

````julia
independent = Regimes(K=K)

independent_estimator = BaumWelch(starts=FAST ? 1 : 5)

spatial = Regimes(K=K, emission=Spatial(range0=500))

spatial_estimator = SpatialEM(init=BaumWelch(starts=FAST ? 1 : 5), QMC_m=30, pair_fraction=0.3, maxiter=FAST ? 3 : 20, maxiters_R=100)
````

````
SpatialEM(maxiter = 3)
````

### The 2 × 2 grid

An independent or spatial occurrence, and a Gaussian copula or the conditional field for the amounts, give four models, each with its algorithm. `g22` is the model of the paper, and `g11` is the default of the package.

````julia
g11 = RegimeHMM(regimes=independent, RR=Rain()) # independent occurrence, Gaussian copula of the amounts (the default)

g12 = RegimeHMM(regimes=independent, RR=Rain(amount=margins, dependence=field)) # independent occurrence, conditional field

g21 = RegimeHMM(regimes=spatial, RR=Rain(amount=margins)) # spatial occurrence, Gaussian copula

g22 = RegimeHMM(regimes=spatial, RR=Rain(amount=margins, dependence=field)) # the paper model

grid_specs = ["g11" => g11, "g12" => g12, "g21" => g21, "g22" => g22]

grid_algs = Dict(
    "g11" => TwoStage(regimes=independent_estimator),
    "g12" => TwoStage(regimes=independent_estimator, RR=(amount=margins_estimator, dependence=field_estimator)),
    "g21" => TwoStage(regimes=spatial_estimator, RR=(amount=margins_estimator,)),
    "g22" => TwoStage(regimes=spatial_estimator, RR=(amount=margins_estimator, dependence=field_estimator)))

display(DataFrame(model=first.(grid_specs),
    occurrence=["independent", "independent", "spatial", "spatial"],
    amounts=["mixture of exponentials", "spliced EGPD", "spliced EGPD", "spliced EGPD"],
    dependence=["Gaussian copula", "conditional field", "Gaussian copula", "conditional field"]))
````

````
4×4 DataFrame
 Row │ model   occurrence   amounts                  dependence
     │ String  String       String                   String
─────┼─────────────────────────────────────────────────────────────────
   1 │ g11     independent  mixture of exponentials  Gaussian copula
   2 │ g12     independent  spliced EGPD             conditional field
   3 │ g21     spatial      spliced EGPD             Gaussian copula
   4 │ g22     spatial      spliced EGPD             conditional field

````

A fitted model reports one log-likelihood term per part in `fitinfo(g).likelihood`, each with its objective and numerics. The log-likelihood of a spatial occurrence is estimated by quasi-Monte Carlo (numerics `:mc`), and the conditional field is fitted by a pairwise likelihood (objective `:composite`), for which `aic`, `bic` and `aicc` are not defined.

## Fit the paper model

`fit` takes the model, the data and the algorithm, and the `window` of days. `seed` makes the fit reproducible whatever the number of threads. The solver of the HMM is the one given to `fit`; the margins and the covariance use the solvers of their own estimators.
This call replaces the whole `fit_rain_generator` of the paper's code (`fit_real_data.jl`, lines 139-147):

| paper code | here |
|:---|:---|
| `fit_occurrences`: slices, independent EM, spatial EM | `Regimes(emission = Spatial(...))`, fitted by `SpatialEM(...)` |
| `viterbi(hmm, Y, Y_past; n2t)` | the regime path of the fit, `decode(swg)` |
| `fit_margins(R, z, n2t)`: pooled fit, then one fit per regime and station | `Rain(amount = Spliced(...))`, fitted by `MaximumLikelihood(...)` |
| `dry_probability(hmm, z, Y, Y_past, n2t)` | computed by the `Rain` block (`pdry`) |
| `fit_latent_covariance(...)` | `Rain(dependence = ConditionalField(...))`, fitted by `PairwiseCensored(...)` |

The slice fits and the M-steps of the EM warn each time they stop at their iteration cap, which is expected here.

````julia
@time "Fit the paper model g22" swg = fit(g22, obs, grid_algs["g22"]; window=window, solver=LBFGS(linesearch=BackTracking()), seed=0, verbose=true)
````

````
FittedGenerator{RegimeHMM}: 10 stations, variables RR
  window: 1990-01-02 to 2019-12-31, Leap366()
  spec: RegimeHMM(regimes = Regimes(emission = Spatial()), RR = Rain(amount = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0, weight = SeasonalProbability(season = 2)), dependence = ConditionalField(GneitingMatern; ties = :jitter)))
  loglikelihood regimes: -55639.82552513414 (marginal, mc)
  loglikelihood RR: -104527.97346920264 (composite, penalized)
  seed: 0
````

Printing the fitted generator shows the model that was resolved, as code, and `fitalgorithm(swg)` the algorithm with every default filled in:

````julia
display(swg)

display(fitalgorithm(swg))
````

````
FittedGenerator{RegimeHMM}: 10 stations, variables RR
  window: 1990-01-02 to 2019-12-31, Leap366()
  spec: RegimeHMM(regimes = Regimes(emission = Spatial()), RR = Rain(amount = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0, weight = SeasonalProbability(season = 2)), dependence = ConditionalField(GneitingMatern; ties = :jitter)))
  loglikelihood regimes: -55639.82552513414 (marginal, mc)
  loglikelihood RR: -104527.97346920264 (composite, penalized)
  seed: 0
TwoStage(regimes = SpatialEM(maxiter = 3), RR = (occurrence = OccurrenceFit(), amount = (tail = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 2000, pooled_maxiters = 1000, additional_loss = CurveTarget(:κ)), weight = MaximumLikelihood()), dependence = PairwiseCensored(maxiters = 20)))

````

The Stage-1 information of the regimes is in `fitinfo(swg).history.regimes`. `best_iteration` is the iteration of the spatial EM with the highest quasi-Monte Carlo log-likelihood, and `independent` the fit of the independent HMM that started it:

````julia
display(fitinfo(swg).history.regimes)
````

````
(converged = false, iterations = 3, loglikelihood = -55639.82552513414, complete_loglikelihood = -57993.41390117936, best_iteration = 3, logtots = [-55814.72652071418, -55688.50312897597, -55639.82552513414], independent = (converged = true, iterations = 313, loglikelihood = -56573.376850993576))

````

## Visualization of the fitted parameters

### Transition matrix

`transitions(swg)` is the array of the transition matrices $Q_t$, of size `K × K × T`.

````julia
Q = transitions(swg)

p_transition = let
    fig = Figure()
    for k in 1:K
        row, col = fldmod1(k, 2)
        ax = Axis(fig[row, col], limits=(0, 367, 0, 1), xticks=(month_days, month_letters), width=400, height=200)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for l in 1:K
            lines!(ax, 1:T, Q[k, l, :], color=my_pal[l], linewidth=1.75, label=L"Q_{%$(k)\to %$(l)}")
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
        axislegend(ax, position=:ct, nbanks=K, framevisible=false, colgap=6, patchlabelgap=2)
    end
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-47.png)

### Spatial range of the regimes

The seasonal range $R_k(t)$ of the spatial HMM is the correlation length of the latent field of the occurrences in the regime $k$. It is read from the regime model with `curve(regime_model(swg), :R)`, of size `K × T`.

````julia
p_range = let
    Rk = SPSM.curve(regime_model(swg), :R)
    fig = Figure()
    ax = Axis(fig[1, 1], title="Spatial range per hidden state", ylabel="Range (km)", xticks=(month_days, month_letters), width=500, height=300)
    for k in 1:K
        lines!(ax, 1:T, Rk[k, :], color=my_pal[k], label=L"k = %$k", linewidth=2)
    end
    Legend(fig[1, 2], ax, framevisible=false)
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-49.png)

### Margins

For one station, `curve(swg, :RR, :κ; station, regime)` (and `:σ`, `:ξ`) are the seasonal parameters of the EGPD tail, and `curve(swg, :RR, :splice; ...)` is the probability $\mathbb{P}(R \leq 1\ \mathrm{mm} \mid R > 0.1\ \mathrm{mm})$ of the uniform body.
Without `regime` the curve is a `K × T` matrix.

````julia
j1 = first(staid_lat) # the northernmost station

p_margins = let
    fig = Figure()
    for (i, (par, ttl)) in enumerate([(:κ, L"\kappa"), (:σ, L"\sigma\ (\mathrm{mm})"), (:ξ, L"\xi"), (:splice, L"\mathbb{P}(R \leq 1 \mid R > 0.1)")])
        row, col = fldmod1(i, 2)
        ax = Axis(fig[row, col], title=ttl, xticks=(month_days, month_letters), width=380, height=200)
        C = curve(swg, :RR, par; station=STAID[j1])
        for k in 1:K
            lines!(ax, 1:T, C[k, :], color=my_pal[k], linewidth=2, label=L"k = %$k")
        end
        i == 2 && axislegend(ax, position=:rt, framevisible=false, nbanks=2)
    end
    Label(fig[0, 1:2], station_name[j1], fontsize=18)
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-51.png)

The law of one cell, at the station `s`, in the regime `k` and on the day `t`, is a `SplicedDistribution` that has the usual `cdf`, `quantile` and `logpdf`:

````julia
marginal_example = Blocks.marginal(swg, :RR; station=STAID[j1], regime=1, t=180)

display((p_wet_body=marginal_example.p, median_amount=quantile(marginal_example, 0.5), q99_amount=quantile(marginal_example, 0.99)))
````

````
(p_wet_body = 0.19324744908161282, median_amount = 4.473658994844172, q99_amount = 37.831942244297636)

````

### Probability integral transform

`Blocks.pit(swg, :RR; ties = :jitter)` returns the dates and the probability integral transform of the wet amounts of the training data under their fitted law: a `D × N` matrix, `NaN` for dry days. If the margins are right, it is uniform. The rounding to 0.1 mm makes ties, which `ties = :jitter` breaks as for the field.

````julia
pit_dates, U_pit = Blocks.pit(swg, :RR; ties=:jitter, rng=Xoshiro(1))

p_pit = let
    probs = range(0.0, 1.0, length=201)
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel="Uniform quantile", ylabel="Empirical quantile of the PIT", aspect=DataAspect(), width=350, height=350)
    ablines!(ax, 0, 1, color=:black)
    for (j, s) in enumerate(STAID)
        u = filter(!isnan, U_pit[j, :])
        lines!(ax, probs, quantile(u, probs), color=(plots_colors[1], 0.6), label=j == 1 ? "stations" : nothing)
    end
    axislegend(ax, position=:rb, framevisible=false)
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-55.png)

### The field

The fitted field is `swg[:RR].dependence`. Its `structure` is a `GneitingMatern` with the fields `σ² c a α β δ ν` (the variance is fixed to 1), and `loglik` is the composite log-likelihood of the pairs.

````julia
field_fit = swg[:RR].dependence

display(field_fit.structure)

display((loglik=field_fit.loglik, converged=field_fit.converged, iterations=field_fit.iterations, pairs=field_fit.npairs))
````

````
GneitingMatern(1.0, 326.69, 0.97711, 1.0, 1.0, 1.6811, 0.39653)
(loglik = -1.9712191321291865e6, converged = true, iterations = 10, pairs = (37, 84))

````

The pairwise likelihood is flat in some directions: the fit can end on a bound of `lower` or `upper`, as `α` and `β` do in the fast run, and the estimate changes from one data set to another. With the fast settings it is only indicative.

The covariance of the latent field between the stations at the time lag $u$ days is `correlation(swg, :RR; lag = u)`, a `D × D` matrix. We plot it against the distance between stations, for the lags 0 to 3.

````julia
distance_matrix = field_fit.distances # km, in the order of the stations

p_cov = let
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel="Distance (km)", ylabel="Covariance of the latent field", width=450, height=300)
    h = vec_triu(distance_matrix)
    o = sortperm(h)
    for (i, u) in enumerate(0:3)
        c = vec_triu(correlation(swg, :RR; lag=u))
        lines!(ax, h[o], c[o], color=plots_colors[i], linewidth=2, label="lag $u day(s)")
    end
    axislegend(ax, position=:rt, framevisible=false)
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-60.png)

## Simulation

`simulate` generates the ensemble over the days of the window. The regimes are simulated by the spatial HMM and, given the occurrence, the amounts by the conditional field, day after day.
The field draws a truncated multivariate normal for each day, so it is slower than a Gaussian copula. `seed` fixes the whole ensemble, whatever the number of threads.

````julia
Nb = FAST ? 20 : 50

@time "Simulations Z, Y, RR (g22)" sims = simulate(swg, window; nsim=Nb, seed=1)
````

````
WeatherSimulation{Float64}: 20 members × 10 stations × 10956 days (1990-01-02 to 2019-12-31)
  variables: RR, regime
  members: 1:20, seed 1, generator RegimeHMM
````

The result `sims[:RR]` is the array of the amounts of size `D × N × Nb`, and `sims[:regime]` the hidden states. The occurrence is `sims[:RR] .> 0`.

````julia
rs = sims[:RR]; # D × N × Nb, in mm

zs = sims[:regime]; # N × Nb
````

## Results

We compare the observations with the simulations with a few statistics of each station or pair of stations:
- the wet-day frequency, the mean amount of a wet day and its 99% quantile, and the median of the annual maxima;
- the correlation of the occurrences between stations, and the (Spearman) rank correlation of the amounts of two stations on the days that both are wet;
- the rank correlation of the amount of a station with the one of the next day, when both are wet.

````julia
years = year.(window)

idx_year = [findall(==(y), years) for y in unique(years)];

wet_frequency(R) = vec(mean(R .> 0, dims=2))

mean_wet(R) = [mean(filter(>(0), r)) for r in eachrow(R)]

q99_wet(R) = [quantile(filter(>(0), r), 0.99) for r in eachrow(R)]

annual_max(R) = [median([maximum(R[s, idx]) for idx in idx_year]) for s in axes(R, 1)]

occurrence_correlation(R) = cor(Float64.(R .> 0), dims=2)

function amount_correlation(R; minpairs=30) # NaN when two stations have fewer than `minpairs` common wet days
    W = R .> 0
    C = fill(NaN, size(R, 1), size(R, 1))
    for i in axes(R, 1), j in (i+1):size(R, 1)
        both = findall(W[i, :] .& W[j, :])
        length(both) >= minpairs && (C[i, j] = C[j, i] = corspearman(R[i, both], R[j, both]))
    end
    return C
end

function lag1_correlation(R)
    out = Float64[]
    for r in eachrow(R)
        both = findall((r[1:end-1] .> 0) .& (r[2:end] .> 0))
        push!(out, corspearman(r[both], r[both.+1]))
    end
    return out
end

statistics(R) = (wet=wet_frequency(R), mean=mean_wet(R), q99=q99_wet(R), maximum=annual_max(R), cor_occ=vec_triu(occurrence_correlation(R)),
    cor_amount=vec_triu(amount_correlation(R)), lag1=lag1_correlation(R))

nanmean(x) = mean(filter(!isnan, x))

function simulated_statistics(rs) # mean over the members of each statistic
    S = [statistics(@view rs[:, :, m]) for m in axes(rs, 3)]
    return (; (name => [nanmean([s[name][i] for s in S]) for i in eachindex(S[1][name])] for name in keys(S[1]))...)
end

stats_obs = statistics(RRwin);

stats_sim = simulated_statistics(rs);
````

### Wet frequency, amounts and annual maxima

````julia
p_stats = let
    fig = Figure()
    panels = [(:wet, "Wet-day frequency"), (:mean, "Mean wet-day amount (mm)"), (:q99, "99% quantile of wet-day amounts (mm)"), (:maximum, "Median annual maximum (mm)")]
    for (i, (name, ttl)) in enumerate(panels)
        row, col = fldmod1(i, 2)
        ax = Axis(fig[row, col], title=ttl, xlabel="Observations", ylabel="Simulations", aspect=DataAspect(), width=300, height=300)
        x, y = stats_obs[name], stats_sim[name]
        lims = extrema(vcat(x, y))
        ablines!(ax, 0, 1, color=:black)
        scatter!(ax, x, y, color=plots_colors[2])
        limits!(ax, lims[1] - 0.05 * (lims[2] - lims[1]), lims[2] + 0.05 * (lims[2] - lims[1]), lims[1] - 0.05 * (lims[2] - lims[1]), lims[2] + 0.05 * (lims[2] - lims[1]))
    end
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-68.png)

The relative error of the four statistics, averaged over the stations:

````julia
relative_error(name) = mean(abs.(stats_sim[name] .- stats_obs[name]) ./ stats_obs[name])

display((; (name => round(relative_error(name), digits=3) for name in (:wet, :mean, :q99, :maximum))...))
````

````
(wet = 0.005, mean = 0.025, q99 = 0.024, maximum = 0.064)

````

### Spell distribution

The lengths of the dry and wet spells of two stations, the northernmost and the southernmost, in the observations (blue) and in the simulations (the envelope of the members, in grey and red).

````julia
make_range(y, step=1) = range(extrema(y)..., step=step)

p_spell = let
    ys = rs .> 0
    Y = RRwin .> 0
    fig = Figure()
    for (i, j) in enumerate((first(staid_lat), last(staid_lat))), (c, (dw, label)) in enumerate([(0, "dry"), (1, "wet")])
        ax = Axis(fig[i, c], title="$(station_name[j]), $label spells", xlabel=(i == 2 ? "Nb of days" : ""), ylabel=(c == 1 ? "PMF" : ""), yscale=log10, width=300, height=200)
        all_spells = [pmf_spell(ys[j, :, m], dw) for m in 1:Nb]
        histo_spell = pmf_spell(Y[j, :], dw)
        spell_range = 1:1:(1+maximum(vcat(reduce(vcat, all_spells), histo_spell)))
        errorlinehist!(ax, all_spells, bins=spell_range, normalization=:probability, errortype=:percentile, percentiles=[0, 100], centertype=:median, color=:red, secondarycolor=:grey, secondaryalpha=0.4)
        errorlinehist!(ax, [histo_spell], bins=spell_range, normalization=:probability, errortype=:percentile, color=:blue, linewidth=1.5, alpha=0.8)
        xlims!(ax, 0, 2 + 1.5maximum(histo_spell))
        ylims!(ax, 1e-4, 1)
    end
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-72.png)

### Correlations

The correlations of the amounts of two stations, plotted against their distance, show the spatial dependence of the intensities that the conditional field is made for. The correlation of the amounts of a station with the next day shows its dependence in time, which a Gaussian copula (independent from one day to the next) cannot have.

````julia
p_cor = let
    h = vec_triu(distance_matrix)
    fig = Figure()
    ax1 = Axis(fig[1, 1], title="Occurrences", xlabel="Distance (km)", ylabel="Correlation", width=330, height=260)
    scatter!(ax1, h, stats_obs.cor_occ, color=plots_colors[1], label="Obs", markersize=7)
    scatter!(ax1, h, stats_sim.cor_occ, color=plots_colors[2], label="Sim", markersize=7)
    axislegend(ax1, position=:rt, framevisible=false)
    ax2 = Axis(fig[1, 2], title="Amounts, common wet days", xlabel="Distance (km)", width=330, height=260)
    scatter!(ax2, h, stats_obs.cor_amount, color=plots_colors[1], markersize=7)
    scatter!(ax2, h, stats_sim.cor_amount, color=plots_colors[2], markersize=7)
    lo, hi = extrema(vcat(stats_obs.lag1, stats_sim.lag1))
    ax3 = Axis(fig[1, 3], title="Amounts, next day", xlabel="Observations", ylabel="Simulations", limits=(lo - 0.02, hi + 0.02, lo - 0.02, hi + 0.02), aspect=1, width=260, height=260)
    ablines!(ax3, 0, 1, color=:black)
    scatter!(ax3, stats_obs.lag1, stats_sim.lag1, color=plots_colors[2])
    resize_to_layout!(fig)
    fig
end
````
![](tuto_paper_rain_field-74.png)

The mean squared errors of the correlations (occurrence and amounts), and the mean rank correlation of the amount with the one of the next day:

````julia
mse(name, stats=stats_sim) = mean(abs2, skipmissing(ifelse.(isnan.(stats_obs[name]) .| isnan.(stats[name]), missing, stats_obs[name] .- stats[name])))

display((mse_occurrence=mse(:cor_occ), mse_amount=mse(:cor_amount), lag1_obs=mean(stats_obs.lag1), lag1_sim=mean(stats_sim.lag1)))
````

````
(mse_occurrence = 0.0005698342614409812, mse_amount = 0.0029475536488857775, lag1_obs = 0.17478987080191835, lag1_sim = 0.1028044344515445)

````

## The 2 × 2 grid, fitted

We fit `g11` and `g21` on the same data, simulate them and compare the same statistics with the paper model `g22`.
`loglikelihood(g; by = :regimes)` and `loglikelihood(g; by = :RR)` are the log-likelihoods of the regimes and of the rain block; they have different objectives, so `loglikelihood(g)` does not add them. The one of a spatial occurrence is estimated by quasi-Monte Carlo, and for the conditional field the block counts the margins only, so these values are indicative, and `bic`, `aic` and `aicc` throw for a composite likelihood.

The grid is fitted in the fast run only (`SWG_TUTO_GRID=true` fits it in the full run too). `g12` is not fitted by default: with the independent occurrence, the optimization of the pairwise likelihood of the field was much slower (15 to 25 minutes in the fast run, against a few minutes for `g22`). Set `SWG_TUTO_G12=true` to fit it.

````julia
const RUN_GRID = get(ENV, "SWG_TUTO_GRID", string(FAST)) == "true"

const RUN_G12 = get(ENV, "SWG_TUTO_G12", "false") == "true"

grid_fitted = RUN_GRID ? [name for name in ("g11", "g12", "g21") if name != "g12" || RUN_G12] : String[]

grid_names = [name for name in first.(grid_specs) if name == "g22" || name in grid_fitted]

grid = Dict{String,Any}("g22" => swg)

grid_sims = Dict{String,Any}("g22" => rs)

for name in grid_fitted
    grid[name] = @time "Fit $name" fit(Dict(grid_specs)[name], obs, grid_algs[name]; window=window, solver=LBFGS(linesearch=BackTracking()), seed=0, verbose=false)
    grid_sims[name] = @time "Simulations $name" simulate(grid[name], window; nsim=Nb, seed=1)[:RR]
end

if RUN_GRID
    grid_stats = Dict(name => (name == "g22" ? stats_sim : simulated_statistics(grid_sims[name])) for name in grid_names)
    display(DataFrame(model=grid_names,
        loglikelihood_regimes=[loglikelihood(grid[name]; by=:regimes) for name in grid_names],
        loglikelihood_RR=[loglikelihood(grid[name]; by=:RR) for name in grid_names],
        mse_occurrence=[mse(:cor_occ, grid_stats[name]) for name in grid_names],
        mse_amount=[mse(:cor_amount, grid_stats[name]) for name in grid_names],
        lag1_sim=[mean(grid_stats[name].lag1) for name in grid_names],
        relative_error_q99=[mean(abs.(grid_stats[name].q99 .- stats_obs.q99) ./ stats_obs.q99) for name in grid_names]))
    println("mean rank correlation of the amount with the one of the next day in the observations: ", mean(stats_obs.lag1))
end
````

````
Fit g11: 237.173221 seconds (190.05 M allocations: 42.156 GiB, 7.84% gc time, 47.17% compilation time)
Simulations g11: 4.967873 seconds (2.56 M allocations: 191.050 MiB, 1.59% gc time, 198.14% compilation time)
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
┌ Warning: solver returned MaxIters
└ @ SmoothPeriodicStatsModelsOptimizationExt
Fit g21: 240.165995 seconds (219.67 M allocations: 56.113 GiB, 9.74% gc time, 3.52% compilation time)
Simulations g21: 5.053707 seconds (4.84 M allocations: 687.119 MiB, 7.02% gc time, 147.80% compilation time)
3×7 DataFrame
 Row │ model   loglikelihood_regimes  loglikelihood_RR  mse_occurrence  mse_amount   lag1_sim   relative_error_q99
     │ String  Float64                Float64           Float64         Float64      Float64    Float64
─────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────
   1 │ g11                  -56573.4        -1.05937e5     0.00194432   0.00025037   0.0549511           0.0404819
   2 │ g21                  -55639.8   -104528.0           0.000569834  0.000190398  0.0562638           0.0340104
   3 │ g22                  -55639.8   -104528.0           0.000569834  0.00294755   0.102804            0.0239433
mean rank correlation of the amount with the one of the next day in the observations: 0.17478987080191835

````

How to read the table, in the fast run:
- `mse_occurrence` is the error of the correlation of the occurrences between stations. It only drops with the spatial occurrence (`g21`, `g22`): given the regime, the stations of `g11` (and `g12`) are independent.
- `mse_amount` is the error of the rank correlation of the amounts of the same day. The Gaussian copula has one free correlation matrix per regime, fitted on the amounts, so it is hard to beat on this statistic. The conditional field has the six parameters of a single covariance, which also ties a day to the previous ones.
- `lag1_sim` is the mean rank correlation of the amount of a station with the one of the next day. A Gaussian copula has no dependence in time: its value comes from the persistence of the regimes and the seasonal margins only. The field adds a dependence in time, and it is closer to the observed value (printed above).
- `loglikelihood` of `g21` and `g22` is the same since they share the regimes and the margins: the block counts the margins only.

## Save and load the generator

`save_generator` writes the fitted generator as a JSON file and `load_generator` reads it back, regimes, margins and field included. The algorithm and its solvers are not saved: the loaded generator simulates the same ensemble as `swg`, but fitting its specification again needs the algorithm and the solver to be passed again.

````julia
begin
    file_swg = joinpath(mktempdir(), "paper_rain_field.swg.json")
    save_generator(file_swg, swg)
    swg_loaded = load_generator(file_swg)
    one_year = simulate(swg, last(window)-Day(364):last(window); nsim=2, seed=7)[:RR]
    one_year_loaded = simulate(swg_loaded, last(window)-Day(364):last(window); nsim=2, seed=7)[:RR]
    display((curve_equal=curve(swg_loaded, :RR, :κ; station=STAID[1], regime=2) == curve(swg, :RR, :κ; station=STAID[1], regime=2),
        field_equal=swg_loaded[:RR].dependence.structure == swg[:RR].dependence.structure,
        simulation_equal=one_year == one_year_loaded))
end
````

````
(curve_equal = true, field_equal = true, simulation_equal = true)

````

## Parametric bootstrap

The simulation study of the paper simulates data from the fitted model and fits the model again on each replicate, to measure the variability of the estimates.
A simulated member is data for `fit`, and `spec(swg)` is the specification that was fitted, with the same algorithm:
```julia
replicate = SWGC.member(sims, 1)
swg_replicate = fit(spec(swg), replicate, grid_algs["g22"]; solver = LBFGS(linesearch = BackTracking()), seed = 2)
swg_replicate[:RR].dependence.structure
```
The first day of the replicate is its `past`. This repeats the whole fit (about as long as the first one or longer), so it is not run in the documentation. When the script is run, `SWG_TUTO_BOOTSTRAP=true` runs it.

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

