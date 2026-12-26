using Markdown#hide
import Pkg;
cd(@__DIR__)#hide
Pkg.activate("../../docs/");#src

md"""
# [Multisite rainfall HMM based SWG (paper)](@id TutoSHHMM)
"""

md"""
This tutorial describes the numerical applications described in the paper [*Interpretable Seasonal Multisite Hidden Markov Model for stochastic rain generation in France*](https://ascmo.copernicus.org/articles/11/159/2025/) by [Emmanuel Gobet](http://www.cmap.polytechnique.fr/~gobet/) (CMAP - École Polytechnique), [David Métivier](https://davidmetivier.mistea.inrae.fr/) (MISTEA -- INRAE) and [Sylvie Parey](https://fr.linkedin.com/in/sylvie-parey-60285194) (R&D -- EDF).
It shows a fully reproducible example on how to use the package `StochasticWeatherGenerators.jl` to reproduce, step-by-step, exactly (almost) all the figures of the paper.

The paper describes the construction of a Stochastic Weather Generator with an Autoregressive Seasonal Hidden Markov Model (SHMM). The SHMM is trained with French weather stations, and the hidden states are interpreted as weather regimes. The model is validated with simulations, especially for its ability to reproduce extreme weather, e.g. droughts.
In the paper, the model is also used with Climate Change RCP scenarios (not shown here).
"""

md"""
The model fits first a Hidden Markov Model (HMM) with hidden states $Z\in\{1,\ldots,K\}$ and observations the multi-site rain occurrences (dry/wet) $Y = (Y_1, \ldots, Y_D)$ where $D$ is the number of stations.
```@raw html
<img src="https://github.com/dmetivie/StochasticWeatherGenerators.jl/assets/46794064/5fe1d677-877d-4fd5-83ac-29d30f728ca5" width="95%" alt = "Schematic of the Autoregressive Seasonal Hidden Markov Model"/>
```
Then, for each station and hidden state, the distribution of the rainfall amount $R$ is fitted with a mixture of exponential functions.
All parameters of the model are smooth functions of the day of the year, which allows to capture seasonality.
"""

md"""
With the package, the whole model is one object, a `RegimeHMM`, and one call to `fit` estimates the regimes, the rain occurrences, the rainfall amounts and the correlations between stations. We then read the fitted parameters back with `transitions`, `curve` and `correlation`, and generate with `simulate`.
"""

md"""
## Set up
"""

md"""
### Package and functions
"""

#!nb # !!! note "For Julia new user"
#!nb #     There are several ways to `add` a package before `using`, one way is for this tutorial to copy-paste (it might take a while):
#!nb #     ```julia
#!nb #     import Pkg
#!nb #     Pkg.add(["CSV", "DataFrames", "DataFramesMeta", "StatsBase", "Random", "Distributions", "CairoMakie", "GeoMakie", "NaturalEarth", "LaTeXStrings", "StochasticWeatherGenerators"])
#!nb #     ```

using CSV # File Read

using DataFrames, DataFramesMeta # DataFrames

using Dates

using StatsBase, Random

using Distributions

md"""
The main package is `StochasticWeatherGenerators.jl`, which provides the interface to the models and data.
The smooth periodic models (the Seasonal Hidden Markov Model, the seasonal mixture models for rainfall amounts) that it fits are those of `SmoothPeriodicStatsModels.jl`, which it loads for you, with the optimization solver they need: there is no solver to configure.
"""

using StochasticWeatherGenerators # fit, simulate and read-out the models

using StochasticWeatherGenerators: my_color, dayofyear_Leap, vec_triu, shortname # data and plot utilities, public but not exported

md"""
### Settings for plotting

Plots are made with [Makie.jl](https://docs.makie.org/) and its `CairoMakie` backend.
Loading Makie defines the plot functions of `StochasticWeatherGenerators.jl` (`errorline`, `errorlinehist`, ...).
Loading `GeoMakie.jl` and `NaturalEarth.jl` as well defines `map_with_stations` to plot maps.
"""

using CairoMakie, LaTeXStrings
using GeoMakie, NaturalEarth # maps

md"""
The theme sets the LaTeX fonts and the font size of every figure. Each figure is then sized by the `width` and `height` of its axes.
"""

plots_colors = [RGBf(0.0, 0.606, 0.979), RGBf(0.889, 0.436, 0.278), RGBf(0.242, 0.643, 0.304), RGBf(0.764, 0.444, 0.824),
    RGBf(0.676, 0.556, 0.094), RGBf(0.0, 0.666, 0.681), RGBf(0.931, 0.367, 0.576), RGBf(0.777, 0.51, 0.146)] # Plots.jl default colors which I like better than Makie.jl

set_theme!(theme_latexfonts(); fontsize=16, palette=(color=plots_colors,))

my_palette(K) = plots_colors[my_color.(1:K, K)] # blue for k = 1 (∼wetter) and orange for k = K (∼driest)

month_days = vcat(dayofyear_Leap.(Date.(2000, 1:12)), 366) # x ticks for day of the year plots

month_letters = vcat(string.(first.(monthabbr.(1:12))), "");

include("../utilities_plot.jl") #src

md"""
### Global Parameters
"""

md"""
The period of the Seasonal HMM is chosen as the number of days in a year. Our choice is 366 however we carefully skip February 29 when needed.
"""

T = 366

md"""
Define the French area for map (Longitude and latitude) plot and the precision of the map `precision_scale`
"""

precision_scale = 50 # meter

LON_min = -5 # West

LON_max = 10 # East

LAT_min = 41 # South

LAT_max = 52 # North

md"""
## HMM Hyperparameters
"""

md"""
Number of hidden states
"""

K = 4

my_pal = my_palette(K); # just colors I like for plotting weather regime!

md"""
Degree `𝐃𝐞𝐠` of the trigonometric expansion
It can be different for each parameter of each block (`season = (μ = 2, ρ = 0, σ = 1)` for a seasonal AR(1) for example, see the [crop tutorial](@ref TutoCrop)).
"""

𝐃𝐞𝐠 = 1

md"""
Local memory order i.e. at station $j$, $\mathbb{P}(Y_n^{(j)} = y_n^{(j)} \mid Z = k, Y_{n-1:n-\texttt{local memory}}^{(j)} = y_{n-1:n-\texttt{local memory}}^{(j)})$
"""

local_order = 1

#!nb # !!! note
#!nb #     The `local_order` and/or `𝐃𝐞𝐠` could be different for each station, and also different depending on wet or dry past. Not yet implemented.

size_order = 2^local_order

println("K = $K, ", "degree = $𝐃𝐞𝐠, ", "local_order = $local_order")

md"""
## Data
"""
save_tuto_path = joinpath(pkgdir(StochasticWeatherGenerators), "assets", "tuto_1", "tuto_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order)") #src
isdir(save_tuto_path) ? nothing : mkdir(save_tuto_path) #src

md"""
### The stations and the rainfall data

The package ships the daily rainfall (in mm) of the stations of the paper: `example_data(:france10_rr)` is a `DataFrame` with the columns `DATE, STAID, RR, LAT, LON`, one row per station and day, from 1955-12-31 to 2019-12-31. The files come from the European Climate Assessment & Dataset (ECA&D) and the stations have 100% valid data for this period.
The stations of the paper are the ones of `pretrained(:france10_K4_d1_m1)`, the regimes that the paper fitted (we use them [below](@ref frozen_regimes)).
For another set of stations or another source, `read_stations(ECA(), ...)` and `read_stations(INRAE(), ...)` return a table of the same shape.
"""

obs = example_data(:france10_rr)

first(obs, 3)

#!nb # !!! note "Hypothesis: Conditional Independence of Rain Occurrences"
#!nb #     You can change the selected stations. However, keep in mind that for the model to work, the **conditional independence hypothesis** must hold between stations i.e. $\mathbb{P}(Y_1 = y_1, \cdots, Y_S = y_s\mid Z = k) = \prod_{s=1}^S \mathbb{P}(Y_s = y_s)$.
#!nb #     Hence stations must be sufficiently far apart. Check out this [MNIST example](https://dmetivie.github.io/ExpectationMaximization.jl/dev/examples/#MNIST-dataset:-Bernoulli-Mixture) to see Bernoulli mixtures in action!
#!nb #     This assumption is relaxed in [this tutorial](@ref TutoSHMMSpa) where a spatial version of the HMM that captures the conditional spatial dependence between stations is used.

md"""
The station names are in the file `stations.txt`. Here we
- Remove white space at the right of the `STANAME` which is caused by imperfect CVS importation
- Keep the stations of the data, in the order of the data
- Shorten station names
"""

STAID = unique(obs.STAID)

station = begin
    station_file = joinpath(pkgdir(StochasticWeatherGenerators), "weather_files", "stations.txt")
    station_all = CSV.read(station_file, DataFrame, header=18, normalizenames=true, ignoreemptyrows=true)
    st = @chain station_all begin
        @transform(:STANAME = shortname.(rstrip.(:STANAME)))
        @subset(:STAID .∈ tuple(STAID))
    end
    st[indexin(STAID, st.STAID), :]
end

station_name = station.STANAME

md"""
Sort stations (index) by latitude. It is useful for plotting from North to South.
"""

LAT_idx = [first(df.LAT) for df in groupby(obs, :STAID)] # decimal degrees, already in the data

LON_idx = [first(df.LON) for df in groupby(obs, :STAID)]

staid_lat = sortperm(LAT_idx, rev=true);

md"""
Station number
"""

D = length(STAID)

md"""
### Date range

The model is fitted on the days of `window`. The day before (1955-12-31) is not part of the window: it is the initial condition of the first day, `Y_past` (needed since `local_order > 0`).
"""

window = Date(1956):Date(2019, 12, 31)

obs_window = obs[first(window).<=obs.DATE.<=last(window), :]

N = length(window)

md"""
### Treat data

Binary matrix version of the rain event at the `D` stations, and the rainfall matrix.
"""

RR = stack([df.RR for df in groupby(obs_window, :STAID)]; dims=1) # D × N, in mm

Y = RR .> 0; # D × N, wet or dry

md"""
### Map of stations
"""

long_spell = [longest_spell(y) for y in eachrow(Y)] # longest dry spell, one row per station

FR_map_spell = map_with_stations(LON_idx, LAT_idx, long_spell; station_name=station_name, show_value=true, colorbar_show=true, precision_scale=precision_scale, colorbar_label="Days")

#-
savefigcrop(FR_map_spell, "FR_longest_dry_spell_$(D)_station_histo", save_tuto_path); #src

md"""
## Fit the seasonal HMM
"""

#!nb # !!! note "Hypothesis: Smooth parameter evolution"
#!nb #     We assume all models e.g. HMM, rain mixture to have parameters evolving smoothly with periodicity $T$ for $t \in [1, T]$.
#!nb #     For example a Bernoulli parameter will write
#!nb #     ```math
#!nb #     p(t) = \dfrac{1}{1 + e^{P(t)}} \in [0, 1],
#!nb #     ```
#!nb #     with
#!nb #     ```math
#!nb #         P_c(t) = c_0 + \sum_{j=1}^{\texttt{Deg}} \left(c_{2j-1}\cos\left(\dfrac{2\pi}{T}j t\right) + c_{2j}\sin\left(\dfrac{2\pi}{T}j t\right)\right).
#!nb #     ```

md"""
### Fit slice: naive estimation, then Baum Welch
"""

#!nb # !!! note
#!nb #     Before inferring the HMM parameters with the EM (Baum-Welch) algorithm, we do a first naive inference that will be used as initial condition for the EM.
#!nb #     `fit` does it for you: this is the default `init = SliceEM(...)` of `BaumWelch`, the estimator of the regimes.

md"""
The regimes are learned by `Regimes(K = 4)`. First, a random Periodic HMM is fitted slice by slice (day by day, see the paper), which gives a good starting point for the full (seasonal) Baum Welch EM algorithm.
The reference station `ref_station` is used to sort the hidden states obtained via the slice initialization. The default is `j=1` $\to$ `STAID=32` $\to$ `BOURGES` because it is a central station for France.
Then the hidden states are sorted from the wettest, `k = 1`, to the driest, `k = K` (`order_by = :wetness`).
The defaults of `Regimes` are those of the paper. The model holds only the law; how it is estimated is the algorithm, the third argument of `fit`. The regimes are estimated by `BaumWelch`, whose settings you can change, for instance the stopping rule of the EM with `TwoStage(regimes = BaumWelch(maxiter = 10_000, tol = 1e-3, robust = true))`.
"""

md"""
The rest of the model is the rain block `Rain`: the occurrence of rain at each station (a smooth Bernoulli chain of memory `local_order = 1` and degree `𝐃𝐞𝐠`, given the hidden state), the rainfall amount (a mixture of two exponentials) and the Gaussian copula between the stations.
By default, the driest regime `K` has independent stations since there are few wet days in common. Here, as in the paper, we estimate a correlation matrix for each of the regimes with the `dependence` keyword.
The correlations are estimated from the ranks of the joint wet days by `PairwiseRank()`, given in the algorithm `TwoStage` under the name of the block (it is the default of a `Rain` block, written here to show where the estimators go).
"""

#!nb # !!! tip
#!nb #     The EM (Baum Welch) is the longest step of this tutorial (a few minutes). `simulate` runs the members on all the threads of Julia: start Julia with `julia -t auto`.

model = RegimeHMM(K=K,
    RR=Rain(occurrence=Occurrence(memory=local_order, season=𝐃𝐞𝐠),
        dependence=MultisiteGaussian(by=:regime)))

alg = TwoStage(RR=(dependence=PairwiseRank(),))

md"""
`fit` takes the model, the data and the algorithm, and the `window` of days. `seed` makes the random initialization reproducible. It prints an info line for each stage.
"""

@time "Fit SHMM (Slice + Baum Welch) and rain" swg = fit(model, obs, alg; window=window, seed=1)

md"""
`fit` returns a `FittedGenerator`. Printing it shows the model that was resolved, as code, and its likelihood.
"""

swg

md"""
The regime model (the fitted HMM) is available with `regime_model(swg)`, and `loglikelihood`, `bic`, `dof` and `nobs` are the usual statistics. The Stage-1 information of the EM is in `fitinfo(swg).history`:
"""

fitinfo(swg).history.regimes

md"""
`bic(swg; by = :components)` gives the criterion of each component, the regimes and each block:
"""

bic(swg; by=:components)

md"""
### Visualization of the HMM parameters
"""

md"""
#### Transition matrix

`transitions(swg)` is the array of the transition matrices `Qₜ`, of size `K × K × T`.
"""

Q = transitions(swg)

begin
    pallA = Figure()
    for k in 1:K
        row, col = fldmod1(k, 2)
        ax = Axis(pallA[row, col], limits=(0, 367, 0, 1), xticks=(month_days, month_letters), width=400, height=200)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for l in 1:K
            lines!(ax, 1:T, Q[k, l, :], color=my_palette(K)[l], linewidth=1.75, label=L"Q_{%$(k)\to %$(l)}")
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
        axislegend(ax, position=:ct, nbanks=K, framevisible=false, colgap=6, patchlabelgap=2)
    end
    resize_to_layout!(pallA)
    pallA
end

#-
save(joinpath(save_tuto_path, "Q_transition_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), pallA); #src

md"""
#### Rain probabilities

`curve(swg, :RR, :p; station, regime, h)` is the seasonal probability of rain at a station, in a regime, given the previous day (`h = 1` dry or `h = 2` wet).
"""

begin
    mm = 1
    pallB = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(pallB[row, col], title=station_name[j], limits=(0, 367, 0, 1), xticks=(month_days, month_letters), width=230, height=170)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for k in 1:K
            lines!(ax, 1:T, curve(swg, :RR, :p; station=STAID[j], regime=k, h=mm), color=my_palette(K)[k], linewidth=2)
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
    end
    Legend(pallB[:, 6], [LineElement(color=my_palette(K)[k], linewidth=2) for k in 1:K],
        [L"\mathbb{P}(Y = \textrm{wet}\mid Z = %$k, H = \textrm{dry})" for k in 1:K], framevisible=false)
    resize_to_layout!(pallB)
    pallB
end

#-
save(joinpath(save_tuto_path, "proba_rain_all_station_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), pallB); #src

md"""
#### Spatial Rain probability
"""

memory_past_cat = 1

md"""
h = 1 (day before dry) or 2 (day before wet)
$\mathbb{P}(Y = \text{Rain}\mid Z = k, H = h)$ with `h = memory_past_cat`

For now there are some scale rendering issues due to an [GeoMakie.jl issue](https://github.com/MakieOrg/GeoMakie.jl/issues/268) so it might be tiny.
"""

p_FR_map_mean_prob = map_with_stations(LON_idx, LAT_idx, [[mean(curve(swg, :RR, :p; station=STAID[j], regime=k, h=memory_past_cat)) for j in 1:D] for k in 1:K], colorbar_show=true, colorbar_label=L"\mathbb{P}(Y = \text{Rain}\mid Z = k, H = 1)", precision_scale=precision_scale)

#-
savefigcrop(p_FR_map_mean_prob, "FR_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order)_mean_proba_cat_1", save_tuto_path); #src

md"""
### Inference of the historical hidden states
"""

md"""
####  Viterbi algorithm

`decode(swg)` gives the Viterbi sequence of the hidden states of the fit window, with its dates (`decode(swg, other_data)` decodes other data).
"""

zhat = decode(swg)

ẑ = zhat.regime;

md"""
The hidden states of the paper are shipped with the package: `pretrained(:france10_K4_d1_m1)` carries them as `path` (and the dates as `dates`). This is the sequence `z_hat_K_4_d_1_m_1.csv` of the legacy version of this tutorial.
The sequence just estimated agrees with it on the following fraction of the days (the fit starts from a random initialization, with another stream of random numbers than the legacy fit):
"""

ẑ_per_cat = [findall(ẑ .== k) for k in 1:K]

paper = pretrained(:france10_K4_d1_m1)

paper.dates == zhat.DATE && mean(ẑ .== paper.path)

CSV.write(joinpath(save_tuto_path, "z_hat_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).csv"), DataFrame(zhat)); #src

md"""
#### Visualization of the historical sequences of hidden states
"""

year_range = unique(year.(zhat.DATE));

idx_year = [findall(x -> year.(x) == m, zhat.DATE) for m in year_range];

select_year = unique(sort([4:10:length(year_range); 21; 48; 64]))

pviterbi = let
    year_nb = length(select_year)
    z_hat_mat = fill(NaN, 366, year_nb) # day × year, NaN on day 366 of non leap years

    for (i, y) in enumerate(select_year)
        z_hat_mat[eachindex(idx_year[y]), i] = ẑ[idx_year[y]]
    end
    pviterbi = Figure()
    ax = Axis(pviterbi[1, 1], xticks=(month_days, vcat(string.(monthabbr.(1:12)), "")), yticks=(1:year_nb, string.(year_range[select_year])),
        yreversed=true, xgridvisible=false, ygridvisible=false, width=850, height=450)
    heatmap!(ax, 1:366, 1:year_nb, z_hat_mat, colormap=my_palette(K), colorrange=(1, K), nan_color=:white)
    hlines!(ax, (1:year_nb-1) .+ 0.5, color=:black, linewidth=4)
    xlims!(ax, 0.5, 366.5)
    Legend(pviterbi[1, 2], [PolyElement(color=my_palette(K)[k]) for k in 1:K], [L"Z = %$k" for k in 1:K], framevisible=false)
    resize_to_layout!(pviterbi)
    pviterbi
end

#-
save(joinpath(save_tuto_path, "temporal_1959_2009_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), pviterbi); #src

md"""
### [Frozen regimes: reuse the regimes of the paper](@id frozen_regimes)

Estimating the regimes takes a while and depends on the random initialization. To work with the regimes of the paper, freeze them: `Regimes(pretrained(:france10_K4_d1_m1))` is the regime source that holds the fitted HMM and its sequence of hidden states. Only the rain amounts and the copulas are then fitted, given these regimes, and the rain occurrences are those of the HMM (reused, not estimated again).
"""

model_frozen = RegimeHMM(regimes=Regimes(pretrained(:france10_K4_d1_m1)),
    RR=Rain(occurrence=Occurrence(memory=local_order, season=𝐃𝐞𝐠),
        dependence=MultisiteGaussian(by=:regime)))

@time "Fit rain with the frozen regimes" swg_frozen = fit(model_frozen, obs, alg; window=window, seed=1)

md"""
The occurrences are reused, and their probabilities are those of the paper:
"""

swg_frozen[:RR].occurrence.reused, curve(swg_frozen, :RR, :p; station=STAID[1], regime=1)[[1, 183]]

md"""
`decode` finds again the hidden states of the paper on the 23 376 days:
"""

decode(swg_frozen, obs).regime == paper.path

md"""
To choose the number of hidden states, fit the model for each `K` and compare the BIC of the regimes, `bic(g; by = :regimes)` (lower is better), or their ICL, `icl(g)` (larger is better). It takes a while, so it is not run here:
```julia
for k in 2:6
    g = fit(RegimeHMM(K = k, RR = Rain(occurrence = Occurrence(memory = 1, season = 1))), obs; window, seed = 1, verbose = false)
    println("K = $k: BIC = ", bic(g; by = :regimes), ", ICL = ", icl(g))
end
```
"""
for k in 2:6 #src
    g = fit(RegimeHMM(K=k, RR=Rain(occurrence=Occurrence(memory=1, season=1))), obs; window=window, seed=1, verbose=false) #src
    println("K = $k: BIC = ", bic(g; by=:regimes), ", ICL = ", icl(g)) #src
end #src

md"""
## Adding Rainfall amounts to the model
"""

md"""
### Marginal distribution

At each station $s$ and for each hidden state $Z$ independently, the marginal of the rainfall amount $R>0$ is a mixture of exponential functions
```math
g(r) = w \dfrac{e^{-{\frac {r}{\vartheta_1}}}}{\vartheta_1} + (1-w)  \dfrac{e^{-{\frac {r}{\vartheta_2}}}}{\vartheta_2}.
```
whose parameters $w(t)$, $\vartheta_1(t)$ and $\vartheta_2(t)$ are smooth periodic functions of the day of the year.
It was fitted by the same `fit` call. `curve(swg, :RR, :α; ...)` gives the weight of each component and `curve(swg, :RR, :θ; ...)` its scale, for example the mean rainfall amount of the mixture at the first station:
"""

mean_rain_mixture(j, k) = sum(curve(swg, :RR, :α; station=STAID[j], regime=k, component=c) .* curve(swg, :RR, :θ; station=STAID[j], regime=k, component=c) for c in 1:2)

mean_rain_mixture(1, 1)[[1, 183]]

md"""
Thanks to [Distributions.jl PR #1389 (September 2nd, 2021)](https://github.com/JuliaStats/Distributions.jl/pull/1389) and Julia multiple dispatch, the quantile function of Mixtures can be very efficiently computed.
"""

md"""
### Rain correlations

We fit a Gaussian copula to each pair of stations for joint rainy days only.
`correlation(swg, :RR; regime = k)` is the correlation matrix of the regime `k`.
"""

#!nb # !!! warning
#!nb #     For some hidden states corresponding to dry weather, it might happen that for some pair of stations, there are not enough simultaneous rain occurrences in a rain category $Z = k$ to estimate a correlation coefficient.
#!nb #     In that case the coefficient is set to zero, with a warning, and the matrix is made positive definite (this is necessary to use a gaussian copula).

correlation(swg, :RR; regime=1)

md"""
## Simulation

Now we are ready to generate samples from the SWG model.
"""

md"""
`Nb` is the number of realization. In [2025_gobet_InterpretableSeasonalMultisite](@cite) `Nb = 5_000` was used.
"""
Nb = 1_000

md"""
Simulate the years 1956 to 2019. The result `sims` holds one array per variable, of size `D × N × Nb` (stations, days, members), and the hidden states `sims[:regime]`, of size `N × Nb`.
`past` holds the observations before the first simulated day: here the rain of 1955-12-31, the day before the fit window, which covers the one day of memory of the occurrence. The past observations set the start; the hidden state of the first day is drawn from its law on that day, the frequency of the regimes on 1 January. Without `past`, the first year would be simulated and dropped as a burn-in.
`eltype = Float32` halves the memory of the ensemble (the class still computes in `Float64`). The `seed` fixes the whole ensemble, whatever the number of threads.
"""
past = obs[obs.DATE.==Date(1955, 12, 31), :] # the observations of the day before 1956

@time "Simulations Z, Y, RR" sims = simulate(swg, 1956:2019; nsim=Nb, seed=1234, past=past, eltype=Float32)

md"""
The hidden states, the dry/wet days and the rainfall amounts of the ensemble are:
"""

zs = sims[:regime] # N × Nb

rs = sims[:RR] # D × N × Nb, in mm

ys = rs .> 0; # D × N × Nb, dry/wet

md"""
## [Wilks (1998) model](@id TutoWGEN)

We will compare to the Wilks (1998) model (WGEN) that propose Markov chain of order 4 for rain occurrences (fitted monthly) and laten gaussian model for multisite occurrences (fitted monthly).
- Wilks, D. S. "Multisite generalization of a daily stochastic precipitation generation model". Journal of Hydrology, (1998). https://doi.org/10.1016/S0022-1694(98)00186-3.
- Srikanthan, Ratnasingham, et Geoffrey G. S. Pegram. "A nested multisite daily rainfall stochastic generation model". Journal of Hydrology 2009. https://doi.org/10.1016/j.jhydrol.2009.03.025.

`Wilks1998` is another class of generator: like `RegimeHMM` it is fitted with `fit` on the same data and simulated with `simulate`. Its output is the occurrence `sims[:RO]`, 0.0 or 1.0.
It starts from the same `past`. Its memory is 4 days, longer than the one observed day before 1956: the 3 earlier days are drawn at the wet frequency of each station.
"""

wgen_order = 4

@time "Fit Wilks1998 4" wgen4 = fit(Wilks1998(order=wgen_order), obs; window=window, seed=1)

@time "Simulation Y Wilks1998 4" ys_wgen = simulate(wgen4, 1956:2019; nsim=Nb, seed=1234, past=past, eltype=Float32)[:RO] .> 0;

md"""
## Results
"""

md"""
### Spell distribution

`select_month` to choose the month where to compute the spell distributions (summer month, winter, etc.)
`select_month = 1:12` corresponds to all months.
"""
select_month = 1:12

idx_months = [findall(x -> month.(x) == m, zhat.DATE) for m in 1:12]

idx_month_vcat = vcat(idx_months[select_month]...)

idx_all = [intersect(yea, mon) for yea in idx_year, mon in idx_months];

md"""
##### Historic spells
"""

len_spell_hist = [pmf_spell(Y[j, idx_month_vcat], dw) for j in 1:D, dw in 0:1];

md"""
##### Simulation spells
"""

len_spell_simu = [pmf_spell(ys[j, idx_month_vcat, i], dw) for i in 1:Nb, j in 1:D, dw in 0:1];

md"""
#### Dry spell
"""

make_range(y, step=1) = range(extrema(y)..., step=step)

legend_simu = ([PolyElement(color=:grey, alpha=0.4), PolyElement(color=:red, alpha=0.5), LineElement(color=:red), LineElement(color=:blue)],
    [L"Simu $q_{0,100}$", L"Simu $q_{25,75}$", L"Simu $q_{50}$", "Obs"]) # legend of the simulation envelopes vs observations

begin
    dry_or_wet = 1 # dry
    pall_spell_dry = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(pall_spell_dry[row, col], title=station_name[j], xlabel=(row == 2 ? "Nb of days" : ""), ylabel=(col == 1 ? "PMF" : ""),
            yscale=log10, width=200, height=170)
        all_spells = len_spell_simu[:, j, dry_or_wet]
        histo_spell = len_spell_hist[j, dry_or_wet]
        spell_range = 1:1:(1+maximum(vcat(reduce(vcat, all_spells), histo_spell)))

        errorlinehist!(ax, all_spells, bins=spell_range, normalization=:probability, errortype=:percentile, percentiles=[0, 100], centertype=:median, color=:red, secondarycolor=:grey, secondaryalpha=0.4)

        errorlinehist!(ax, all_spells, bins=spell_range, normalization=:probability, errortype=:percentile, percentiles=[25, 75], centertype=:median, color=:red, secondaryalpha=0.5)

        errorlinehist!(ax, [histo_spell], bins=spell_range, normalization=:probability, errortype=:percentile, color=:blue, linewidth=1.5, alpha=0.8)
        xlims!(ax, 0, 2 + 1.5maximum(histo_spell))
        ylims!(ax, 1e-4, 1)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
    end
    Legend(pall_spell_dry[:, 6], legend_simu..., framevisible=false)
    resize_to_layout!(pall_spell_dry)
    pall_spell_dry
end

#-
save(joinpath(save_tuto_path, "spell_steppost_dry_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), pall_spell_dry); #src

md"""
#### Wet spell
"""

begin
    dry_or_wet = 2 # wet
    pall_spell_wet = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(pall_spell_wet[row, col], title=station_name[j], xlabel=(row == 2 ? "Nb of days" : ""), ylabel=(col == 1 ? "PMF" : ""),
            yscale=log10, width=200, height=170)
        all_spells = len_spell_simu[:, j, dry_or_wet]
        histo_spell = len_spell_hist[j, dry_or_wet]
        spell_range = 1:1:(1+maximum(vcat(reduce(vcat, all_spells), histo_spell)))

        errorlinehist!(ax, all_spells, bins=spell_range, normalization=:probability, errortype=:percentile, percentiles=[0, 100], centertype=:median, color=:red, secondarycolor=:grey, secondaryalpha=0.4)

        errorlinehist!(ax, all_spells, bins=spell_range, normalization=:probability, errortype=:percentile, percentiles=[25, 75], centertype=:median, color=:red, secondaryalpha=0.5)

        errorlinehist!(ax, [histo_spell], bins=spell_range, normalization=:probability, errortype=:percentile, color=:blue, linewidth=1.5, alpha=0.8)
        xlims!(ax, 0, 2 + 1.5maximum(histo_spell))
        ylims!(ax, 1e-4, 1)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
    end
    Legend(pall_spell_wet[:, 6], legend_simu..., framevisible=false)
    resize_to_layout!(pall_spell_wet)
    pall_spell_wet
end

#-
save(joinpath(save_tuto_path, "spell_steppost_wet_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), pall_spell_wet); #src

md"""
### Seasonal areal dry spells
"""

RRmax = 0
ROR = [mean(r .> RRmax) for r in eachcol(RR)]
RORs = [[mean(r .> RRmax) for r in eachcol(rr)] for rr in eachslice(rs, dims=3)]
RORswgen = [[mean(r .> RRmax) for r in eachcol(rr)] for rr in eachslice(ys_wgen, dims=3)]

JJA = [6, 7, 8]
MAM = [3, 4, 5]
SON = [9, 10, 11]
DJF = [12, 1, 2]
SEASONS = [DJF, MAM, JJA, SON]
seasonname = ["DJF", "MAM", "JJA", "SON"]

idx_seasons = [findall(month.(zhat.DATE) .∈ tuple(season)) for season in SEASONS]

pall_ROR = let
    perc = 0.2
    QQ = [5, 95]

    fig = Figure()
    for m in eachindex(idx_seasons)
        row, col = fldmod1(m, 2)
        ax = Axis(fig[row, col], title=seasonname[m], xlabel=(row == 2 ? "Nb of days" : ""), ylabel=(col == 1 ? "PMF" : ""),
            yscale=log10, limits=(-0.01, 25, 5e-4, 1), width=350, height=200)
        len_ror_hist = pmf_spell(ROR[idx_seasons[m]] .≤ perc, 1)
        len_ror_simu = [pmf_spell(RORs[i][idx_seasons[m]] .≤ perc, 1) for i in 1:Nb]
        len_ror_simuwgen = [pmf_spell(RORswgen[i][idx_seasons[m]] .≤ perc, 1) for i in 1:Nb]

        errorlinehist!(ax, len_ror_simuwgen, bins=make_range(reduce(vcat, len_ror_simuwgen)), normalization=:probability, errortype=:percentile, percentiles=QQ,
            centertype=:median, color=:green, secondaryalpha=0.25, linewidth=2, label="Wilks1998 4")

        errorlinehist!(ax, len_ror_simu, bins=make_range(reduce(vcat, len_ror_simu)), normalization=:probability, errortype=:percentile, percentiles=QQ,
            centertype=:median, color=:grey, secondaryalpha=0.3, linewidth=2, label="SHHMM")

        errorlinehist!(ax, [len_ror_hist], bins=make_range(len_ror_hist), normalization=:probability, errortype=:percentile, color=:blue, linewidth=2, label="Obs")
        col > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
    end
    Legend(fig[:, 3], content(fig[1, 1]), framevisible=false)
    resize_to_layout!(fig)
    file_name = "ROR_spell_season_perc_$(perc)_Q_$(QQ[1])_$(QQ[2])_no_inset" #src
    file_name = replace(file_name, "." => "p") #src
    save(joinpath(save_tuto_path, file_name * ".pdf"), fig) #src
    fig
end

md"""
### Rain
"""

md"""
#### Interpretation: Mean Rain per weather regime $R > 0 \mid Z = k$.

We plot the empirical (strictly) positive **mean** rainfall amounts per weather regime. The results are smoothed using a `cyclic_moving_average` with a time window of $\pm 15$ days and the Epanechnikov kernel.
"""

function cyclic_moving_average(A::AbstractVector, t::AbstractVector, T::Integer, window::Integer)
    a = zeros(T) # values at times 1:T, zero where nothing is observed
    a[t] .= A
    shifts = -window:window
    weights = [3 / 4 * (1 - (i / (2window + 1))^2) for i in shifts] # Epanechnikov kernel
    return [sum(a[mod1(s + i, T)] * w for (i, w) in zip(shifts, weights)) for s in 1:T] / sum(weights)
end

data_stations_z = [DataFrame(DATE=zhat.DATE, RR=RR[j, :], z=ẑ) for j in 1:D] # one table per station, with the hidden state of each day

begin
    plt_rain_cat_mix = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(plt_rain_cat_mix[row, col], title=station_name[j], ylabel=(col == 1 ? "Rain (mm)" : ""), xticks=(month_days, month_letters),
            width=230, height=170)
        df_j = @chain data_stations_z[j] begin
            @transform(:day = dayofyear_Leap.(:DATE))
            @subset(:RR .> 0)
            @by([:day, :z], :MEAN_RR = mean(:RR))
            groupby(:z)
        end
        ## Uncomment to see how the double exponential mixtures compare to the empirical data.
        ## [lines!(ax, 1:T, mean_rain_mixture(j, k), color=my_palette(K)[k], linestyle=:dash) for k in 1:K]
        for k in 1:K
            cycle_avg = replace(cyclic_moving_average(df_j[(z=k,)].MEAN_RR, df_j[(z=k,)].day, T, 15), 0 => NaN)
            lines!(ax, 1:T, cycle_avg, color=my_palette(K)[k], linewidth=1.5)
        end
        xlims!(ax, 0, 367)
        ylims!(ax, 0, nothing)
    end
    Legend(plt_rain_cat_mix[:, 6], [LineElement(color=my_palette(K)[k], linewidth=1.5) for k in 1:K], [L"Z = %$k" for k in 1:K], framevisible=false)
    resize_to_layout!(plt_rain_cat_mix)
    plt_rain_cat_mix
end

#-
save(joinpath(save_tuto_path, "mean_positive_rain_per_cat_from_mixture_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), plt_rain_cat_mix); #src

md"""
#### Univariate Rain distributions
"""

md"""
Historical vs `Nb` simulations distribution
"""

begin
    pall_R = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(pall_R[row, col], title=station_name[j], xlabel=(row == 2 ? "Rain (mm)" : ""), ylabel=(col == 1 ? "PDF" : ""),
            yscale=log10, width=200, height=170)
        dists_RR_positive_j = [filter(!iszero, rs[j, :, i]) for i in 1:Nb]
        RR_positive_j = filter(!iszero, RR[j, :])
        Rmax = ceil(max(dists_RR_positive_j .|> maximum |> maximum, RR_positive_j |> maximum))
        BINS = 0:2:Rmax # fixing the bins is very important to ensure fair comparison. Note that changing the bin step changes the aspect of the distributions.
        errorlinehist!(ax, dists_RR_positive_j, bins=BINS, normalization=:pdf, errortype=:percentile, percentiles=[0, 100], centertype=:median, color=:red, secondarycolor=:grey, secondaryalpha=0.4)

        errorlinehist!(ax, dists_RR_positive_j, bins=BINS, normalization=:pdf, errortype=:percentile, percentiles=[25, 75], centertype=:median, color=:red, secondaryalpha=0.5)

        errorlinehist!(ax, [RR_positive_j], bins=BINS, normalization=:pdf, errortype=:percentile, color=:blue, linewidth=1.5, alpha=0.7)

        xlims!(ax, 0, nothing)
        ylims!(ax, 0.2e-4, 1)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
    end
    Legend(pall_R[:, 6], legend_simu..., framevisible=false)
    resize_to_layout!(pall_R)
    pall_R
end

#-
save(joinpath(save_tuto_path, "dist_R_positive_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), pall_R); #src

md"""
Aggregated 5 days `RR` distribution
"""
agg_window = 5

agg_i_full = first.(divrem.(1:N, agg_window))
idx_agg = [findall(agg_i_full .== val) for val in unique((agg_i_full))]
agg_rs = [[sum(rs[j, ii, i]) for ii in idx_agg] for j in 1:D, i in 1:Nb]
agg_RR = [[sum(RR[j, ii]) for ii in idx_agg] for j in 1:D]
begin
    pall_aggR = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(pall_aggR[row, col], title=station_name[j], xlabel=(row == 2 ? "$(agg_window) days rain (mm)" : ""), ylabel=(col == 1 ? "PDF" : ""),
            yscale=log10, yticks=LogTicks(-5:-1), width=200, height=170)
        ax_zoom = Axis(pall_aggR[row, col], width=Relative(0.5), height=Relative(0.35), halign=0.95, valign=0.95, limits=(0, 25, 0, 0.2),
            xticks=[0, 10, 20], yticks=[0, 0.1, 0.2], xticklabelsize=10, yticklabelsize=10) # zoom on small amounts, linear scale
        Rmax = ceil(max(agg_rs[j, :] .|> maximum |> maximum, agg_RR[j] |> maximum))
        for a in (ax, ax_zoom)
            errorlinehist!(a, agg_rs[j, :], bins=0:3:Rmax, normalization=:pdf, errortype=:percentile, percentiles=[0, 100], centertype=:median, color=:red, secondarycolor=:grey, secondaryalpha=0.4)

            errorlinehist!(a, agg_rs[j, :], bins=0:3:Rmax, normalization=:pdf, errortype=:percentile, percentiles=[25, 75], centertype=:median, color=:red, secondaryalpha=0.5)

            errorlinehist!(a, [agg_RR[j]], bins=0:3:Rmax, normalization=:pdf, errortype=:percentile, color=:blue, linewidth=1.5)
        end
        xlims!(ax, 0, nothing)
        ylims!(ax, 3e-5, 2e-1)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
    end
    Legend(pall_aggR[:, 6], legend_simu..., framevisible=false)
    resize_to_layout!(pall_aggR)
    pall_aggR
end
save(joinpath(save_tuto_path, "dist_aggR_window_$(agg_window)_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order).pdf"), pall_aggR); #src

md"""
#### Autocorrelation
"""

acfrange = 0:15
@views aa = [autocor(rs[j, :, i], acfrange) for j in 1:D, i in 1:Nb]

begin
    pall_ACF = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(pall_ACF[row, col], title=station_name[j], xlabel=(row == 2 ? "Lag" : ""), ylabel=(col == 1 ? "ACF" : ""), width=200, height=170)
        errorline!(ax, acfrange, stack(aa[j, :], dims=1)', errortype=:percentile, percentiles=[0, 100], centertype=:median, color=:gray, secondaryalpha=0.4, linewidth=2)
        scatterlines!(ax, acfrange, autocor(RR[j, :], acfrange), color=:blue, linewidth=2, markersize=7)
    end
    Legend(pall_ACF[:, 6], [[PolyElement(color=:gray, alpha=0.4), LineElement(color=:gray, linewidth=2)], [LineElement(color=:blue, linewidth=2), MarkerElement(color=:blue, marker=:circle)]],
        [L"Simu $q_{0,100}$", "Obs"], framevisible=false)
    resize_to_layout!(pall_ACF)
    pall_ACF
end
save(joinpath(save_tuto_path, "ACF_RR.pdf"), pall_ACF) #src

md"""
#### Monthly quantile amount
"""

rh = RR # D × N

month_rain_simu = [monthly_agg(rs[j, :, i], idx_all) for j in 1:D, i in 1:Nb];

month_rain_histo = [monthly_agg(rh[j, :], idx_all) for j in 1:D]

qs = [0.9, 0.5, 0.1]

quantile_colors = plots_colors[[1, 3, 2]] # for qs = [0.9, 0.5, 0.1]

quantile_band_legend(color) = [PolyElement(color=color, alpha=0.18), PolyElement(color=color, alpha=0.72, points=Point2f[(0, 1 / 3), (1, 1 / 3), (1, 2 / 3), (0, 2 / 3)]), LineElement(color=color)]

@time "Plot monthly quantile" begin
    pall_month_RR = Figure()
    for (idx, j) in enumerate(staid_lat)
        row, col = fldmod1(idx, 5)
        ax = Axis(pall_month_RR[row, col], title=station_name[j], ylabel=(col == 1 ? "Rain (mm)" : ""), xticks=(1:12, string.(first.(monthabbr.(1:12)))),
            width=230, height=170)
        for (α, per) in enumerate([[0, 100], [25, 75]])
            for (cc, q) in enumerate(qs)
                errorline!(ax, 1:12, [quantile(month_rain_simu[j, i][:, m], q) for m in 1:12, i in 1:Nb], secondaryalpha=0.18 * α^2, centertype=:median, errortype=:percentile, percentiles=per, color=quantile_colors[cc])
            end
        end
        for q in qs
            scatterlines!(ax, 1:12, [quantile(month_rain_histo[j][:, m], q) for m in 1:12], color=:blue, linewidth=1.75, markersize=7)
        end
        ylims!(ax, 0, nothing)
    end
    Legend(pall_month_RR[:, 6], [quantile_band_legend.(quantile_colors)..., [LineElement(color=:blue), MarkerElement(color=:blue, marker=:circle, markersize=7)]],
        [[L"Simu $q_{%$(Int(q*100))}$" for q in qs]..., "Obs"], framevisible=false)
    resize_to_layout!(pall_month_RR)
    pall_month_RR
end

#-
savefigcrop(pall_month_RR, "EDF_like_$(Nb)_simu_monthly_quantile_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order)", save_tuto_path); #src

md"""
### Correlations
"""

md"""
##### Rain event dry/wet
"""

cor_bin_hist = cor(Float64.(Y), dims=2);

cor_bin_mean_simu = mean(cor(Float64.(ys[:, :, i]), dims=2) for i in 1:Nb);


plot_cor_bin = let
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel="Observations", ylabel="Simulations", limits=(-0.1, 1, -0.1, 1), aspect=DataAspect(), width=350, height=350)
    ablines!(ax, 0, 1, color=:black)
    scatter!(ax, vec_triu(cor_bin_hist), vec_triu(cor_bin_mean_simu), color=plots_colors[2], label="Correlations")
    text!(ax, 0.2, 0.7, text=L"\mathrm{MSE} \simeq %$(round(mean(abs2, vec_triu(cor_bin_hist) - vec_triu(cor_bin_mean_simu)), digits = 4))")
    axislegend(ax, position=:rb)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(plot_cor_bin, "full_cor_binary_hist_vs_$(Nb)_mean_simu_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order)", save_tuto_path); #src

md"""
The largest pair correlation error for rain occurrence comes from the pair
"""

println("$(station_name[findmax(cor_bin_hist - cor_bin_mean_simu)[2][1]]) and $(station_name[findmax(cor_bin_hist - cor_bin_mean_simu)[2][2]])")

md"""
##### Rainfall amount

The tail index of a pair of stations is the probability that one exceeds its quantile $q$ knowing that the other does, averaged over the two orders.
"""

function corTail(X::AbstractMatrix, q=0.95) # X is D × N, stations in rows
    thresholds = [quantile(x, q) for x in eachrow(X)]
    extreme = [findall(x .>= thresholds[i]) for (i, x) in enumerate(eachrow(X))]
    c = [count(X[j, extreme[i]] .>= thresholds[j]) / length(extreme[i]) for i in 1:size(X, 1), j in 1:size(X, 1)]
    return (c + c') / 2
end

cor_hist = cor(RR, dims=2);

corT_hist = corTail(RR);

cor_mean_simu = mean(cor(rs[:, :, i], dims=2) for i in 1:Nb);

corT_mean_simu = mean(corTail(rs[:, :, i]) for i in 1:Nb);

begin
    plot_cor_all = Figure()
    for (i, (obs_cor, simu, name)) in enumerate([(cor_hist, cor_mean_simu, "Correlations"), (corT_hist, corT_mean_simu, "Tail index")])
        ax = Axis(plot_cor_all[1, i], xlabel="Observations", ylabel=(i == 1 ? "Simulations" : ""), limits=(-0.1, 1, -0.1, 1), aspect=DataAspect(), width=300, height=300)
        ablines!(ax, 0, 1, color=:black)
        scatter!(ax, vec_triu(obs_cor), vec_triu(simu), color=plots_colors[i+1], label=name)
        text!(ax, 0.3, 0.7, text=L"\mathrm{MSE} \simeq %$(round(mean(abs2, vec_triu(obs_cor) - vec_triu(simu)), digits = 4))")
        axislegend(ax, position=:rb)
    end
    resize_to_layout!(plot_cor_all)
    plot_cor_all
end

#-
savefigcrop(plot_cor_all, "full_cor_both_hist_vs_$(Nb)_mean_simu_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order)", save_tuto_path); #src

md"""
The largest pair correlation error for rain (zero and non zero amounts) comes from the pair
"""

println("$(station_name[findmax(cor_hist - cor_mean_simu)[2][1]]) and $(station_name[findmax(cor_hist - cor_mean_simu)[2][2]])")

md"""
##### Gaussian copula hypothesis

For a pair of stations, we transform the marginal $R_s>0$ to $\mathcal{N}(0,1)$ (with the ranks of the wet days of each hidden state). We compare the obtained bi-variate Normal distribution with the Mahalanobis distance to the theoretical $\chi^2(2)$-distriubtion.
"""
corΣ = [correlation(swg, :RR; regime=k) for k in 1:K] # the correlation matrices of the fitted copula
j1 = 10
j2 = 8
plt_qqp_copula = let
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel=L"$\chi^2(2)$-quantile", ylabel="Observed squared Mahalanobis distance",
        title="$(station_name[j1])-$(station_name[j2]) $(ifelse(j1 == 10 && j2 == 8, "(334 km)", ""))", limits=(0, 22, 0, 22), aspect=DataAspect(), width=400, height=400)
    ablines!(ax, 0, 1, color=:black)
    df_12 = leftjoin(data_stations_z[j1], data_stations_z[j2], on=:DATE, makeunique=true)
    @subset!(df_12, :RR .> 0, :RR_1 .> 0)
    for k in 1:K
        df_X = @subset(df_12, :z .== k)
        u = [ordinalrank(df_X.RR), ordinalrank(df_X.RR_1)] ./ (nrow(df_X) + 1) # pseudo-observations: ranks in (0, 1)
        X = stack([quantile.(Normal(), u[1]), quantile.(Normal(), u[2])]; dims=1) # 2 × n
        cor_sigma = [1 corΣ[k][j1, j2]; corΣ[k][j1, j2] 1]
        Σ⁻¹ = inv(cor_sigma)

        X2 = [(x' * Σ⁻¹ * x) for x in eachcol(X)] |> sort
        ecdfX2 = ecdf(X2)(X2) * length(X2) / (length(X2) + 1)

        lines!(ax, quantile(Chisq(2), ecdfX2), X2, color=my_palette(K)[k], linewidth=2, label=L"Z = %$k")
    end
    axislegend(ax, position=:lt)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(plt_qqp_copula, "qq_copula_$(station_name[j1])_$(ifelse(j2 == 8, "LA_HAGUE", station_name[j2]))_Z_full_K_$(K)_d_$(𝐃𝐞𝐠)_m_$(local_order)", save_tuto_path); #src

md"""
## Save and load the generator

The fitted generator is saved as a JSON file with `save_generator`, and `load_generator` reads it back (the regimes included). The result simulates the same ensemble as `swg`.
"""

begin
    file_swg = joinpath(mktempdir(), "paper.swg.json")
    save_generator(file_swg, swg)
    swg_loaded = load_generator(file_swg)
    curve(swg_loaded, :RR, :p; station=STAID[1], regime=2) == curve(swg, :RR, :p; station=STAID[1], regime=2)
end

md"""
## Reproducibility
"""
using InteractiveUtils
InteractiveUtils.versioninfo()

md"""
Package list and version
"""

import Pkg; Pkg.status()
