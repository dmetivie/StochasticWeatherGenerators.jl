```@meta
EditURL = "../../../examples/v2/tuto_drought.jl"
```


# [Dry spells and rainfall deficits](@id TutoDrought)

````julia
import Pkg;
````

## Question

How long can dry spells and monthly rainfall deficits get at ten French stations, and how sure are we?

Three generators are fitted on the years up to 1999 and simulate 2000–2019 many times. They are first compared with the observations of these years, then used to estimate the impact: the longest dry spell of a year and the months of deficit.

````julia
using StochasticWeatherGenerators
using CairoMakie
using StochasticWeatherGenerators: shortname
using CSV, DataFrames, Dates
using Statistics
````

## Data

`example_data(:france10_rr)` is the daily rainfall (in mm) of ten ECA&D stations. `split_years` cuts it after 1999.

````julia
obs = example_data(:france10_rr)
data = WeatherData(obs)
train, test = split_years(data, 1999)

station_name = let
    file = joinpath(pkgdir(StochasticWeatherGenerators), "weather_files", "stations.txt")
    all_stations = CSV.read(file, DataFrame, header = 18, normalizenames = true, ignoreemptyrows = true)
    ids = unique(obs.STAID)
    [shortname(rstrip(all_stations.STANAME[findfirst(==(id), all_stations.STAID)])) for id in ids]
end;
D = length(station_name)
````

````
10
````

The share of dry days of each station before and after the cut:

````julia
dry_share(x) = round.(vec(mean(Float64.(x[:RR]) .== 0, dims = 2)); digits = 2)

DataFrame(station = station_name, train = dry_share(train), test = dry_share(test))
````

```@raw html
<div><div style = "float: left;"><span>10×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;"><table class = "data-frame" style = "margin-bottom: 6px;"><thead><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;">Row</th><th style = "text-align: left;">station</th><th style = "text-align: left;">train</th><th style = "text-align: left;">test</th></tr><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;"></th><th title = "SubString{String}" style = "text-align: left;">SubStrin…</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th></tr></thead><tbody><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">1</td><td style = "text-align: left;">BOURGES</td><td style = "text-align: right;">0.53</td><td style = "text-align: right;">0.53</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">2</td><td style = "text-align: left;">TOULOUSE</td><td style = "text-align: right;">0.6</td><td style = "text-align: right;">0.59</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">3</td><td style = "text-align: left;">MARIGNANE</td><td style = "text-align: right;">0.77</td><td style = "text-align: right;">0.77</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">4</td><td style = "text-align: left;">LUXEMBOURG</td><td style = "text-align: right;">0.5</td><td style = "text-align: right;">0.51</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">5</td><td style = "text-align: left;">LILLE</td><td style = "text-align: right;">0.51</td><td style = "text-align: right;">0.46</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">6</td><td style = "text-align: left;">EMBRUN</td><td style = "text-align: right;">0.69</td><td style = "text-align: right;">0.69</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">7</td><td style = "text-align: left;">BASTIA</td><td style = "text-align: right;">0.73</td><td style = "text-align: right;">0.64</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">8</td><td style = "text-align: left;">LA HAGUE</td><td style = "text-align: right;">0.53</td><td style = "text-align: right;">0.45</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">9</td><td style = "text-align: left;">CHASSIRON</td><td style = "text-align: right;">0.56</td><td style = "text-align: right;">0.5</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">10</td><td style = "text-align: left;">ORLY</td><td style = "text-align: right;">0.55</td><td style = "text-align: right;">0.53</td></tr></tbody></table></div>
```

At Lille, Bastia, La Hague and Chassiron the test years have 5 to 9 points fewer dry days than the training years. A generator fitted before 2000 cannot follow such a change, whether it comes from the climate or from the station.

## Generators

- `RegimeHMM`: four weather regimes from a hidden Markov model with a seasonal, order 1 rain occurrence. Given the regime, the amounts are seasonal mixtures of two exponentials, coupled between stations by a Gaussian copula.
- `Wilks1998`: a Markov chain for the occurrence and a mixture of two exponentials for the amounts, month by month, with correlated occurrences.
- `KNNResampler`: resamples observed days, all stations together. It has no parametric law and serves as a reference.

````julia
generators = [
    "RegimeHMM" => RegimeHMM(K = 4, RR = Rain(occurrence = Occurrence(memory = 1, season = 1),
        dependence = MultisiteGaussian(by = :regime))),
    "Wilks1998" => Wilks1998(amount = Mixture(Exponential, 2)),
    "KNNResampler" => KNNResampler(),
]
names_gen = first.(generators)

fitted = [fit(g, train; seed = 1, verbose = false) for g in last.(generators)];
````

````
┌ Warning: PairwiseRank: group 4 has 1 station pair(s) with fewer than two joint observations or an undefined rank correlation, e.g. (10, 9); their correlation is set to 0
└ @ StochasticWeatherGeneratorsBlocks
┌ Warning: Ω[2] is not positive definite; replaced by the nearest correlation matrix
└ @ StochasticWeatherGeneratorsBlocks
┌ Warning: Ω[10] is not positive definite; replaced by the nearest correlation matrix
└ @ StochasticWeatherGeneratorsBlocks

````

Each generator simulates 100 members of the twenty test years: 2000 simulated years.

````julia
nsim = 100
sims = [simulate(g, 2000:2019; nsim, seed = 2) for g in fitted];
````

## Validation

`compare` computes a statistic on the observations of 2000–2019 and on each member. Its `coverage` is the share of components (stations, months, pairs, …) whose observed value lies inside the 95% envelope of the members. The `reference` is the coverage obtained when a member replaces the observation: it is what a perfect generator would reach, with its uncertainty.

````julia
statistics = [
    "mean dry spell" => d -> mean_spell(d; wet = false),
    "dry spell distribution" => d -> spell_distribution(d; wet = false, maxlength = 30),
    "monthly total, 10% quantile" => d -> monthly_total_quantile(d; p = 0.1),
    "both stations dry" => pair_probability,
]

results = [compare(f, test, s) for (_, f) in statistics, s in sims]; # statistics × generators

interval(x; digits = 2) = string(round(x.median; digits), " [", round(x.lower; digits), ", ", round(x.upper; digits), "]")

scores = DataFrame(
    [(statistic = first(statistics[i]), generator = names_gen[j], n = r.score.n,
        coverage = round(r.score.coverage; digits = 2), reference_coverage = interval(r.reference.coverage),
        rmse = round(r.score.rmse; sigdigits = 2), reference_rmse = interval(r.reference.rmse; digits = 3))
     for i in eachindex(statistics) for j in eachindex(generators) for r in (results[i, j],)])
````

```@raw html
<div><div style = "float: left;"><span>12×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;"><table class = "data-frame" style = "margin-bottom: 6px;"><thead><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;">Row</th><th style = "text-align: left;">statistic</th><th style = "text-align: left;">generator</th><th style = "text-align: left;">n</th><th style = "text-align: left;">coverage</th><th style = "text-align: left;">reference_coverage</th><th style = "text-align: left;">rmse</th><th style = "text-align: left;">reference_rmse</th></tr><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;"></th><th title = "String" style = "text-align: left;">String</th><th title = "String" style = "text-align: left;">String</th><th title = "Int64" style = "text-align: left;">Int64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "String" style = "text-align: left;">String</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "String" style = "text-align: left;">String</th></tr></thead><tbody><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">1</td><td style = "text-align: left;">mean dry spell</td><td style = "text-align: left;">RegimeHMM</td><td style = "text-align: right;">10</td><td style = "text-align: right;">0.3</td><td style = "text-align: left;">1.0 [0.64, 1.0]</td><td style = "text-align: right;">0.63</td><td style = "text-align: left;">0.117 [0.069, 0.21]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">2</td><td style = "text-align: left;">mean dry spell</td><td style = "text-align: left;">Wilks1998</td><td style = "text-align: right;">10</td><td style = "text-align: right;">0.4</td><td style = "text-align: left;">1.0 [0.7, 1.0]</td><td style = "text-align: right;">0.71</td><td style = "text-align: left;">0.107 [0.055, 0.189]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">3</td><td style = "text-align: left;">mean dry spell</td><td style = "text-align: left;">KNNResampler</td><td style = "text-align: right;">10</td><td style = "text-align: right;">0.4</td><td style = "text-align: left;">1.0 [0.55, 1.0]</td><td style = "text-align: right;">0.42</td><td style = "text-align: left;">0.099 [0.05, 0.22]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">4</td><td style = "text-align: left;">dry spell distribution</td><td style = "text-align: left;">RegimeHMM</td><td style = "text-align: right;">300</td><td style = "text-align: right;">0.8</td><td style = "text-align: left;">0.95 [0.92, 0.97]</td><td style = "text-align: right;">0.016</td><td style = "text-align: left;">0.005 [0.004, 0.006]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">5</td><td style = "text-align: left;">dry spell distribution</td><td style = "text-align: left;">Wilks1998</td><td style = "text-align: right;">300</td><td style = "text-align: right;">0.76</td><td style = "text-align: left;">0.95 [0.92, 0.98]</td><td style = "text-align: right;">0.025</td><td style = "text-align: left;">0.005 [0.004, 0.006]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">6</td><td style = "text-align: left;">dry spell distribution</td><td style = "text-align: left;">KNNResampler</td><td style = "text-align: right;">300</td><td style = "text-align: right;">0.87</td><td style = "text-align: left;">0.95 [0.91, 0.97]</td><td style = "text-align: right;">0.0098</td><td style = "text-align: left;">0.005 [0.004, 0.006]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">7</td><td style = "text-align: left;">monthly total, 10% quantile</td><td style = "text-align: left;">RegimeHMM</td><td style = "text-align: right;">120</td><td style = "text-align: right;">0.82</td><td style = "text-align: left;">0.93 [0.88, 0.98]</td><td style = "text-align: right;">9.4</td><td style = "text-align: left;">7.227 [6.104, 8.455]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">8</td><td style = "text-align: left;">monthly total, 10% quantile</td><td style = "text-align: left;">Wilks1998</td><td style = "text-align: right;">120</td><td style = "text-align: right;">0.82</td><td style = "text-align: left;">0.93 [0.88, 0.98]</td><td style = "text-align: right;">9.0</td><td style = "text-align: left;">7.026 [5.853, 8.019]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">9</td><td style = "text-align: left;">monthly total, 10% quantile</td><td style = "text-align: left;">KNNResampler</td><td style = "text-align: right;">120</td><td style = "text-align: right;">0.92</td><td style = "text-align: left;">0.93 [0.87, 0.98]</td><td style = "text-align: right;">7.5</td><td style = "text-align: left;">7.203 [6.077, 8.972]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">10</td><td style = "text-align: left;">both stations dry</td><td style = "text-align: left;">RegimeHMM</td><td style = "text-align: right;">180</td><td style = "text-align: right;">0.46</td><td style = "text-align: left;">0.96 [0.75, 1.0]</td><td style = "text-align: right;">0.071</td><td style = "text-align: left;">0.017 [0.012, 0.028]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">11</td><td style = "text-align: left;">both stations dry</td><td style = "text-align: left;">Wilks1998</td><td style = "text-align: right;">180</td><td style = "text-align: right;">0.34</td><td style = "text-align: left;">0.94 [0.82, 0.99]</td><td style = "text-align: right;">0.067</td><td style = "text-align: left;">0.016 [0.011, 0.022]</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">12</td><td style = "text-align: left;">both stations dry</td><td style = "text-align: left;">KNNResampler</td><td style = "text-align: right;">180</td><td style = "text-align: right;">0.42</td><td style = "text-align: left;">0.97 [0.77, 1.0]</td><td style = "text-align: right;">0.067</td><td style = "text-align: left;">0.018 [0.011, 0.028]</td></tr></tbody></table></div>
```

No generator reaches the reference coverage:

- **Dry spells**: the resampler is the closest to the observed distribution. `RegimeHMM` and `Wilks1998` give too few spells of one day and too many of a few days.
- **Monthly deficits**: the three are close to each other, a little below the reference.
- **Pairs of stations dry together**: less than half of the observed values are covered, by the resampler of observed days as well. The change in the share of dry days above is one reason.

The frequency of each dry spell length, at three stations. The line is the median of the members, the band their 95% envelope and the points the observations of 2000–2019.

````julia
colors = Makie.wong_colors()[[1, 2, 3]]

fig_spells = let
    fig = Figure()
    for (col, s) in enumerate((1, 5, 10))
        ax = Axis(fig[1, col], title = station_name[s], xlabel = "Length of the dry spell (days)",
            ylabel = col == 1 ? "Frequency" : "", yscale = log10, width = 260, height = 230)
        for j in eachindex(generators)
            t = DataFrame(results[2, j].table)
            t = t[(t.station .== unique(obs.STAID)[s]) .& (t.length .< 30), :]
            floor = 1e-4 # a log scale has no zero
            band!(ax, t.length, max.(t.lower, floor), max.(t.upper, floor), color = (colors[j], 0.2))
            lines!(ax, t.length, max.(t.median, floor), color = colors[j], label = names_gen[j])
            j == 1 && scatter!(ax, t.length, ifelse.(t.observed .> 0, t.observed, NaN), color = :black,
                markersize = 6, label = "Observed")
        end
        ylims!(ax, 1e-4, 1)
    end
    Legend(fig[2, :], content(fig[1, 1]), orientation = :horizontal, framevisible = false)
    resize_to_layout!(fig)
    fig
end
````
![](tuto_drought-18.png)

## Impact

### Longest dry spell of a year

The longest run of days without rain is taken in each calendar year, at each station (a spell is cut at 31 December). The `T`-year return level is the value exceeded on average once every `T` years, here the empirical quantile `1 - 1/T` of the annual values.

````julia
rain(x) = Float64.(x[:RR])
year_of(x) = year.(dates(x))

# station × year
longest_dry(R, yr) = [longest_spell(view(R, s, yr .== y); value = 0) for s in axes(R, 1), y in unique(yr)]

longest_obs = longest_dry(rain(data)[:, year_of(data).>=1956], filter(>=(1956), year_of(data)));
longest_test = longest_dry(rain(test), year_of(test));
longest_sim = [stack(longest_dry(view(s[:RR], :, :, m), year.(dates(s))) for m in 1:nsim) for s in sims]; # station × year × member

return_level(x, T) = quantile(vec(x), 1 - 1 / T)
````

````
return_level (generic function with 1 method)
````

Return levels (in days) of the longest annual dry spell, from the 2000 simulated years of each generator and, for comparison, from the 64 observed years 1956–2019.

````julia
levels(T) = DataFrame(:station => station_name, :observed => [round(return_level(longest_obs[s, :], T); digits = 1) for s in 1:D],
    [Symbol(names_gen[j]) => [round(return_level(longest_sim[j][s, :, :], T); digits = 1) for s in 1:D] for j in eachindex(generators)]...)

levels(10)
````

```@raw html
<div><div style = "float: left;"><span>10×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;"><table class = "data-frame" style = "margin-bottom: 6px;"><thead><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;">Row</th><th style = "text-align: left;">station</th><th style = "text-align: left;">observed</th><th style = "text-align: left;">RegimeHMM</th><th style = "text-align: left;">Wilks1998</th><th style = "text-align: left;">KNNResampler</th></tr><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;"></th><th title = "SubString{String}" style = "text-align: left;">SubStrin…</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th></tr></thead><tbody><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">1</td><td style = "text-align: left;">BOURGES</td><td style = "text-align: right;">22.0</td><td style = "text-align: right;">22.0</td><td style = "text-align: right;">20.0</td><td style = "text-align: right;">23.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">2</td><td style = "text-align: left;">TOULOUSE</td><td style = "text-align: right;">25.0</td><td style = "text-align: right;">24.0</td><td style = "text-align: right;">22.0</td><td style = "text-align: right;">24.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">3</td><td style = "text-align: left;">MARIGNANE</td><td style = "text-align: right;">46.7</td><td style = "text-align: right;">41.0</td><td style = "text-align: right;">43.0</td><td style = "text-align: right;">41.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">4</td><td style = "text-align: left;">LUXEMBOURG</td><td style = "text-align: right;">24.4</td><td style = "text-align: right;">20.0</td><td style = "text-align: right;">19.0</td><td style = "text-align: right;">20.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">5</td><td style = "text-align: left;">LILLE</td><td style = "text-align: right;">23.0</td><td style = "text-align: right;">19.0</td><td style = "text-align: right;">18.0</td><td style = "text-align: right;">20.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">6</td><td style = "text-align: left;">EMBRUN</td><td style = "text-align: right;">37.0</td><td style = "text-align: right;">33.0</td><td style = "text-align: right;">29.1</td><td style = "text-align: right;">33.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">7</td><td style = "text-align: left;">BASTIA</td><td style = "text-align: right;">45.1</td><td style = "text-align: right;">39.0</td><td style = "text-align: right;">43.0</td><td style = "text-align: right;">40.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">8</td><td style = "text-align: left;">LA HAGUE</td><td style = "text-align: right;">25.7</td><td style = "text-align: right;">19.0</td><td style = "text-align: right;">20.0</td><td style = "text-align: right;">21.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">9</td><td style = "text-align: left;">CHASSIRON</td><td style = "text-align: right;">26.0</td><td style = "text-align: right;">23.0</td><td style = "text-align: right;">23.0</td><td style = "text-align: right;">24.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">10</td><td style = "text-align: left;">ORLY</td><td style = "text-align: right;">24.7</td><td style = "text-align: right;">23.0</td><td style = "text-align: right;">20.0</td><td style = "text-align: right;">24.0</td></tr></tbody></table></div>
```

````julia
levels(50)
````

```@raw html
<div><div style = "float: left;"><span>10×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;"><table class = "data-frame" style = "margin-bottom: 6px;"><thead><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;">Row</th><th style = "text-align: left;">station</th><th style = "text-align: left;">observed</th><th style = "text-align: left;">RegimeHMM</th><th style = "text-align: left;">Wilks1998</th><th style = "text-align: left;">KNNResampler</th></tr><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;"></th><th title = "SubString{String}" style = "text-align: left;">SubStrin…</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th></tr></thead><tbody><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">1</td><td style = "text-align: left;">BOURGES</td><td style = "text-align: right;">28.0</td><td style = "text-align: right;">28.0</td><td style = "text-align: right;">26.0</td><td style = "text-align: right;">30.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">2</td><td style = "text-align: left;">TOULOUSE</td><td style = "text-align: right;">32.2</td><td style = "text-align: right;">31.0</td><td style = "text-align: right;">28.0</td><td style = "text-align: right;">30.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">3</td><td style = "text-align: left;">MARIGNANE</td><td style = "text-align: right;">58.4</td><td style = "text-align: right;">55.0</td><td style = "text-align: right;">58.0</td><td style = "text-align: right;">53.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">4</td><td style = "text-align: left;">LUXEMBOURG</td><td style = "text-align: right;">27.7</td><td style = "text-align: right;">25.0</td><td style = "text-align: right;">24.0</td><td style = "text-align: right;">26.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">5</td><td style = "text-align: left;">LILLE</td><td style = "text-align: right;">32.0</td><td style = "text-align: right;">24.0</td><td style = "text-align: right;">23.0</td><td style = "text-align: right;">25.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">6</td><td style = "text-align: left;">EMBRUN</td><td style = "text-align: right;">47.5</td><td style = "text-align: right;">42.0</td><td style = "text-align: right;">36.0</td><td style = "text-align: right;">41.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">7</td><td style = "text-align: left;">BASTIA</td><td style = "text-align: right;">56.5</td><td style = "text-align: right;">53.0</td><td style = "text-align: right;">57.0</td><td style = "text-align: right;">52.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">8</td><td style = "text-align: left;">LA HAGUE</td><td style = "text-align: right;">33.2</td><td style = "text-align: right;">25.0</td><td style = "text-align: right;">26.0</td><td style = "text-align: right;">26.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">9</td><td style = "text-align: left;">CHASSIRON</td><td style = "text-align: right;">30.7</td><td style = "text-align: right;">28.0</td><td style = "text-align: right;">29.0</td><td style = "text-align: right;">31.0</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">10</td><td style = "text-align: left;">ORLY</td><td style = "text-align: right;">34.0</td><td style = "text-align: right;">30.0</td><td style = "text-align: right;">26.0</td><td style = "text-align: right;">31.0</td></tr></tbody></table></div>
```

The longest spells are at the two Mediterranean stations, Marignane and Bastia: more than 40 days once in ten years. At ten years only `KNNResampler` at Bourges gives more than the observed level (23 against 22 days), and the gap is largest at Lille, La Hague, Luxembourg and Embrun.

The return level plot below shows the pooled 2000 years as a line. The band is the 90% range over the 100 members of their sorted twenty annual values: it is what a record of twenty years can look like according to the generator. The points are the observed years.

````julia
# return periods of n sorted values (Weibull plotting positions)
periods(n) = [(n + 1) / (n + 1 - i) for i in 1:n]

fig_levels = let
    fig = Figure()
    Ts = exp.(range(log(1.05), log(200), 80))
    T20, T64 = periods(size(longest_test, 2)), periods(size(longest_obs, 2))
    for s in 1:D
        row, col = fldmod1(s, 2)
        ax = Axis(fig[row, col], title = station_name[s], xscale = log10, xticks = [2, 5, 10, 20, 50, 100, 200],
            xlabel = row == 5 ? "Return period (years)" : "", ylabel = col == 1 ? "Days" : "", width = 320, height = 180)
        for j in eachindex(generators)
            sorted = sort(longest_sim[j][s, :, :]; dims = 1) # year × member
            band!(ax, T20, [quantile(r, 0.05) for r in eachrow(sorted)], [quantile(r, 0.95) for r in eachrow(sorted)],
                color = (colors[j], 0.15))
            lines!(ax, Ts, [return_level(longest_sim[j][s, :, :], T) for T in Ts], color = colors[j], label = names_gen[j])
        end
        scatter!(ax, T64, sort(longest_obs[s, :]), color = :black, marker = :xcross, markersize = 7, label = "Observed 1956–2019")
        scatter!(ax, T20, sort(longest_test[s, :]), color = :black, markersize = 6, label = "Observed 2000–2019")
    end
    Legend(fig[6, :], content(fig[1, 1]), orientation = :horizontal, framevisible = false, nbanks = 2)
    resize_to_layout!(fig)
    fig
end
````
![](tuto_drought-25.png)

### Months of deficit

A station is in deficit in a month when its total is below the 10% quantile of the totals of this calendar month over the training years 1956–1999. By construction, one month out of ten of the training period is in deficit.

````julia
# station × month, for consecutive dates made of whole months
function monthly_totals(R, d)
    months = unique(yearmonth.(d))
    return stack([vec(sum(view(R, :, yearmonth.(d) .== Ref(m)), dims = 2)) for m in months])
end

train_months = year_of(train) .>= 1956
totals_train = monthly_totals(rain(train)[:, train_months], dates(train)[train_months]);
threshold = [quantile(totals_train[s, m:12:end], 0.1) for s in 1:D, m in 1:12];

# the columns of `totals` start in January
deficit(totals) = [totals[s, k] < threshold[s, mod1(k, 12)] for s in axes(totals, 1), k in axes(totals, 2)]

deficit_test = deficit(monthly_totals(rain(test), dates(test)));
deficit_sim = [[deficit(monthly_totals(view(s[:RR], :, :, m), dates(s))) for m in 1:nsim] for s in sims];
````

A regional deficit touches several stations in the same month. The figure shows the share of the months in which at least `k` of the ten stations are in deficit, with the 90% range over the members.

````julia
share_at_least(x) = [mean(sum(x, dims = 1) .>= k) for k in 1:D]

fig_deficit = let
    fig = Figure()
    for j in eachindex(generators)
        ax = Axis(fig[1, j], title = names_gen[j], xlabel = "Stations in deficit, at least",
            ylabel = j == 1 ? "Share of the months" : "", xticks = 1:D, width = 270, height = 230)
        X = stack(share_at_least.(deficit_sim[j])) # k × member
        band!(ax, 1:D, [quantile(r, 0.05) for r in eachrow(X)], [quantile(r, 0.95) for r in eachrow(X)],
            color = (colors[j], 0.3))
        lines!(ax, 1:D, [median(r) for r in eachrow(X)], color = colors[j])
        scatter!(ax, 1:D, share_at_least(deficit_test), color = :black, markersize = 8)
        ylims!(ax, 0, 0.55)
    end
    resize_to_layout!(fig)
    fig
end
````
![](tuto_drought-29.png)

`Wilks1998` almost never puts half of the stations in deficit in the same month. Its stations are linked through the daily occurrence only, the amounts being independent. `RegimeHMM`, whose regimes and amounts are shared or correlated between stations, and the resampler, which copies whole days, are much closer to the observations.

## Spread

The members of one generator differ by chance alone: this is the variability of a twenty-year record. The generators differ by their assumptions. The table gives, for each generator, the median over the members and their 90% range, next to the value observed in 2000–2019.

````julia
impacts = [
    # 10-year level of the longest annual dry spell, mean over stations (days)
    "10-year longest dry spell (days)" =>
        (mean(return_level(longest_test[s, :], 10) for s in 1:D),
         [[mean(return_level(x[s, :, m], 10) for s in 1:D) for m in 1:nsim] for x in longest_sim]),
    "months of deficit per station and year" =>
        (12 * mean(deficit_test), [[12 * mean(x) for x in xs] for xs in deficit_sim]),
    "share of months with 5 stations or more in deficit" =>
        (share_at_least(deficit_test)[5], [[share_at_least(x)[5] for x in xs] for xs in deficit_sim]),
]

spread = DataFrame([(impact = name, generator = names_gen[j], observed = round(y; digits = 3),
    median = round(median(x[j]); digits = 3), q05 = round(quantile(x[j], 0.05); digits = 3),
    q95 = round(quantile(x[j], 0.95); digits = 3)) for (name, (y, x)) in impacts for j in eachindex(generators)])
````

```@raw html
<div><div style = "float: left;"><span>9×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;"><table class = "data-frame" style = "margin-bottom: 6px;"><thead><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;">Row</th><th style = "text-align: left;">impact</th><th style = "text-align: left;">generator</th><th style = "text-align: left;">observed</th><th style = "text-align: left;">median</th><th style = "text-align: left;">q05</th><th style = "text-align: left;">q95</th></tr><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;"></th><th title = "String" style = "text-align: left;">String</th><th title = "String" style = "text-align: left;">String</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th></tr></thead><tbody><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">1</td><td style = "text-align: left;">10-year longest dry spell (days)</td><td style = "text-align: left;">RegimeHMM</td><td style = "text-align: right;">26.48</td><td style = "text-align: right;">25.495</td><td style = "text-align: right;">23.782</td><td style = "text-align: right;">27.468</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">2</td><td style = "text-align: left;">10-year longest dry spell (days)</td><td style = "text-align: left;">Wilks1998</td><td style = "text-align: right;">26.48</td><td style = "text-align: right;">25.2</td><td style = "text-align: right;">23.166</td><td style = "text-align: right;">26.802</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">3</td><td style = "text-align: left;">10-year longest dry spell (days)</td><td style = "text-align: left;">KNNResampler</td><td style = "text-align: right;">26.48</td><td style = "text-align: right;">25.9</td><td style = "text-align: right;">24.138</td><td style = "text-align: right;">28.36</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">4</td><td style = "text-align: left;">months of deficit per station and year</td><td style = "text-align: left;">RegimeHMM</td><td style = "text-align: right;">1.145</td><td style = "text-align: right;">0.93</td><td style = "text-align: right;">0.779</td><td style = "text-align: right;">1.11</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">5</td><td style = "text-align: left;">months of deficit per station and year</td><td style = "text-align: left;">Wilks1998</td><td style = "text-align: right;">1.145</td><td style = "text-align: right;">0.698</td><td style = "text-align: right;">0.594</td><td style = "text-align: right;">0.78</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">6</td><td style = "text-align: left;">months of deficit per station and year</td><td style = "text-align: left;">KNNResampler</td><td style = "text-align: right;">1.145</td><td style = "text-align: right;">1.07</td><td style = "text-align: right;">0.903</td><td style = "text-align: right;">1.266</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">7</td><td style = "text-align: left;">share of months with 5 stations or more in deficit</td><td style = "text-align: left;">RegimeHMM</td><td style = "text-align: right;">0.042</td><td style = "text-align: right;">0.029</td><td style = "text-align: right;">0.016</td><td style = "text-align: right;">0.05</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">8</td><td style = "text-align: left;">share of months with 5 stations or more in deficit</td><td style = "text-align: left;">Wilks1998</td><td style = "text-align: right;">0.042</td><td style = "text-align: right;">0.004</td><td style = "text-align: right;">0.0</td><td style = "text-align: right;">0.008</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">9</td><td style = "text-align: left;">share of months with 5 stations or more in deficit</td><td style = "text-align: left;">KNNResampler</td><td style = "text-align: right;">0.042</td><td style = "text-align: right;">0.05</td><td style = "text-align: right;">0.029</td><td style = "text-align: right;">0.075</td></tr></tbody></table></div>
```

The range of the medians of the three generators, against the mean width of their 90% ranges:

````julia
DataFrame([(impact = name, between_generators = round(maximum(median.(x)) - minimum(median.(x)); digits = 3),
    between_members = round(mean(quantile(v, 0.95) - quantile(v, 0.05) for v in x); digits = 3)) for (name, (_, x)) in impacts])
````

```@raw html
<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;"><table class = "data-frame" style = "margin-bottom: 6px;"><thead><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;">Row</th><th style = "text-align: left;">impact</th><th style = "text-align: left;">between_generators</th><th style = "text-align: left;">between_members</th></tr><tr class = "columnLabelRow"><th class = "stubheadLabel" style = "font-weight: bold; text-align: right;"></th><th title = "String" style = "text-align: left;">String</th><th title = "Float64" style = "text-align: left;">Float64</th><th title = "Float64" style = "text-align: left;">Float64</th></tr></thead><tbody><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">1</td><td style = "text-align: left;">10-year longest dry spell (days)</td><td style = "text-align: right;">0.7</td><td style = "text-align: right;">3.848</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">2</td><td style = "text-align: left;">months of deficit per station and year</td><td style = "text-align: right;">0.372</td><td style = "text-align: right;">0.294</td></tr><tr class = "dataRow"><td class = "rowLabel" style = "font-weight: bold; text-align: right;">3</td><td style = "text-align: left;">share of months with 5 stations or more in deficit</td><td style = "text-align: right;">0.046</td><td style = "text-align: right;">0.029</td></tr></tbody></table></div>
```

- **Longest dry spells**: chance (the members) weighs more than the choice of the generator, about 4 days against less than 1 day on the 10-year level.
- **Widespread deficits**: the choice of the generator weighs more than chance, because of `Wilks1998`.
- **Months of deficit**: the observed number is above the 90% range of `RegimeHMM` and `Wilks1998`, and inside that of `KNNResampler`.

## Limits

- `KNNResampler` only copies observed days: it gives no daily amount beyond those of the training years. Its long spells are new combinations of observed days.
- The feature vector of `KNNResampler` is regional (mean standardized rain and fraction of wet stations): the dry and wet spells of each station come out 1-15 % shorter than observed (9 % on average), even on the training years.
- All three generators are stationary: fitted on 1956–1999, they simulate 2000–2019 with the climate of the training years.
- The series are not homogenized: a change of instrument or of site is seen as a change of climate.
- The spread of the members does not include the uncertainty of the estimated parameters.
- Return levels beyond the length of the training record (44 years) rest on the model and not on observations.
- Only rain is used: a drought also depends on temperature and evapotranspiration.

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

