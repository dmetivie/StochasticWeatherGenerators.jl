# Weather Data

[`fit`](@ref) takes a table with a date column, a station column and one column per variable. [`read_stations`](@ref) reads station files into it, and two datasets ship with the package.

```@contents
Pages = ["data.md"]
Depth = 2
```

## Reading stations

`read_stations(source, ...)` returns one long `DataFrame`, with a row per station and day. The source selects the format: [`ECA`](@ref), [`INRAE`](@ref) or [`MeteoFrance`](@ref).

### ECA dataset

From the [European Climate Assessment & Dataset project](https://www.ecad.eu/), at this [link for the zip](https://www.ecad.eu/dailydata/predefinedseries.php) of all stations per variable and at this [link for a custom](https://www.ecad.eu/dailydata/customquery.php) **manual** query.
The project has no API to extract a specific file automatically.

`read_stations(ECA(), staids, path)` reads the files `ECA_blend_<var>/<VAR>_STAID<id>.txt` of the folder `path`, here the files of the package, and returns the columns `DATE`, `STAID` and the variable. `dates` keeps a period, `scale` converts the unit (ECA&D gives the rain in 0.1 mm) and `stations_file` adds the coordinates `LAT` and `LON`.

```@example data
using StochasticWeatherGenerators, DataFrames, Dates

files = joinpath(pkgdir(StochasticWeatherGenerators), "weather_files")
rr = read_stations(ECA(), [32, 33], files; var = "RR", dates = (Date(2000), Date(2000, 12, 31)),
                   stations_file = joinpath(files, "stations.txt"))
first(rr, 5)
```

With `url = true`, `path` is the beginning of the address of the files, for example `"https://raw.githubusercontent.com/dmetivie/StochasticWeatherGenerators.jl/master/weather_files/ECA_blend_rr/RR_"`.

### INRAE

The INRAE CLIMATIK platform [delannoy2022climatik](@cite) ([https://agroclim.inrae.fr/climatik/](https://agroclim.inrae.fr/climatik/), in French), managed by the AgroClim laboratory of Avignon, France, has weather stations. Their API is not open access.

`read_stations(INRAE(), files; impute = [:RR, :TX])` reads CLIMATIK files, local paths or URLs, and returns the columns `DATE, STAID, RR, TN, TX, QQ, ETPP`. The generators need complete data over the fitted days, so `impute` lists the columns whose missing values are interpolated.

```julia
obs = read_stations(INRAE(), station_files; impute = [:RR, :TX, :TN, :QQ, :ETPP])
```

### [Météo France](@id DataMeteofrance)

Météo France publishes its daily data on [Data.Gouv.fr](https://www.data.gouv.fr/en/datasets/). The reader is disabled since the API changed in 2024: `read_stations(MeteoFrance(), ...)` raises an error. Download the files from the website and read them with CSV.jl, then pass the `DataFrame` to `fit`.

## Datasets shipped with the package

- [`example_data`](@ref)`(:france10_rr)` is the daily rainfall of the ten ECA&D stations of the paper, from 1955-12-31 to 2019-12-31, with the columns `DATE, STAID, RR, LAT, LON`.
- [`pretrained`](@ref)`(:france10_K4_d1_m1)` is the regime model of the paper on these stations (four regimes, a seasonal degree of 1 and a memory of 1): the hidden Markov model and the regime of every day, as frozen regimes for `Regimes(pretrained(:france10_K4_d1_m1))`.

```@example data
example_data(), pretrained()
```

```@example data
rain = example_data(:france10_rr)
first(rain, 3)
```

## Data manipulation

The data utilities of version 1 are `public`, not exported: use `StochasticWeatherGenerators.clean_data`, or `using StochasticWeatherGenerators: clean_data`. They are listed in the [API of the umbrella](api/umbrella.md).

## References

```@bibliography
Pages = ["data.md"]
```
