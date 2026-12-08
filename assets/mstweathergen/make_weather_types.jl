# One-time making of `weather_types.csv`, the weather-type path of the MSTWeatherGen tutorial.
# The types are the Viterbi path of SWG's rain-occurrence HMM (K = 4 regimes, trigonometric seasonality of degree 1,
# no memory, so that every day has a type), fitted to the wet days (RR > 0) of the 108 SAFRAN cells of `safran.csv`.
# Usage, from the root of the repository:
#   julia --project=docs -t auto assets/mstweathergen/make_weather_types.jl
using CSV, DataFrames, Dates
using StochasticWeatherGenerators

here = @__DIR__
obs = CSV.read(joinpath(here, "safran.csv"), DataFrame; types = Dict(:DATE => Date))
stations = CSV.read(joinpath(here, "stations.csv"), DataFrame)
obs = innerjoin(select(obs, :DATE, :STAID, :RR), stations; on = :STAID)
sort!(obs, [:STAID, :DATE])

spec = RegimeHMM(regimes = Regimes(K = 4, season = 1, starts = 5),
    RR = Rain(occurrence = Occurrence(memory = 0), amount = nothing))
swg = @time "Fit of the regimes" fit(obs, spec; seed = 0, verbose = true)
path = decode(swg)
dates, z = path[1], path[2]
@assert dates == Date(2011):Day(1):Date(2021, 12, 31) "the path must cover every day of the data"
CSV.write(joinpath(here, "weather_types.csv"), DataFrame(DATE = dates, z = z))
println("wrote $(length(z)) days; days per type: ", [count(==(k), z) for k in 1:4])
