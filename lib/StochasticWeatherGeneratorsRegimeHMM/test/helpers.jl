# Shared test helpers: toy weather data for the resolution of the blocks.

const FIX = normpath(joinpath(@__DIR__, "..", "..", "..", "test", "reference", "fixtures"))

readfix(name) = JSON.parsefile(joinpath(FIX, name))

# weather data of 2 stations over 10 days, one random matrix per variable; `kinds` declares the extra columns
function toy_data(vars::Symbol...; kinds = (;))
    dts = Date(2001, 1, 1):Day(1):Date(2001, 1, 10)
    rng = Xoshiro(1)
    values = NamedTuple{vars}(ntuple(_ -> 1.0 .+ rand(rng, 2, length(dts)), length(vars)))
    return WeatherData(values, dts; kinds)
end
