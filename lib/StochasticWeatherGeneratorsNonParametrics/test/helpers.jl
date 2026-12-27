# Synthetic station data; every value is distinct when `distinct = true`, so that a simulated day names its source.

function station_data(; stations = 3, dates = Date(2000, 1, 1):Day(1):Date(2007, 12, 31), seed = 1,
        vars = (:RR, :TX))
    rng = Xoshiro(seed)
    N = length(dates)
    season = [sin(2π * (dayofyear(d) - 100) / 365) for d in dates]
    values = NamedTuple{vars}(Tuple(
        v === :RR ? Matrix{Union{Missing,Float64}}([rand(rng) < 0.6 ? 0.0 : -5log(rand(rng)) for s in 1:stations, n in 1:N]) :
        Matrix{Union{Missing,Float64}}([15 + 8season[n] + s + 2randn(rng) for s in 1:stations, n in 1:N])
        for v in vars))
    return WeatherData(values, collect(dates))
end

# the training days equal to day `l` of member `j` of `sims` at every station and variable
function sources(sims, data, l, j = 1)
    return [n for n in eachindex(dates(data))
            if all(v -> isequal(sims[v][:, l, j], data[v][:, n]), variables(data))]
end

circdist(a, b) = (d = abs(a - b); min(d, 366 - d))
pidx(d) = SWGC.period_index(Leap366(), d)
