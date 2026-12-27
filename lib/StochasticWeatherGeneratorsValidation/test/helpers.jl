# data of D stations from a D×N matrix, from `start`
wd(R; start = Date(2001, 1, 1), kw...) = WeatherData((RR = R,), start:Day(1):start+Day(size(R, 2) - 1); kw...)

# an ensemble with the D×N×M amounts `A`, dates from `start`
function ensemble(A; start = Date(2001, 1, 1), stations = collect(1:size(A, 1)), coords = (;))
    D, N, M = size(A)
    d = collect(start:Day(1):start+Day(N - 1))
    return WeatherSimulation{Float64,Date,Int,Leap366,Nothing}([:RR], [:RR], [:rain], [float(A)], nothing,
        collect(1:M), d, stations, :date, :station, coords, :lonlat, Leap366(), (seed = UInt64(0), generator = "test"))
end

# the value of a table at the row with these labels
function at(t; labels...)
    i = findall(k -> all(t[n][k] == v for (n, v) in pairs(labels)), eachindex(t.value))
    return t.value[only(i)]
end
