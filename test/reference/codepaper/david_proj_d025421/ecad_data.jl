# # The ECA&D rain data of the stations
#
# One folder with `stations.txt` and the blended series `RR_STAIDxxxxxx.txt` of each station, as
# downloaded from https://www.ecad.eu.

using Dates
using StochasticWeatherGenerators: dayofyear_Leap

"""
    decimal_degrees(dms) -> Float64

The angle `"±DDD:MM:SS"` in decimal degrees, its sign read from the string so that `"-000:41:29"` is negative.
"""
function decimal_degrees(dms)
    s = strip(dms)
    d, m, sec = parse.(Float64, split(s, ':'))
    return (abs(d) + m / 60 + sec / 3600) * (startswith(s, '-') ? -1 : 1)
end

"""
    great_circle_distance(lat₁, lon₁, lat₂, lon₂) -> Float64

Haversine distance in km between two points given in decimal degrees, on a sphere of radius 6371 km.
"""
function great_circle_distance(lat₁, lon₁, lat₂, lon₂)
    φ₁, φ₂, Δφ, Δλ = deg2rad(lat₁), deg2rad(lat₂), deg2rad(lat₂ - lat₁), deg2rad(lon₂ - lon₁)
    return 2 * 6371.0 * asin(min(1, sqrt(sin(Δφ / 2)^2 + cos(φ₁) * cos(φ₂) * sin(Δλ / 2)^2)))
end

"""
    read_ecad_stations(file) -> NamedTuple

Identifier `STAID`, `name`, latitude `LAT` and longitude `LON` (decimal degrees) of the stations of an ECA&D `stations.txt`.
"""
function read_ecad_stations(file)
    lines = readlines(file)
    header = findfirst(l -> startswith(l, "STAID"), lines)
    rows = [strip.(split(l, ',')) for l in lines[header+1:end] if !isempty(strip(l))]
    return (STAID=[parse(Int, r[1]) for r in rows], name=[String(r[2]) for r in rows],
        LAT=[decimal_degrees(r[4]) for r in rows], LON=[decimal_degrees(r[5]) for r in rows])
end

"""
    read_ecad_rain(file) -> NamedTuple

Days `date`, amounts `RR` (0.1 mm) and quality codes `Q_RR` (0 valid, 1 suspect, 9 missing) of an ECA&D `RR_STAID` file.
"""
function read_ecad_rain(file)
    lines = readlines(file)
    header = findfirst(l -> startswith(lstrip(l), "SOUID"), lines)
    rows = [split(l, ',') for l in lines[header+1:end] if !isempty(strip(l))]
    return (date=[Date(strip(r[2]), dateformat"yyyymmdd") for r in rows],
        RR=[parse(Int, r[3]) for r in rows], Q_RR=[parse(Int, r[4]) for r in rows])
end

"""
    load_ecad_rain(folder, days; order = 1) -> NamedTuple

Rain at the stations of `folder` that miss no day of `days`, in the order of `stations.txt`.

The first `order` days are `Y_past`; the others give the amounts `R` (`D × N`, mm), the
occurrences `Y = R .> 0`, their `dates` and period indices `n2t`. Also returns the stations'
`STAID`, `name`, `LAT` and `LON`, and their `distances` (km).
"""
function load_ecad_rain(folder, days; order=1)
    stations = read_ecad_stations(joinpath(folder, "stations.txt"))
    keep, amounts = Int[], Vector{Float64}[]
    for (j, id) in enumerate(stations.STAID)
        file = joinpath(folder, "RR_STAID" * lpad(id, 6, '0') * ".txt")
        isfile(file) || continue
        series = read_ecad_rain(file)
        rows = findall(d -> first(days) ≤ d ≤ last(days), series.date)
        (series.date[rows] == days && all(!=(9), series.Q_RR[rows])) || continue
        push!(keep, j)
        push!(amounts, series.RR[rows] ./ 10)
    end
    R = permutedims(reduce(hcat, amounts))
    LAT, LON = stations.LAT[keep], stations.LON[keep]
    distances = [great_circle_distance(LAT[i], LON[i], LAT[j], LON[j]) for i in eachindex(keep), j in eachindex(keep)]
    dates = days[order+1:end]
    return (R=R[:, order+1:end], Y=R[:, order+1:end] .> 0, Y_past=R[:, 1:order] .> 0, dates,
        n2t=dayofyear_Leap.(dates), STAID=stations.STAID[keep], name=stations.name[keep], LAT, LON, distances)
end

"""
    observed_occurrences(folder, STAID, days, distances) -> Matrix{Bool}

Whether each station of `STAID` is wet on each of `days` (`D × length(days)`), from the ECA&D files of `folder`.

A station without a valid amount on a day takes the occurrence of the nearest station, by `distances`, that has one.
"""
function observed_occurrences(folder, STAID, days, distances)
    wet = Matrix{Union{Missing,Bool}}(missing, length(STAID), length(days))
    for (s, id) in enumerate(STAID)
        series = read_ecad_rain(joinpath(folder, "RR_STAID" * lpad(id, 6, '0') * ".txt"))
        for (j, day) in enumerate(days)
            i = findfirst(==(day), series.date)
            isnothing(i) || series.Q_RR[i] == 9 || (wet[s, j] = series.RR[i] > 0)
        end
    end
    filled = Matrix{Bool}(undef, size(wet))
    for j in axes(wet, 2)
        observed = findall(!ismissing, view(wet, :, j))
        isempty(observed) && error("no station has a valid amount on $(days[j])")
        for s in axes(wet, 1)
            filled[s, j] = coalesce(wet[s, j], wet[observed[argmin(view(distances, s, observed))], j])
        end
    end
    return filled
end

"""
    spread_small_amounts(R; a, b, step = 0.1) -> Matrix

`R` with the amounts of each site in `(0, b]`, rounded to `step`, replaced by `a + (b - a)` times their rank after a jitter of one `step`.
"""
function spread_small_amounts(R; a, b, step=0.1)
    spread = copy(R)
    for s in axes(R, 1)
        small = findall(r -> 0 < r ≤ b, view(R, s, :))
        jittered = R[s, small] .+ step .* (rand(length(small)) .- 0.5)
        spread[s, small] = a .+ (b - a) .* invperm(sortperm(jittered)) ./ length(small)
    end
    return spread
end
