# Shared test helpers: the codepaper reference fixtures (`test/reference/codepaper/fixtures`) and small fields.

const CPFIX = normpath(@__DIR__, "..", "..", "..", "test", "reference", "codepaper", "fixtures")

readfix(name) = JSON.parsefile(joinpath(CPFIX, name))

# an array from `{"size": [...], "data": [...]}`, column-major, `null` for NaN
fixarray(d) = reshape(Float64[x === nothing ? NaN : x for x in d["data"]], Tuple(d["size"])...)

# the coefficients `(; p, κ, σ, ξ)` of the margins of a fixture, each K × D × n
fixmargins(d) = (; (Symbol(k) => fixarray(d[k]) for k in ("p", "κ", "σ", "ξ"))...)

# the synthetic data of the codepaper fixtures: D = 6 sites, N = 1460 days after the `Y_past` day
function codepaper_field()
    meta = readfix("meta.json")
    f = CSV.File(joinpath(CPFIX, "data.csv"))
    ds = sort!(unique(f.DATE))
    ids = sort!(unique(f.STAID))
    iday = Dict(d => i for (i, d) in enumerate(ds))
    isite = Dict(s => i for (i, s) in enumerate(ids))
    RR = zeros(length(ids), length(ds))
    z = zeros(Int, length(ds))
    for r in f
        RR[isite[r.STAID], iday[r.DATE]] = r.RR
        z[iday[r.DATE]] = r.z
    end
    days = ds[2:end]
    R = RR[:, 2:end]
    coords = (LAT = Float64.(meta["sites"]["LAT"]), LON = Float64.(meta["sites"]["LON"]))
    return (; meta, dates = days, R, Y = BitMatrix(R .> 0), Ypast = BitVector(RR[:, 1] .> 0), z = z[2:end],
        n2t = [SWGC.period_index(SWGC.Leap366(), d) for d in days], h = fixarray(meta["sites"]["h"]),
        pdry = fixarray(readfix("pdry.json")["pdry"]),
        truth = ST.GneitingMatern(Float64.(meta["truth"]["covariance"])...),
        wd = SWGC.WeatherData((RR = R,), days; stations = collect(eachindex(ids)), coords),
        past = (RR = RR[:, 1:1],))
end

# a small field: D sites on a line `spacing` km apart, the truth covariance of the codepaper
line_distances(D; spacing = 40.0) = [spacing * abs(i - j) for i in 1:D, j in 1:D]
