# Shared test helpers: the codepaper reference fixtures (`test/reference/codepaper/fixtures`) and small fields.

const CPFIX = normpath(@__DIR__, "..", "..", "..", "test", "reference", "codepaper", "fixtures")

readfix(name) = JSON.parsefile(joinpath(CPFIX, name))

# the supplementary fixtures of the codepaper at d025421 (`make_codepaper_d025421.jl`)
readfix_d025421(name) = JSON.parsefile(joinpath(CPFIX, "..", "fixtures_d025421", name))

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

# Spliced margins with an EGPD tail of degree 1, and their estimator
field_margins() = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 1); at = 1.0, weight = SeasonalProbability(season = 1))
field_margins_estimator(; maxiters) = (tail = MaximumLikelihood(; init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(),
    maxiters, additional_loss = CurveTarget(:κ)),)

# the estimator of the Rain block `b`: the parts `given`, the occurrence counted from the data, the others by default
rain_estimator(b; given...) = Blocks._resolve_estimator(b, (; occurrence = OccurrenceFit(from = :data), given...), "RR")

# a small field: D sites on a line `spacing` km apart, the truth covariance of the codepaper
line_distances(D; spacing = 40.0) = [spacing * abs(i - j) for i in 1:D, j in 1:D]

# the bits of results that depend on how the days are chunked, to compare runs with different numbers of threads
function threads_probe()
    cp = codepaper_field()
    X = fixarray(readfix("latent.json")["X_jit"])
    threshold = quantile.(Normal(), cp.pdry)
    θ = Float64.(readfix("covariance.json")["points"]["interior1"])
    ℓ = ST.pairwise_loglikelihood(ST.GneitingMatern(1.0, θ...), X, threshold, cp.h)
    days = 1:120
    fit = ST.fit_covariance(X[:, days], threshold[:, days], cp.h, [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5];
        lower = ST.COV_LOWER, upper = ST.COV_UPPER, maxiters = 5, solver = LBFGS())
    Xs = ST.simulate_latent_field(Xoshiro(11), cp.truth, cp.h, cp.Y[:, 1:20], cp.pdry[:, 1:20]; lag = 5)
    bits(x) = string(reinterpret(UInt64, Float64(x)); base = 16)
    return [bits(ℓ); bits.([fit.c, fit.a, fit.α, fit.β, fit.δ, fit.ν]); bits.(vec(Xs))]
end
