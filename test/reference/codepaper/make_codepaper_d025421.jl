# Supplementary codepaper fixtures: the margins, the covariance fit and the Gibbs sampler of the current
# HMM_Spatial_codepaper (`david_proj` at d025421, snapshot in `david_proj_d025421/SNAPSHOT.md`), on the synthetic data
# of `fixtures/`, written to `fixtures_d025421/`.
#
#   julia --threads=4 --project=test/reference/codepaper/david_proj test/reference/codepaper/make_codepaper_d025421.jl
#
# The environment is the one of `make_codepaper.jl`: the code of d025421 needs nothing more. No network. Every draw
# comes from a seeded global RNG. `README.md` describes each output file.

using SmoothPeriodicStatsModels
using Optimization, SimpleNonlinearSolve   # load the fitting routines of SmoothPeriodicStatsModels
using OptimizationOptimJL, LineSearches
using StochasticWeatherGenerators: dayofyear_Leap
using Distributions, LogExpFunctions, Random, Dates
using DelimitedFiles, JSON, SHA, TOML

@assert Threads.nthreads() == 4 "the reference runs with 4 threads: julia --threads=4 ..."

const DP = joinpath(@__DIR__, "david_proj_d025421")
const ENVDIR = joinpath(@__DIR__, "david_proj")
const IN = joinpath(@__DIR__, "fixtures")
const OUT = joinpath(@__DIR__, "fixtures_d025421")
isdir(OUT) || mkpath(OUT)

# The three files of d025421 that the reference uses as they are. `fit_real_data.jl` is not included: it activates its
# own project, hard-codes `K = 4` and reads the ECA&D files.
include(joinpath(DP, "ecad_data.jl"))
include(joinpath(DP, "rain_margins.jl"))
include(joinpath(DP, "gaussian_field.jl"))

# # Settings

# fit_real_data.jl:35-56 (the values; `K` and the shrinkage are arguments below)
const T = 366
const WET = 0.1
const SMALL = 1.0
const COV_START = [280.0, 2 / 3, 1.0, 0.5, 0.1, 0.5]   # c, a, α, β, δ, ν
const COV_LOWER = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1]
const COV_UPPER = [1000.0, 10.0, 1.0, 1.0, 10.0, 10.0]

# the synthetic experiment of make_codepaper.jl
const K = 2
const DEGREE_RAIN = 2
const LAT = [47.0, 47.3, 46.7, 47.6, 46.4, 47.1]
const LON = [2.0, 2.6, 2.9, 1.7, 2.2, 3.4]
const D = length(LAT)
const H = [great_circle_distance(LAT[i], LON[i], LAT[j], LON[j]) for i in 1:D, j in 1:D]
const SHRINKAGES = (none=(shrinkage=0.0, ξ_shrinkage=0.0), tame=(shrinkage=1.0, ξ_shrinkage=10.0))
const SEED_GIBBS = (21, 22, 23)

# # Input and output helpers

step_times = Pair{String,Float64}[]
function timed(f, name)
    t0 = time()
    x = f()
    push!(step_times, name => time() - t0)
    println(rpad(name, 20), round(time() - t0; digits=1), " s")
    flush(stdout)
    return x
end

function jarr(A::AbstractArray)
    all(x -> isnan(x) || isfinite(x), A) || error("an infinite value cannot be written")
    return (size=collect(size(A)), data=[isnan(x) ? nothing : x for x in vec(A)])
end
jarr(x::Number) = x

fixarray(d) = reshape(Float64[x === nothing ? NaN : x for x in d["data"]], Tuple(d["size"])...)
readfix(name) = JSON.parsefile(joinpath(IN, name))

const FILES = String[]
function write_json(name, x)
    open(joinpath(OUT, name), "w") do io
        JSON.json(io, x; pretty=2, inline_limit=1_000_000)
        println(io)
    end
    push!(FILES, name)
    return name
end

# # The data of fixtures/ (make_codepaper.jl, S0)

table, header = readdlm(joinpath(IN, "data.csv"), ','; header=true)
@assert vec(header) == ["DATE", "STAID", "RR", "LAT", "LON", "z"]
const ALL_DATES = sort(unique(Date.(table[:, 1])))
const DATES = ALL_DATES[2:end]
const N = length(DATES)
const N2T = dayofyear_Leap.(DATES)
RR_all, z_all = zeros(D, length(ALL_DATES)), zeros(Int, length(ALL_DATES))
for i in axes(table, 1)
    j = findfirst(==(Date(table[i, 1])), ALL_DATES)
    RR_all[table[i, 2], j] = table[i, 3]
    z_all[j] = table[i, 6]
end
R, z = RR_all[:, 2:end], z_all[2:end]
Y = R .> 0
meta = readfix("meta.json")
@assert H == fixarray(meta["sites"]["h"]) "the distances differ from fixtures/meta.json"
pdry = fixarray(readfix("pdry.json")["pdry"])
X_jit = fixarray(readfix("latent.json")["X_jit"])
pipeline = readfix("pipeline.json")
pdry_hat, X_hat = fixarray(pipeline["pdry_hat"]), fixarray(pipeline["X_hat"])
truth_covariance = GneitingMatern(meta["truth"]["covariance"]...)
truth_margins = (; (Symbol(k) => fixarray(meta["truth"]["margins"][k]) for k in ("p", "κ", "σ", "ξ"))...)
laws_truth = rain_distributions(truth_margins, T; a=WET, b=SMALL)

# # Verbatim copies of fit_real_data.jl

# fit_real_data.jl:102-117, with `K`, the degree and the shrinkage as arguments. SWG: the pooled fit is returned too.
function fit_margins_K(R, z, n2t, K; degree, shrinkage, ξ_shrinkage)
    D, n = size(R, 1), 2degree + 1
    # the pooled fit starts from κ = 1, σ = 5 and ξ = 0.8
    flat(η) = [j == 1 ? η : 0.0 for _ in 1:1, _ in 1:D, j in 1:n]
    pooled = fit_rain_margins(R, ones(Int, length(z)), n2t, (κ=flat(0.0), σ=flat(log(5.0)), ξ=flat(logit(0.8)));
        T, a=WET, b=SMALL, maxiters=5000)
    reference = map(θ -> repeat(θ, K), pooled)
    return (; pooled, margins=fit_rain_margins(R, z, n2t, reference[(:κ, :σ, :ξ)]; T, a=WET, b=SMALL, maxiters=10_000,
        reference, shrinkage, ξ_shrinkage))
end

# # Other helpers (as in make_codepaper.jl)

function cell_curves(θ, k, s)
    n = size(θ.κ, 3)
    X = design_matrix(TrigBasis(T, n ÷ 2), 1:T)
    return (p=logistic.(X * θ.p[k, s, :]), κ=exp.(X * θ.κ[k, s, :]), σ=exp.(X * θ.σ[k, s, :]),
        ξ=logistic.(X * θ.ξ[k, s, :]))
end

const CELLS = [(1, 1, 1), (2, 3, 60), (1, 6, 366)]       # (k, s, t)
const CDF_AT = [0.1, 0.55, 1.0, 1.5, 4.0, 20.0]
const QUANTILE_AT = [0.01, 0.2, 0.5, 0.9, 0.999]

function evaluate_cells(θ)
    laws = rain_distributions(θ, T; a=WET, b=SMALL)
    return [begin
        d = laws[k, s, t]
        c = cell_curves(θ, k, s)
        (k=k, s=s, t=t, p=d.p, κ=c.κ[t], σ=c.σ[t], ξ=c.ξ[t],
            r=CDF_AT, cdf=[cdf(d, r) for r in CDF_AT], q=QUANTILE_AT, quantile=[quantile(d, q) for q in QUANTILE_AT])
    end for (k, s, t) in CELLS]
end

coefficients(θ) = (p=jarr(θ.p), κ=jarr(θ.κ), σ=jarr(θ.σ), ξ=jarr(θ.ξ))
covariance_vector(m::GneitingMatern) = [m.c, m.a, m.α, m.β, m.δ, m.ν]

# # G: the Gibbs sampler of the latent field

windows = (w1=1:40, w2=findfirst(==(Date(2004, 2, 10)), DATES):findfirst(==(Date(2004, 3, 20)), DATES))
gibbs_runs = [(name="w1_lag10_sweeps3", window=windows.w1, lag=10, sweeps=3, seed=SEED_GIBBS[1]),
    (name="w2_lag10_sweeps1", window=windows.w2, lag=10, sweeps=1, seed=SEED_GIBBS[2]),
    (name="w1_lag5_sweeps3", window=windows.w1, lag=5, sweeps=3, seed=SEED_GIBBS[3])]
gibbs = timed("G sampler") do
    map(gibbs_runs) do run
        w = run.window
        Random.seed!(run.seed)
        X = simulate_latent_field_gibbs(truth_covariance, H, Y[:, w], pdry[:, w]; run.lag, run.sweeps)
        Random.seed!(run.seed)
        X_forward = simulate_latent_field(truth_covariance, H, Y[:, w], pdry[:, w]; run.lag)
        Rw = rain_amounts(X, Y[:, w], z[w], N2T[w], pdry[:, w], laws_truth)
        (; run.name, first=first(w), last=last(w), run.lag, run.sweeps, run.seed, X=jarr(X), X_forward=jarr(X_forward),
            R=jarr(Rw))
    end
end
write_json("gibbs.json", (
    call="simulate_latent_field_gibbs(truth covariance, h, Y[:, w], pdry[:, w]; lag, sweeps) after Random.seed!(seed); " *
         "rain_amounts(X, Y[:, w], z[w], n2t[w], pdry[:, w], truth laws); X_forward = simulate_latent_field(...; lag) " *
         "after the same seed, the start of the sweeps",
    layout="w = first:last indexes the N data days (1-based); R is not rounded; truth in fixtures/meta.json",
    runs=gibbs,
))

# # C: the pairwise loglikelihood and the covariance fit

threshold = quantile.(Normal(), pdry)
const POINTS = (start=COV_START, truth=[100.0, 0.8, 0.9, 0.7, 0.5, 0.6],
    interior1=[300.0, 1.0, 0.7, 0.4, 0.3, 0.8], interior2=[450.0, 2.5, 0.9, 0.2, 0.6, 1.5])
pairwise(θ) = pairwise_loglikelihood(GneitingMatern(1.0, θ...), X_jit, threshold, H)
loglik_points = map(pairwise, POINTS)
snapshot_points = readfix("covariance.json")["loglikelihood"]
bit_identical_points = NamedTuple{keys(POINTS)}(map(name -> loglik_points[name] == snapshot_points[string(name)], keys(POINTS)))
all(bit_identical_points) || @warn "the pairwise loglikelihood of d025421 differs from fixtures/covariance.json" bit_identical_points
fit_short = timed("C cov short") do
    fit_covariance(X_jit[:, 1:365], threshold[:, 1:365], H, COV_START; lower=COV_LOWER, upper=COV_UPPER, maxiters=100)
end
threshold_hat = quantile.(Normal(), pdry_hat[:, 1:365])
fit_hat = timed("C cov pipeline") do
    fit_covariance(X_hat, threshold_hat, H, COV_START; lower=COV_LOWER, upper=COV_UPPER, maxiters=100)
end
write_json("covariance.json", (
    call="pairwise_loglikelihood(GneitingMatern(1.0, θ...), X_jit, quantile.(Normal(), pdry), h); " *
         "fit_covariance(X, threshold, h, COV_START; lower = COV_LOWER, upper = COV_UPPER, maxiters = 100), " *
         "LBFGS(linesearch = BackTracking()) and reltol = 1e-12",
    layout="parameters are [c, a, α, β, δ, ν] with σ² = 1; short = days 1:365 of X_jit (fixtures/latent.json) with the " *
           "true pdry, pipeline = X_hat with pdry_hat[:, 1:365] (fixtures/pipeline.json); nchunks = 16 (4 threads)",
    nthreads=Threads.nthreads(),
    points=map(θ -> collect(θ), POINTS), loglikelihood=loglik_points,
    bit_identical_to_fixtures=bit_identical_points,
    start=COV_START, lower=COV_LOWER, upper=COV_UPPER, maxiters=100, reltol=1e-12,
    short=(theta=covariance_vector(fit_short),
        loglikelihood=pairwise_loglikelihood(fit_short, X_jit[:, 1:365], threshold[:, 1:365], H)),
    pipeline=(theta=covariance_vector(fit_hat), loglikelihood=pairwise_loglikelihood(fit_hat, X_hat, threshold_hat, H)),
))

# # M: the margins given the true regimes

margins = NamedTuple{keys(SHRINKAGES)}(Tuple(timed("M margins $name") do
    fit_margins_K(R, z, N2T, K; degree=DEGREE_RAIN, λ...)
end for (name, λ) in pairs(SHRINKAGES)))
write_json("margins.json", (
    call="fit_margins of fit_real_data.jl:108-117 given the true regimes: the pooled fit (maxiters = 5000) then each " *
         "regime (maxiters = 10_000) shrunk toward it",
    layout="coefficient arrays are K × D × 5 (pooled: 1 × D × 5); one entry per shrinkage setting; `cells` evaluate the " *
           "laws of the fitted margins at (k, s, t)",
    settings=(a=WET, b=SMALL, T=T, degree=DEGREE_RAIN, maxiters_pooled=5000, maxiters=10_000, penalty=0.1),
    shrinkage=SHRINKAGES,
    fits=map(m -> (pooled=coefficients(m.pooled), margins=coefficients(m.margins), cells=evaluate_cells(m.margins)),
        margins),
))

# # Metadata and checksums

manifest = TOML.parsefile(joinpath(ENVDIR, "Manifest.toml"))
entry(name) = only(manifest["deps"][name])
string(VERSION) == manifest["julia_version"] ||
    @warn "Julia $VERSION, the Manifest was resolved with $(manifest["julia_version"]): the fixtures may differ"
write_json("meta.json", (
    script="test/reference/codepaper/make_codepaper_d025421.jl",
    codepaper_commit="d0254217cf45581d42b7ddb99477cf82096e0705",
    julia_version=string(VERSION), nthreads=Threads.nthreads(),
    packages=NamedTuple(Symbol(p) => entry(p)["version"] for p in ["SmoothPeriodicStatsModels", "Distributions", "Optim",
        "OptimizationOptimJL", "Optimization", "LineSearches", "TruncatedMVN", "BesselK", "SpecialFunctions",
        "SimpleNonlinearSolve", "JSON"]),
    snapshot=NamedTuple(Symbol(f) => bytes2hex(open(sha256, joinpath(DP, f))) for f in sort(filter(endswith(".jl"), readdir(DP)))),
    inputs=NamedTuple(Symbol(f) => bytes2hex(open(sha256, joinpath(IN, f)))
                      for f in ["data.csv", "meta.json", "pdry.json", "latent.json", "covariance.json", "pipeline.json"]),
))
sort!(FILES)
write_json("checksums.json", NamedTuple(Symbol(f) => bytes2hex(open(sha256, joinpath(OUT, f))) for f in FILES))
println("wrote ", length(FILES) + 1, " files to ", OUT, "; total ", round(sum(last, step_times); digits=1), " s in the steps")
