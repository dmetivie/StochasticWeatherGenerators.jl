# Codepaper golden fixtures: synthetic data, then the fits and samplers of the rain model of
# HMM_Spatial_codepaper (`david_proj`, snapshot in `david_proj/SNAPSHOT.md`) with SmoothPeriodicStatsModels
# 4.1.0, written to `fixtures/`. Steps S0-S7 of `docs/design/09-stage-c-plan.md` §4.1.
#
#   julia +1.13.1 --threads=4 --project=test/reference/codepaper/david_proj test/reference/codepaper/make_codepaper.jl
#
# No network. Every draw comes from a seeded global RNG, so a second run on the same Julia, the same
# Manifest and 4 threads writes the same bytes. The spatial HMM (S6, S7) draws its quasi-Monte-Carlo points
# from task-local streams, which depend on the thread count: the driver insists on 4 threads.
# `README.md` describes each output file.

using SmoothPeriodicStatsModels
using Optimization, SimpleNonlinearSolve   # load the fitting routines of SmoothPeriodicStatsModels
using OptimizationOptimJL, LineSearches
using StochasticWeatherGenerators: dayofyear_Leap
using Distributions, LogExpFunctions, Random, Dates
using JSON, SHA, TOML

@assert Threads.nthreads() == 4 "the reference runs with 4 threads: julia --threads=4 ..."

const DP = joinpath(@__DIR__, "david_proj")
const OUT = joinpath(@__DIR__, "fixtures")
isdir(OUT) || mkpath(OUT)

# The three files of david_proj that the reference uses as they are. `fit_real_data.jl` is not included: it
# activates its own project and hard-codes `K = 4`.
include(joinpath(DP, "ecad_data.jl"))
include(joinpath(DP, "rain_margins.jl"))
include(joinpath(DP, "gaussian_field.jl"))

# The committed `gaussian_field.jl` of 1f782e0, in its own module, to check that the active-pair version
# above gives the same sums.
module GaussianField1f782e0
include(joinpath(@__DIR__, "david_proj", "gaussian_field_1f782e0.jl"))
end

# # Settings

# fit_real_data.jl:34-51 (the values; `K` is an argument below)
const T = 366                            # period, the days of a leap year
const ORDER = 1                          # days of local memory
const DEGREE_HMM = 1                     # trigonometric degree of the HMM coefficients
const TDIST = 0.3                        # the range M-step uses pairs closer than TDIST × the largest distance
const QMC_M = 30                         # quasi-Monte-Carlo points per site in the spatial likelihood
const WET = 0.1                          # smallest wet-day amount, mm
const SMALL = 1.0                        # amounts in [WET, SMALL] are uniform, those above SMALL + EGPD
const LAG = 10                           # days each simulated day is conditioned on
const COV_START = [280.0, 2 / 3, 1.0, 0.5, 0.1, 0.5]   # c, a, α, β, δ, ν
const COV_LOWER = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1]
const COV_UPPER = [1000.0, 10.0, 1.0, 1.0, 10.0, 10.0]

# the synthetic experiment
const K = 2                              # hidden states
const DEGREE_RAIN = 2                    # trigonometric degree of the margins
const SOLVER_HMM = "LBFGS(linesearch = BackTracking())"
const LAT = [47.0, 47.3, 46.7, 47.6, 46.4, 47.1]
const LON = [2.0, 2.6, 2.9, 1.7, 2.2, 3.4]
const D = length(LAT)
const ALL_DATES = Date(2001, 1, 1):Day(1):Date(2004, 12, 31)   # the first day is the `Y_past` day
const DATES = ALL_DATES[2:end]
const N = length(DATES)                  # 1460, 2004-02-29 included
const STAID = collect(1:D)
const H = [great_circle_distance(LAT[i], LON[i], LAT[j], LON[j]) for i in 1:D, j in 1:D]
const N2T = dayofyear_Leap.(DATES)
const SEED = (data=20261127, field=1, jitter=7, slices=3, spatial=5, viterbi=9, windows=(11, 12, 13))

# # Output helpers

step_times = Pair{String,Float64}[]
function timed(f, name)
    t0 = time()
    x = f()
    push!(step_times, name => time() - t0)
    println(rpad(name, 16), round(time() - t0; digits=1), " s")
    flush(stdout)
    return x
end

# an array as `{"size": [...], "data": [column-major, null for NaN]}`
function jarr(A::AbstractArray)
    all(x -> isnan(x) || isfinite(x), A) || error("an infinite value cannot be written")
    return (size=collect(size(A)), data=[isnan(x) ? nothing : x for x in vec(A)])
end
jarr(x::Number) = x

const FILES = String[]
function write_json(name, x)
    open(joinpath(OUT, name), "w") do io
        JSON.json(io, x; pretty=2, inline_limit=1_000_000)
        println(io)
    end
    push!(FILES, name)
    return name
end

# # Verbatim copies of fit_real_data.jl

# fit_real_data.jl:58-62
function dry_probability(hmm::ARPeriodicHMMSpatial, z, Y, Y_past, n2t)
    @assert size(hmm.B, 4) == 2 "written for one day of memory"
    previous = [Y_past[:, end] Y[:, 1:(end-1)]]
    return [1 - hmm.B[z[n], n2t[n], s, previous[s, n]+1] for s in axes(Y, 1), n in axes(Y, 2)]
end

# fit_real_data.jl:69-82, with `K`, `R0` and `maxiter` as arguments. SWG: the seeds of the two random stages, and
# every intermediate model is returned.
function fit_occurrences_K(Y, Y_past, n2t, distances, K; R0, maxiter, seeds)
    solver = LBFGS(linesearch=LineSearches.BackTracking())
    Random.seed!(seeds.slices)   # SWG
    slices = fit_mle_all_slices(randARPeriodicHMM(K, T, size(Y, 1), ORDER; ξ=[1; zeros(K - 1)], ref_station=1),
        Y, Y_past; n2t, robust=true, rand_ini=true, Dirichlet_α=0.8, n_random_ini=1, Yₜ_extanted=[-12, -7, 0, 6, 13])
    θᴬ, θᴮ = fit_θ!(slices, DEGREE_HMM)
    independent, independent_history = fit_mle(SmoothARPeriodicHMM(slices.a, θᴬ, θᴮ, T), Y, Y_past;
        n2t, solver, ensemble=EnsembleThreads(), maxiter=10_000, tol=1e-3, robust=true)
    θᴿ = [j == 1 ? log(R0) : 0.0 for _ in 1:K, j in 1:(2DEGREE_HMM+1)]
    start = SmoothARPeriodicHMMSpatial(fill(1 / K, K), parameters(independent).A, parameters(independent).B,
        θᴿ, T, distances; QMC_m=QMC_M)
    spatial, history = fit_spatial_K(start, Y, Y_past, n2t; maxiter, tdist=TDIST, seed=seeds.spatial)
    return (; slices, start_coefficients=(a=copy(slices.a), A=copy(θᴬ), B=copy(θᴮ)),
        independent, independent_history, start, spatial, history)
end

# fit_real_data.jl:80-81, the spatial EM, with `maxiter` and `tdist` as arguments. SWG: the seed.
function fit_spatial_K(start, Y, Y_past, n2t; maxiter, tdist, seed)
    solver = LBFGS(linesearch=LineSearches.BackTracking())
    Random.seed!(seed)   # SWG
    return fit_mle(start, Y, Y_past; n2t, solver, ensemble=EnsembleThreads(),
        maxiter, tol=1e-3, maxiters_R=100, tdist)
end

# fit_real_data.jl:89-97, with `K`, `degree` and the two budgets as arguments. SWG: the pooled fit is returned too.
function fit_margins_K(R, z, n2t, K; maxiters_pooled, maxiters, degree)
    D, n = size(R, 1), 2degree + 1
    # the pooled fit starts from κ = 1, σ = 5 and ξ = 0.8
    flat(η) = [j == 1 ? η : 0.0 for _ in 1:1, _ in 1:D, j in 1:n]
    pooled = fit_rain_margins(R, ones(Int, length(z)), n2t, (κ=flat(0.0), σ=flat(log(5.0)), ξ=flat(logit(0.8)));
        T, a=WET, b=SMALL, maxiters=maxiters_pooled)
    θ0 = map(θ -> repeat(θ, K), pooled[(:κ, :σ, :ξ)])
    return (; pooled, margins=fit_rain_margins(R, z, n2t, θ0; T, a=WET, b=SMALL, maxiters))
end

# fit_real_data.jl:104-108, with `maxiters` as an argument
function fit_latent_covariance(R, Y, z, n2t, pdry, margins, distances; maxiters)
    X = latent_field(R, Y, z, n2t, pdry, rain_distributions(margins, T; a=WET, b=SMALL))
    return fit_covariance(X, quantile.(Normal(), pdry), distances, COV_START;
        lower=COV_LOWER, upper=COV_UPPER, maxiters)
end

# # Other helpers

# rain_margins.jl:113-125 (`fit_egpd`), returning the solution
function fit_egpd_solution(y, t, θ0, T; maxiters, penalty=0.1)
    family = egpd_family(T, (length(θ0) ÷ 3 - 1) ÷ 2)
    design = PeriodicDesign(family.spec, 1:T)
    groups = group_by_time(t, T)
    nll = PeriodicNLL(family, design, y, groups)
    w = length.(groups) ./ max(length(y), 1)
    Xκ = design.designs[blockindex(family.spec, :κ)]
    ηκ = Vector{float(eltype(θ0))}(undef, size(Xκ, 1))
    loss(θ, _) = nll(θ) + _κ_penalty(ηκ, Xκ, coefs(family.spec, θ, :κ), w, penalty)
    sol = fit_loss_optim(loss, y, θ0; solver=NelderMead(), adtype=NoAD(), solve_kwargs=(; maxiters))
    return (; sol, nll=nll(sol.u), penalty=_κ_penalty(ηκ, Xκ, coefs(family.spec, sol.u, :κ), w, penalty))
end

# the periodic curves `p, κ, σ, ξ` of a cell of `(; p, κ, σ, ξ)`, as in `rain_distributions`
function cell_curves(θ, k, s)
    n = size(θ.κ, 3)
    X = design_matrix(TrigBasis(T, n ÷ 2), 1:T)
    return (p=logistic.(X * θ.p[k, s, :]), κ=exp.(X * θ.κ[k, s, :]), σ=exp.(X * θ.σ[k, s, :]),
        ξ=logistic.(X * θ.ξ[k, s, :]))
end

const CELLS = [(1, 1, 1), (2, 3, 60), (1, 6, 366)]       # (k, s, t)
const CDF_AT = [0.1, 0.55, 1.0, 1.5, 4.0, 20.0]
const QUANTILE_AT = [0.01, 0.2, 0.5, 0.9, 0.999]
const EXCESS_AT = [0.5, 3.0, 19.0]                        # tail excesses r - SMALL

function evaluate_cells(θ)
    laws = rain_distributions(θ, T; a=WET, b=SMALL)
    return [begin
        d = laws[k, s, t]
        c = cell_curves(θ, k, s)
        (k=k, s=s, t=t, p=d.p, κ=c.κ[t], σ=c.σ[t], ξ=c.ξ[t],
            r=CDF_AT, cdf=[cdf(d, r) for r in CDF_AT],
            q=QUANTILE_AT, quantile=[quantile(d, q) for q in QUANTILE_AT],
            excess=EXCESS_AT, tail_logpdf=[logpdf(d.tail, y) for y in EXCESS_AT])
    end for (k, s, t) in CELLS]
end

coefficients(θ) = (p=jarr(θ.p), κ=jarr(θ.κ), σ=jarr(θ.σ), ξ=jarr(θ.ξ))
covariance_vector(m::GneitingMatern) = [m.c, m.a, m.α, m.β, m.δ, m.ν]
history_summary(h) = (converged=h.converged, iterations=h.iterations, best_iteration=h.best_iteration,
    loglikelihood=h.loglik, logtots=h.logtots)

# # S0: the truth and the synthetic data

const TRUTH = let
    q = [0.55 0.75; 0.12 0.30]                                # q[k, h]: wet probability, h = 1 + previous day wet
    θᴬ = zeros(K, K - 1, 3)
    θᴬ[1, 1, :] = [1.5, 0.3, 0.0]
    θᴬ[2, 1, :] = [-1.5, 0.3, 0.0]
    θᴮ = zeros(K, D, 2, 3)
    for k in 1:K, s in 1:D, h in 1:2
        θᴮ[k, s, h, :] = [logit(q[k, h]) + 0.1 * (s - 3.5), 0.3, 0.0]
    end
    θᴿ = [log(150.0) 0.2 0.0; log(60.0) 0.0 0.0]
    margins = (p=zeros(K, D, 5), κ=zeros(K, D, 5), σ=zeros(K, D, 5), ξ=zeros(K, D, 5))
    for k in 1:K, s in 1:D
        margins.p[k, s, :] = [logit(0.35), 0.2, 0, 0, 0]
        margins.κ[k, s, :] = [log(1.2), 0, 0, 0, 0]
        margins.σ[k, s, :] = [log(3 + 2 * (2 - k)), 0.3, 0, 0, 0]
        margins.ξ[k, s, :] = [logit(0.15), 0, 0, 0, 0]
    end
    (a=[0.5, 0.5], q, θᴬ, θᴮ, θᴿ, margins, covariance=GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6))
end

hmm_truth = SmoothARPeriodicHMMSpatial(TRUTH.a, TRUTH.θᴬ, TRUTH.θᴮ, TRUTH.θᴿ, T, H; QMC_m=QMC_M)
hmm_truth_evaluated = ARPeriodicHMMSpatial(hmm_truth)
laws_truth = rain_distributions(TRUTH.margins, T; a=WET, b=SMALL)

Random.seed!(SEED.data)
Y_past = rand(Bool, D, 1)
z, Y = timed("S0 occurrences") do
    rand(hmm_truth, N2T; Y_past, seq=true)
end
pdry = dry_probability(hmm_truth_evaluated, z, Y, Y_past, N2T)
Random.seed!(SEED.field)
X_truth = timed("S0 field") do
    simulate_latent_field(TRUTH.covariance, H, Y, pdry; lag=LAG)
end
R = round.(rain_amounts(X_truth, Y, z, N2T, pdry, laws_truth); digits=1)
@assert all(isfinite, R) && (R .> 0) == Y "inconsistent amounts"

open(joinpath(OUT, "data.csv"), "w") do io
    println(io, "DATE,STAID,RR,LAT,LON,z")
    for (i, date) in enumerate(ALL_DATES), s in 1:D     # the first day is `Y_past`: RR is 1.0 or 0.0, z is 0
        rr = i == 1 ? (Y_past[s, 1] ? 1.0 : 0.0) : R[s, i-1]
        println(io, join((date, STAID[s], rr, LAT[s], LON[s], i == 1 ? 0 : z[i-1]), ','))
    end
end
push!(FILES, "data.csv")

# # S1: the margins given the true regimes

margins_S1 = timed("S1 margins") do
    fit_margins_K(R, z, N2T, K; degree=DEGREE_RAIN, maxiters_pooled=1000, maxiters=2000)
end
laws_S1 = rain_distributions(margins_S1.margins, T; a=WET, b=SMALL)
write_json("margins.json", (
    call="fit_margins_K(R, z_true, n2t, 2; degree = 2, maxiters_pooled = 1000, maxiters = 2000)",
    layout="coefficient arrays are K × D × 5 (pooled: 1 × D × 5); `cells` evaluate the laws of the fitted margins at " *
           "(k, s, t); tail_logpdf is the logpdf of the EGPD tail at the excesses r - 1.0",
    settings=(a=WET, b=SMALL, T=T, degree=DEGREE_RAIN, maxiters_pooled=1000, maxiters=2000),
    pooled=coefficients(margins_S1.pooled),
    margins=coefficients(margins_S1.margins),
    cells=evaluate_cells(margins_S1.margins),
))

# # S1b: one EGPD fit

egpd_cell = timed("S1b EGPD") do
    k, s = 1, 1
    idx = [n for n in 1:N if z[n] == k && R[s, n] ≥ WET]
    r, t = R[s, idx], N2T[idx]
    above = r .> SMALL
    y, ty = r[above] .- SMALL, t[above]
    θ0 = [margins_S1.pooled.κ[1, s, :]; margins_S1.pooled.σ[1, s, :]; margins_S1.pooled.ξ[1, s, :]]
    fit = fit_egpd_solution(y, ty, θ0, T; maxiters=10_000)
    @assert fit.sol.u == fit_egpd(y, ty, θ0, T; maxiters=10_000) "fit_egpd differs from its body"
    (; k, s, y, t=ty, θ0, fit)
end
write_json("egpd_cell.json", (
    call="fit_egpd(y, t, theta0, 366; maxiters = 10_000), body of rain_margins.jl:113-125 with NelderMead() and penalty = 0.1",
    layout="cell (k, s); y = excesses r - 1.0 of the wet days of regime k at site s, t their periodic index, " *
           "theta0 = [κ; σ; ξ] of the pooled fit of the site; u, objective, iterations, retcode are those of the solution; " *
           "nll and penalty are the two terms of the objective at u",
    k=egpd_cell.k, s=egpd_cell.s, maxiters=10_000, penalty=0.1, n=length(egpd_cell.y),
    y=egpd_cell.y, t=egpd_cell.t, theta0=egpd_cell.θ0,
    u=egpd_cell.fit.sol.u, objective=egpd_cell.fit.sol.objective, nll=egpd_cell.fit.nll,
    penalty_term=egpd_cell.fit.penalty, iterations=egpd_cell.fit.sol.stats.iterations,
    retcode=string(egpd_cell.fit.sol.retcode),
))

# # S2: the latent field rebuilt from the amounts

Random.seed!(SEED.jitter)
R_latent = spread_small_amounts(R; a=WET, b=SMALL)
X_jit = latent_field(R_latent, Y, z, N2T, pdry, laws_S1)
X_raw = latent_field(R, Y, z, N2T, pdry, laws_S1)
write_json("latent.json", (
    call="spread_small_amounts(R; a = 0.1, b = 1.0) after Random.seed!(7); latent_field(R_latent, Y, z, n2t, pdry, laws_S1) " *
         "and latent_field(R, ...), laws_S1 = rain_distributions of the S1 margins, truth Y, z and pdry",
    layout="D × N arrays; NaN (null) where dry",
    seed=SEED.jitter, R_latent=jarr(R_latent), X_jit=jarr(X_jit), X_raw=jarr(X_raw),
))

# # S3: the pairwise loglikelihood and the covariance fit

threshold = quantile.(Normal(), pdry)
const POINTS = (start=COV_START, truth=[100.0, 0.8, 0.9, 0.7, 0.5, 0.6],
    interior1=[300.0, 1.0, 0.7, 0.4, 0.3, 0.8], interior2=[450.0, 2.5, 0.9, 0.2, 0.6, 1.5])
pairwise(θ) = pairwise_loglikelihood(GneitingMatern(1.0, θ...), X_jit, threshold, H)
pairwise_old(θ) = GaussianField1f782e0.pairwise_loglikelihood(GaussianField1f782e0.GneitingMatern(1.0, θ...), X_jit, threshold, H)
pairs_u0, pairs_u = _near_pairs(H, 2maximum(H) / 3)
loglik_points = map(pairwise, POINTS)
bit_identical_points = map(θ -> pairwise(θ) == pairwise_old(θ), POINTS)
all(bit_identical_points) || @warn "the active-pair gaussian_field.jl differs from 1f782e0's on pairwise_loglikelihood" bit_identical_points

fit_short = timed("S3 cov short") do
    fit_covariance(X_jit[:, 1:365], threshold[:, 1:365], H, COV_START; lower=COV_LOWER, upper=COV_UPPER, maxiters=100)
end
fit_short_old = timed("S3 cov old") do
    GaussianField1f782e0.fit_covariance(X_jit[:, 1:365], threshold[:, 1:365], H, COV_START;
        lower=COV_LOWER, upper=COV_UPPER, maxiters=100)
end
bit_identical_fit = covariance_vector(fit_short) == [fit_short_old.c, fit_short_old.a, fit_short_old.α, fit_short_old.β, fit_short_old.δ, fit_short_old.ν]
bit_identical_fit || @warn "the active-pair gaussian_field.jl differs from 1f782e0's on fit_covariance"
fit_full = timed("S3 cov full") do
    fit_covariance(X_jit, threshold, H, COV_START; lower=COV_LOWER, upper=COV_UPPER, maxiters=100)
end
write_json("covariance.json", (
    call="pairwise_loglikelihood(GneitingMatern(1.0, θ...), X_jit, quantile.(Normal(), pdry), h) with maxdist = 2maximum(h)/3, " *
         "maxlag = 10; fit_covariance(X, threshold, h, COV_START; lower = COV_LOWER, upper = COV_UPPER, maxiters = 100)",
    layout="parameters are [c, a, α, β, δ, ν] with σ² = 1; short = days 1:365, full = all days, both on X_jit " *
           "(latent.json); nchunks = 16 (4 threads, chunks of cld(N, 4 nthreads))",
    nthreads=Threads.nthreads(),
    npairs_u0=length(pairs_u0), npairs_u=length(pairs_u), maxdist=2maximum(H) / 3,
    points=map(θ -> collect(θ), POINTS), loglikelihood=loglik_points,
    bit_identical_to_1f782e0=(points=bit_identical_points, short_fit=bit_identical_fit),
    start=COV_START, lower=COV_LOWER, upper=COV_UPPER, maxiters=100,
    short=(theta=covariance_vector(fit_short), loglikelihood=pairwise_loglikelihood(fit_short, X_jit[:, 1:365], threshold[:, 1:365], H)),
    full=(theta=covariance_vector(fit_full), loglikelihood=pairwise_loglikelihood(fit_full, X_jit, threshold, H)),
))

# # S4: the sampler of the latent field

windows = (w1=1:40, w2=findfirst(==(Date(2004, 2, 10)), DATES):findfirst(==(Date(2004, 3, 20)), DATES))
@assert Date(2004, 2, 29) in DATES[windows.w2]
sampler_runs = [(name="w1_lag10", window=windows.w1, lag=10, seed=SEED.windows[1]),
    (name="w2_lag10", window=windows.w2, lag=10, seed=SEED.windows[2]),
    (name="w1_lag3", window=windows.w1, lag=3, seed=SEED.windows[3])]
sampler = timed("S4 sampler") do
    map(sampler_runs) do run
        w = run.window
        Random.seed!(run.seed)
        X = simulate_latent_field(TRUTH.covariance, H, Y[:, w], pdry[:, w]; lag=run.lag)
        Rw = rain_amounts(X, Y[:, w], z[w], N2T[w], pdry[:, w], laws_truth)
        (; run.name, first=first(w), last=last(w), run.lag, run.seed, X=jarr(X), R=jarr(Rw),
            all_dry=findall(n -> !any(Y[:, w][:, n]), 1:length(w)), all_wet=findall(n -> all(Y[:, w][:, n]), 1:length(w)),
            n2t=N2T[w])
    end
end
write_json("sampler.json", (
    call="simulate_latent_field(truth covariance, h, Y[:, w], pdry[:, w]; lag) after Random.seed!(seed); " *
         "rain_amounts(X, Y[:, w], z[w], n2t[w], pdry[:, w], truth laws)",
    layout="w = first:last indexes the N data days (1-based); all_dry and all_wet are day indexes within the window; " *
           "R is not rounded; truth in meta.json",
    runs=sampler,
))

# # S5: the dry probability

write_json("pdry.json", (
    call="dry_probability(ARPeriodicHMMSpatial(truth), z, Y, Y_past, n2t); B of the evaluated truth",
    layout="pdry is D × N; B is K × T × D × 2 (the last index is 1 + previous day wet)",
    pdry=jarr(pdry), B=jarr(hmm_truth_evaluated.B),
))

# # S6: the occurrence HMM and its spatial extension

const R0_STAGE = 100.0
const MAXITER_SPATIAL = 20
occ = timed("S6 occurrences") do
    fit_occurrences_K(Y, Y_past, N2T, H, K; R0=R0_STAGE, maxiter=MAXITER_SPATIAL, seeds=SEED)
end
Random.seed!(SEED.viterbi)
z_hat = timed("S6 viterbi") do
    viterbi(occ.spatial, Y, Y_past; n2t=N2T)
end
agreement_truth = max(count(z_hat .== z), count(z_hat .== 3 .- z)) / N
spatial_hmm = ARPeriodicHMMSpatial(occ.spatial)

# Supplement, not a step of the plan: with `tdist = 0.3` the range M-step has no pair of sites to fit (see `layout`),
# so the same spatial EM is repeated with `tdist = 0.6`, which keeps the 9 pairs at most 83.8 km apart.
const TDIST_SUPPLEMENT = 0.6
occ06 = timed("S6b tdist 0.6") do
    spatial, history = fit_spatial_K(occ.start, Y, Y_past, N2T; maxiter=MAXITER_SPATIAL, tdist=TDIST_SUPPLEMENT,
        seed=SEED.spatial)
    Random.seed!(SEED.viterbi)
    (; spatial, history, z=viterbi(spatial, Y, Y_past; n2t=N2T))
end
spatial_hmm06 = ARPeriodicHMMSpatial(occ06.spatial)
off_diagonal = filter(>(0), vec(H))
write_json("hmm.json", (
    call="fit_occurrences_K(Y, Y_past, n2t, h, 2; R0 = 100.0, maxiter = 20): fit_mle_all_slices, fit_θ!, the independent fit, " *
         "the spatial start and the spatial EM; viterbi(spatial, Y, Y_past; n2t)",
    layout="A: K × (K-1) × 3, B: K × D × 2 × 3 (the third index is 1 + previous day wet), R: K × 3 (coefficients); " *
           "viterbi is the path of N regimes; the spatial fit depends on the thread count (4). " *
           "With tdist = 0.3 the pairs of the range M-step are those closer than 0.3 max(h), " *
           "and no two sites are that close, so R stays at its start in `spatial`. " *
           "`spatial_tdist06` and `viterbi_tdist06` repeat the spatial EM from the same start and seed with tdist = 0.6 " *
           "(not a step of the plan)",
    seeds=(slices=SEED.slices, spatial=SEED.spatial, viterbi=SEED.viterbi),
    settings=(K=K, R0=R0_STAGE, maxiter=MAXITER_SPATIAL, tol=1e-3, maxiters_R=100, tdist=TDIST, QMC_m=QMC_M,
        solver=SOLVER_HMM, independent_maxiter=10_000, nthreads=Threads.nthreads(),
        tdist_supplement=TDIST_SUPPLEMENT, pair_distance_tdist03=0.3 * maximum(H),
        pair_distance_tdist06=TDIST_SUPPLEMENT * maximum(H), smallest_distance=minimum(off_diagonal)),
    slices_start=(a=jarr(occ.start_coefficients.a), A=jarr(occ.start_coefficients.A), B=jarr(occ.start_coefficients.B)),
    independent=merge((A=jarr(parameters(occ.independent).A), B=jarr(parameters(occ.independent).B)),
        history_summary(occ.independent_history)),
    spatial_start=(a=jarr(ARPeriodicHMMSpatial(occ.start).a), A=jarr(parameters(occ.start).A),
        B=jarr(parameters(occ.start).B), R=jarr(parameters(occ.start).R)),
    spatial=merge((a=jarr(spatial_hmm.a), A=jarr(parameters(occ.spatial).A), B=jarr(parameters(occ.spatial).B),
        R=jarr(parameters(occ.spatial).R)), history_summary(occ.history)),
    viterbi=jarr(z_hat),
    agreement_with_truth=agreement_truth,
    spatial_tdist06=merge((a=jarr(spatial_hmm06.a), A=jarr(parameters(occ06.spatial).A),
            B=jarr(parameters(occ06.spatial).B), R=jarr(parameters(occ06.spatial).R)), history_summary(occ06.history)),
    viterbi_tdist06=jarr(occ06.z),
    agreement_with_truth_tdist06=max(count(occ06.z .== z), count(occ06.z .== 3 .- z)) / N,
))

# # S7: margins, dry probability and latent covariance given the spatial HMM and its Viterbi path

margins_S7 = timed("S7 margins") do
    fit_margins_K(R, z_hat, N2T, K; degree=DEGREE_RAIN, maxiters_pooled=1000, maxiters=2000)
end
pdry_hat = dry_probability(spatial_hmm, z_hat, Y, Y_past, N2T)
window = 1:365
Random.seed!(SEED.jitter)
R_latent_hat = spread_small_amounts(R[:, window]; a=WET, b=SMALL)
laws_hat = rain_distributions(margins_S7.margins, T; a=WET, b=SMALL)
X_hat = latent_field(R_latent_hat, Y[:, window], z_hat[window], N2T[window], pdry_hat[:, window], laws_hat)
cov_hat = timed("S7 cov") do
    fit_latent_covariance(R_latent_hat, Y[:, window], z_hat[window], N2T[window], pdry_hat[:, window],
        margins_S7.margins, H; maxiters=100)
end
write_json("pipeline.json", (
    call="fit_margins_K(R, z_hat, ...) on all days; dry_probability(ARPeriodicHMMSpatial(spatial), z_hat, ...); " *
         "Random.seed!(7); spread_small_amounts(R[:, 1:365]); latent_field; fit_latent_covariance(...; maxiters = 100) on days 1:365",
    layout="z_hat is the Viterbi path of hmm.json; pdry_hat is D × N; the margins use all N days, the latent field " *
           "and the covariance the first 365 days",
    seed=SEED.jitter, window=[first(window), last(window)],
    pooled=coefficients(margins_S7.pooled), margins=coefficients(margins_S7.margins),
    cells=evaluate_cells(margins_S7.margins),
    pdry_hat=jarr(pdry_hat), R_latent=jarr(R_latent_hat), X_hat=jarr(X_hat),
    covariance=(theta=covariance_vector(cov_hat),
        loglikelihood=pairwise_loglikelihood(cov_hat, X_hat, quantile.(Normal(), pdry_hat[:, window]), H)),
))

# # Metadata and checksums

manifest = TOML.parsefile(joinpath(DP, "Manifest.toml"))
entry(name) = only(manifest["deps"][name])
string(VERSION) == manifest["julia_version"] ||
    @warn "Julia $VERSION, the Manifest was resolved with $(manifest["julia_version"]): the fixtures may differ"
swg = entry("StochasticWeatherGenerators")
write_json("meta.json", (
    script="test/reference/codepaper/make_codepaper.jl",
    julia_version=string(VERSION), nthreads=Threads.nthreads(),
    StochasticWeatherGenerators=(version=swg["version"], commit=swg["repo-rev"], tree=swg["git-tree-sha1"]),
    packages=NamedTuple(Symbol(p) => entry(p)["version"] for p in ["SmoothPeriodicStatsModels", "Distributions", "Optim",
        "OptimizationOptimJL", "Optimization", "LineSearches", "TruncatedMVN", "NonlinearSolve", "BesselK",
        "SpecialFunctions", "MvNormalCDF", "SimpleNonlinearSolve", "JSON"]),
    snapshot=NamedTuple(Symbol(f) => bytes2hex(open(sha256, joinpath(DP, f)))
                        for f in sort(filter(f -> endswith(f, ".jl") || endswith(f, ".toml"), readdir(DP)))),
    settings=(K=K, D=D, T=T, memory=ORDER, degree_hmm=DEGREE_HMM, degree_rain=DEGREE_RAIN, N=N,
        dates=[first(ALL_DATES), first(DATES), last(DATES)], t="dayofyear_Leap(date)",
        Y_past="the first date (2001-01-01), D × 1", STAID=STAID, a=WET, b=SMALL, lag=LAG,
        cov_start=COV_START, cov_lower=COV_LOWER, cov_upper=COV_UPPER, QMC_m=QMC_M, tdist=TDIST),
    seeds=SEED,
    sites=(LAT=LAT, LON=LON, h=jarr(H), distance="great_circle_distance of ecad_data.jl:25-28, km"),
    truth=(a=TRUTH.a, q=jarr(TRUTH.q), thetaA=jarr(TRUTH.θᴬ), thetaB=jarr(TRUTH.θᴮ), thetaR=jarr(TRUTH.θᴿ),
        margins=coefficients(TRUTH.margins), covariance=[1.0; covariance_vector(TRUTH.covariance)],
        covariance_layout="GneitingMatern(σ², c, a, α, β, δ, ν)"),
    data=(file="data.csv", layout="DATE, STAID, RR, LAT, LON, z; the first date is the Y_past day: RR is 1.0 (wet) or 0.0, z is 0",
        wet_frequency=sum(Y) / length(Y), regime_frequency=[count(==(k), z) / N for k in 1:K]),
))
sort!(FILES)
write_json("checksums.json", NamedTuple(Symbol(f) => bytes2hex(open(sha256, joinpath(OUT, f))) for f in FILES))
println("wrote ", length(FILES) + 1, " files to ", OUT, "; total ", round(sum(last, step_times); digits=1), " s in the steps")
