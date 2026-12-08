 # # Fit of the rain generator to the ECA&D stations
#
#     julia --project=. --threads=auto fit_real_data.jl    # writes results/real_data_fit.jld2
#
# `fit_rain_generator` fits, in turn:
# 1. the spatial HMM of the occurrences, started from the HMM with independent sites, and its
#    Viterbi path ẑ;
# 2. the rain margins given ẑ, started from a fit with the states pooled;
# 3. the covariance of the latent Gaussian field, rebuilt from the amounts with the HMM, ẑ and the
#    margins.
# `simulation_study.jl` runs the same function on data simulated from the fitted model.
# Rain probabilities are the logistic of their polynomials, as in SmoothPeriodicStatsModels v4.

using Pkg
Pkg.activate(@__DIR__)

using SmoothPeriodicStatsModels
using Optimization, SimpleNonlinearSolve   # load the fitting routines of SmoothPeriodicStatsModels
using OptimizationOptimJL, LineSearches
using StochasticWeatherGenerators: dayofyear_Leap
using Distributions, LogExpFunctions, Random, Dates
using DelimitedFiles, JLD2

include("ecad_data.jl")
include("rain_margins.jl")
include("gaussian_field.jl")

# ## Settings

const ECAD = joinpath(@__DIR__, "..", "..", "00data", "ECA_blended_custom")   # the ECA&D files
const OUTPUT = joinpath(@__DIR__, "results")
isdir(OUTPUT) || mkpath(OUTPUT)

const K = 4                              # hidden states
const T = 366                            # period, the days of a leap year
const DATES = Date(1973):Day(1):Date(2023, 12, 31)
# occurrences
const ORDER = 1                          # days of local memory
const DEGREE_HMM = 1                     # trigonometric degree of the HMM coefficients
const R0 = 500.0                         # starting spatial range, km
const TDIST = 0.3                        # the range M-step uses pairs closer than TDIST × the largest distance
const QMC_M = 30                         # quasi-Monte-Carlo points per site in the spatial likelihood
const STARTS = 5                         # random starts of the HMM with independent sites; the best starts the spatial HMM
const MAXITER_SPATIAL = 20              # EM iterations of the spatial HMM
const SOLVER = LBFGS(linesearch=LineSearches.BackTracking())   # optimizer of the M-steps
# amounts
const DEGREE_RAIN = 2                    # trigonometric degree of the margins
const WET = 0.1                          # smallest wet-day amount, mm
const SMALL = 1.0                        # amounts in [WET, SMALL] are uniform, those above SMALL + EGPD
const SHRINKAGE = 0.0                    # weight of ‖θ - θ pooled‖² in the margins of each state; 0, the paper's fit
const SHRINKAGE_ξ = 0.0                  # more on the seasonal harmonics of ξ; 1 and 10 tame the tails (CHANGES.md 3.2)
# latent field
const LAG = 10                           # days each simulated day is conditioned on
const COV_START = [280.0, 2 / 3, 1.0, 0.5, 0.1, 0.5]   # c, a, α, β, δ, ν
const COV_LOWER = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1]
const COV_UPPER = [1000.0, 10.0, 1.0, 1.0, 10.0, 10.0]

"""
    dry_probability(hmm::ARPeriodicHMMSpatial, z, Y, Y_past, n2t) -> Matrix

Probability that site `s` is dry on day `n`, in state `z[n]` and given its previous day.
"""
function dry_probability(hmm::ARPeriodicHMMSpatial, z, Y, Y_past, n2t)
    @assert size(hmm.B, 4) == 2 "written for one day of memory"
    previous = [Y_past[:, end] Y[:, 1:(end-1)]]
    return [1 - hmm.B[z[n], n2t[n], s, previous[s, n]+1] for s in axes(Y, 1), n in axes(Y, 2)]
end

"""
    fit_independent(Y, Y_past, n2t) -> (hmm, history)

The best of `STARTS` HMMs with independent sites fitted to the occurrences `Y`, each from a random start.
"""
function fit_independent(Y, Y_past, n2t)
    function random_start_fit()
        slices = fit_mle_all_slices(randARPeriodicHMM(K, T, size(Y, 1), ORDER; ξ=[1; zeros(K - 1)], ref_station=1),
            Y, Y_past; n2t, robust=true, rand_ini=true, Dirichlet_α=0.8, n_random_ini=1, Yₜ_extanted=[-12, -7, 0, 6, 13])
        θᴬ, θᴮ = fit_θ!(slices, DEGREE_HMM; verbose=false)   # a starting point: no warning when its least squares stop unconverged
        return fit_mle(SmoothARPeriodicHMM(slices.a, θᴬ, θᴮ, T), Y, Y_past;
            n2t, solver=SOLVER, ensemble=EnsembleThreads(), maxiter=10_000, tol=1e-3, robust=true)
    end
    fits = @time "independent HMMs" [random_start_fit() for _ in 1:STARTS]
    println("independent HMM loglikelihoods: ", [round(loglikelihood(history), digits=2) for (_, history) in fits])
    flush(stdout)
    return argmax(((_, history),) -> loglikelihood(history), fits)
end

"""
    fit_occurrences(Y, Y_past, n2t, distances) -> (hmm, history)

The spatial HMM fitted to the occurrences `Y`, started from the best of `STARTS` HMMs with independent sites.
"""
function fit_occurrences(Y, Y_past, n2t, distances)
    independent, _ = fit_independent(Y, Y_past, n2t)
    θᴿ = [j == 1 ? log(R0) : 0.0 for _ in 1:K, j in 1:(2DEGREE_HMM+1)]
    start = SmoothARPeriodicHMMSpatial(fill(1 / K, K), parameters(independent).A, parameters(independent).B,
        θᴿ, T, distances; QMC_m=QMC_M)
    return @time "spatial HMM" fit_mle(start, Y, Y_past; n2t, solver=SOLVER, ensemble=EnsembleThreads(),
        maxiter=MAXITER_SPATIAL, tol=1e-3, maxiters_R=100, tdist=TDIST)
end

"""
    fit_margins(R, z, n2t) -> NamedTuple

Coefficients `(; p, κ, σ, ξ)` of the rain margins in each state of `z`, started from a fit with
the states pooled and shrunk toward it by `SHRINKAGE` and `SHRINKAGE_ξ`.
"""
function fit_margins(R, z, n2t)
    D, n = size(R, 1), 2DEGREE_RAIN + 1
    # the pooled fit starts from κ = 1, σ = 5 and ξ = 0.8
    flat(η) = [j == 1 ? η : 0.0 for _ in 1:1, _ in 1:D, j in 1:n]
    pooled = fit_rain_margins(R, ones(Int, length(z)), n2t, (κ=flat(0.0), σ=flat(log(5.0)), ξ=flat(logit(0.8)));
        T, a=WET, b=SMALL, maxiters=5000)
    reference = map(θ -> repeat(θ, K), pooled)
    return fit_rain_margins(R, z, n2t, reference[(:κ, :σ, :ξ)]; T, a=WET, b=SMALL, maxiters=10_000,
        reference, shrinkage=SHRINKAGE, ξ_shrinkage=SHRINKAGE_ξ)
end

"""
    fit_latent_covariance(R, Y, z, n2t, pdry, margins, distances) -> GneitingMatern

Covariance of the latent field rebuilt from the amounts `R` with the states `z`, the dry probabilities `pdry` and the `margins`.
"""
function fit_latent_covariance(R, Y, z, n2t, pdry, margins, distances)
    X = latent_field(R, Y, z, n2t, pdry, rain_distributions(margins, T; a=WET, b=SMALL))
    return fit_covariance(X, quantile.(Normal(), pdry), distances, COV_START;
        lower=COV_LOWER, upper=COV_UPPER, maxiters=100)
end

"""
    fit_rain_generator(Y, Y_past, R, n2t, distances; R_latent = R) -> NamedTuple

The rain generator fitted to the occurrences `Y` and amounts `R` (`D × N`) of sites `distances` apart.

Returns the spatial `hmm` and its `history`, its Viterbi path `z`, the `margins` given `z` and the
`covariance` of the latent field. The latent field is rebuilt from `R_latent`: for amounts
rounded to 0.1 mm, `spread_small_amounts(R; a = WET, b = SMALL)`.
"""
function fit_rain_generator(Y, Y_past, R, n2t, distances; R_latent=R)
    hmm, history = fit_occurrences(Y, Y_past, n2t, distances)
    z = viterbi(hmm, Y, Y_past; n2t)
    margins = @time "margins" fit_margins(R, z, n2t)
    pdry = dry_probability(ARPeriodicHMMSpatial(hmm), z, Y, Y_past, n2t)
    covariance = @time "covariance" fit_latent_covariance(R_latent, Y, z, n2t, pdry, margins, distances)
    flush(stdout)
    return (; hmm, history, z, margins, covariance)
end

hmm_coefficients(m) = (A=copy(parameters(m).A), B=copy(parameters(m).B), R=copy(parameters(m).R))
covariance_parameters(m::GneitingMatern) = (; m.c, m.a, m.α, m.β, m.δ, m.ν)

const TRUTH = joinpath(OUTPUT, "real_data_fit.jld2")   # the model fitted to the ECA&D data by fit_real_data.jl, the truth

if isfile(TRUTH)
    println("The real-data fit already exists, skipping.")
else
    println("Fitting the real-data model.")
    Random.seed!(0)
    data = load_ecad_rain(ECAD, DATES; order=ORDER)
    fit = fit_rain_generator(data.Y, data.Y_past, data.R, data.n2t, data.distances;
        R_latent=spread_small_amounts(data.R; a=WET, b=SMALL))
    jldsave(TRUTH; data.STAID, data.dates, data.distances, z_hat=fit.z,
        hmm=hmm_coefficients(fit.hmm), hmm_logtots=fit.history.logtots, hmm_best_iteration=fit.history.best_iteration,
        fit.margins, covariance=covariance_parameters(fit.covariance))
end
