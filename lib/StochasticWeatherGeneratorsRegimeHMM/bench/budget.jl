# Wall time and peak memory of the budget target (decision D35): 37 synthetic stations, frozen K = 4,
# 50 years x 300 members written to a sink on 4 threads, in at most 15 minutes and 3 GB.
#
#   julia --project=lib/StochasticWeatherGeneratorsRegimeHMM/test -t 4 lib/StochasticWeatherGeneratorsRegimeHMM/bench/budget.jl
#
# BUDGET_NSIM and BUDGET_YEARS (default 300 and 50) shrink the run for a check. Not run in CI.

using StochasticWeatherGeneratorsRegimeHMM, StochasticWeatherGeneratorsBlocks, StochasticWeatherGeneratorsCore
using Dates, Random, Statistics, CSV
using Optim, Optimization, OptimizationOptimJL, SimpleNonlinearSolve
import SmoothPeriodicStatsModels as SPSM

const D, K = 37, 4
const NSIM = parse(Int, get(ENV, "BUDGET_NSIM", "300"))
const NYEARS = parse(Int, get(ENV, "BUDGET_YEARS", "50"))
const FIX = normpath(joinpath(@__DIR__, "..", "..", "..", "test", "reference", "fixtures"))

# 37 stations made from the 3 fixture stations: shifted temperatures, rescaled amounts, wet days flipped at random
function synthetic_data(; ndays = 1096)
    rng = Xoshiro(1)
    base = WeatherData(CSV.File(joinpath(FIX, "data.csv")); variables = [:RR, :TX, :TN, :QQ, :ETPP], verbose = false)
    dts = dates(base)[1:ndays]
    M(v) = Float64.(base[v][:, 1:ndays])
    RR0, TX0, TN0, QQ0, ET0 = M(:RR), M(:TX), M(:TN), M(:QQ), M(:ETPP)
    RR, TX, TN, QQ, ET = (zeros(D, ndays) for _ in 1:5)
    for j in 1:D
        b = mod1(j, 3)
        wet = RR0[b, :] .> 0
        wet2 = xor.(wet, rand(rng, ndays) .< 0.1)
        amount = ifelse.(wet, RR0[b, :] .* exp.(0.3 .* randn(rng, ndays)), -5 .* log.(rand(rng, ndays)))
        RR[j, :] = ifelse.(wet2, max.(amount, 0.01), 0.0)
        TX[j, :] = TX0[b, :] .+ randn(rng) .+ 0.5 .* randn(rng, ndays)
        TN[j, :] = TX[j, :] .- (TX0[b, :] .- TN0[b, :]) .* exp.(0.1 .* randn(rng, ndays))
        QQ[j, :] = max.(QQ0[b, :] .* exp.(0.1 .* randn(rng, ndays)), 0.1)
        ET[j, :] = max.(ET0[b, :] .+ 0.05 .* randn(rng, ndays), 0.0)
    end
    return WeatherData((RR = RR, TX = TX, TN = TN, QQ = QQ, ETPP = ET), dts; stations = collect(1:D))
end

# a persistent regime path and the frozen regimes it defines
function frozen_regimes(dts)
    rng = Xoshiro(2)
    z = ones(Int, length(dts))
    for n in 2:length(dts)
        z[n] = rand(rng) < 0.9 ? z[n-1] : rand(rng, setdiff(1:K, z[n-1]))
    end
    hmm = SPSM.SmoothARPeriodicHMM(K, D, 366; memory = 1, season = (A = 1, B = 1))
    return Regimes(hmm, (DATE = collect(dts), z = z); stations = string.(1:D))
end

gb(x) = round(x / 2^30; digits = 2)
say(x) = (println(x); flush(stdout))

wd = synthetic_data()
dts = dates(wd)
spec = RegimeHMM(regimes = frozen_regimes(dts), RR = Rain(occurrence = Occurrence(from = :data)))
say("fit: $D stations, K = $K, $(length(dts)) days, $(Threads.nthreads()) threads")
t_fit = @elapsed g = fit(wd, spec; solver = LBFGS(), seed = 1, verbose = false)
say("  fit took $(round(t_fit; digits = 1)) s, peak memory so far $(gb(Sys.maxrss())) GB")

rows, checksum = Ref(0), Ref(0.0)
sink(p) = (rows[] += length(p.member); checksum[] += sum(p.RR))
years = 2031:(2031 + NYEARS - 1)
say("simulate: $(first(years))-$(last(years)), nsim = $NSIM, sink, threads = true")
GC.gc()
t_sim = @elapsed simulate(g, years; nsim = NSIM, seed = 50000, past = last(dts), sink)
say("  simulate took $(round(t_sim / 60; digits = 2)) min ($(round(t_sim; digits = 1)) s)")
say("  rows written: $(rows[]), total rain $(round(checksum[]; sigdigits = 6))")
say("  peak memory $(gb(Sys.maxrss())) GB")
say("budget (D35): at most 15 min and 3 GB: " * (t_sim <= 15 * 60 && Sys.maxrss() <= 3 * 2^30 ? "met" : "NOT met"))
