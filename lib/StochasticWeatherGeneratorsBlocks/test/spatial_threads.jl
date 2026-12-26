# Run in a subprocess by spatial_fit.jl: fit the learned spatial regimes on the fixture data and print a digest of the result.
# The digest must not depend on the number of threads.

using StochasticWeatherGeneratorsBlocks
using Test, Dates, Random, Statistics, LinearAlgebra
using Distributions
using StochasticWeatherGeneratorsCore: WeatherData, dates, stations, variables
import CSV, JSON
using Optim, Optimization, OptimizationOptimJL, SimpleNonlinearSolve
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsCore as SWGC

include(joinpath(@__DIR__, "helpers.jl"))

wd = fixture_data().wd
M = [0.0 80 150; 80 0 100; 150 100 0]
regs = Regimes(K = 2, order_by = :none, emission = Spatial(range0 = 100.0, distances = M))
alg = TwoStage(regimes = SpatialEM(init = BaumWelch(init = SPSM.SliceEM([0], 1, 0.8), maxiter = 30, tol = 1e-3, robust = true),
    QMC_m = 5, maxiter = 2, maxiters_R = 20))
g = SWGC.fit(ProductGenerator(regs; RR = Rain(amount = nothing, dependence = nothing)), wd, alg; seed = 1, solver = LBFGS(),
    verbose = false)
R = SWGC.params(g).regimes
c = SPSM.coef(R.hmm)
println("threads=", Threads.nthreads())
println("coef=", hash((vec(Array{Float64}(c.A)), vec(Array{Float64}(c.B)), vec(Array{Float64}(c.R)), R.path, R.history.logtots)))
