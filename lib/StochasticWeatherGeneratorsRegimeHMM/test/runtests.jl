using StochasticWeatherGeneratorsRegimeHMM
using StochasticWeatherGeneratorsBlocks
using StochasticWeatherGeneratorsCore
using Test, Dates, Random, Statistics, LinearAlgebra
using Distributions
using Optim
import Aqua, CSV, JSON
import Optimization, OptimizationOptimJL      # the default solver of `fit`
import SimpleNonlinearSolve                   # the initialisation of learned regimes
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsBlocks as B
import StochasticWeatherGeneratorsCore as SWGC

include("helpers.jl")

@testset "StochasticWeatherGeneratorsRegimeHMM" begin
    include("preset.jl")
    include("equivalence_L1.jl")
    include("equivalence_L2.jl")
    include("equivalence_L3.jl")
    include("selection.jl")
    include("tiers.jl")
    include("aqua.jl")
end
