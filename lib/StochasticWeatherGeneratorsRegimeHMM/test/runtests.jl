using StochasticWeatherGeneratorsRegimeHMM
using StochasticWeatherGeneratorsBlocks
using StochasticWeatherGeneratorsCore
using Test, Dates, Random, Statistics, LinearAlgebra
using Distributions
import Aqua, CSV, JSON
import Optimization, OptimizationOptimJL      # the default solver of `fit`
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsBlocks as B
import StochasticWeatherGeneratorsCore as SWGC

include("helpers.jl")

@testset "StochasticWeatherGeneratorsRegimeHMM" begin
    include("preset.jl")
    include("aqua.jl")
end
