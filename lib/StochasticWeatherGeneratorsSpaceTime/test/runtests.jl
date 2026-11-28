using StochasticWeatherGeneratorsSpaceTime
using StochasticWeatherGeneratorsBlocks
using Test, Dates, Random, Statistics, LinearAlgebra
using Distributions
using SpecialFunctions: gamma
using OptimizationOptimJL: LBFGS, NelderMead
import Aqua, CSV, ForwardDiff, JSON
import Optimization
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
import StochasticWeatherGeneratorsSpaceTime as ST

include("helpers.jl")

@testset "StochasticWeatherGeneratorsSpaceTime" begin
    include("kernels.jl")
    include("gaussian_field.jl")
    include("conditional_field.jl")
    include("edge_cases.jl")
    include("aqua.jl")
end
