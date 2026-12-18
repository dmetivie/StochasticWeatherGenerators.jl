using StochasticWeatherGeneratorsSpaceTime
using StochasticWeatherGeneratorsBlocks
using Test, Dates, Random, Statistics, LinearAlgebra
using Distributions
using SpecialFunctions: erf, gamma
using OptimizationOptimJL: LBFGS, NelderMead
import Aqua, CSV, ForwardDiff, JSON, LineSearches
import Optimization
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
import StochasticWeatherGeneratorsSpaceTime as ST

include("helpers.jl")

@testset "StochasticWeatherGeneratorsSpaceTime" begin
    include("kernels.jl")
    include("gaussian_field.jl")
    include("multivariate.jl")
    include("pairwise.jl")
    include("conditional_field.jl")
    include("seasonal_field.jl")
    include("estimator.jl")
    include("persistence.jl")
    include("pipeline.jl")
    include("edge_cases.jl")
    include("openness.jl")
    include("aqua.jl")
end
