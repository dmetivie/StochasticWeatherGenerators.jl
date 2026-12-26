using StochasticWeatherGeneratorsBlocks
using Test, Dates, Random, Statistics, LinearAlgebra
using Distributions
using StochasticWeatherGeneratorsCore: WeatherData, dates, stations, variables
import Aqua, CSV, JSON
using Optim, Optimization, OptimizationOptimJL, SimpleNonlinearSolve
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsCore as SWGC

const B = StochasticWeatherGeneratorsBlocks

include("helpers.jl")
include(joinpath(@__DIR__, "openness", "ToyBlocks.jl"))
using .ToyBlocks

@testset "StochasticWeatherGeneratorsBlocks" begin
    include("protocol.jl")
    include("show.jl")
    include("regimes.jl")
    include("rain.jl")
    include("rain_fit.jl")
    include("rain_sim.jl")
    include("variable.jl")
    include("variable_fit.jl")
    include("difference.jl")
    include("difference_fit.jl")
    include("product.jl")
    include("algorithm.jl")
    include("derived_inputs.jl")
    include("engine.jl")
    include("persistence.jl")
    include("persistence_fit.jl")
    include("additional_loss.jl")
    include("edge_cases.jl")
    include("edge_cases_fit.jl")
    include("openness.jl")
    include("monthly.jl")
    include("seasons.jl")
    include("pooling.jl")
    include("pooling_fit.jl")
    include("spliced.jl")
    include("spliced_fit.jl")
    include("spliced_rain.jl")
    include("posterior.jl")
    include("spatial.jl")
    include("spatial_fit.jl")
    include("amount_protocol.jl")
    include("pit.jl")
    include("amounts_persistence.jl")
    include("codepaper_margins.jl")
    include("codepaper_regimes.jl")
    include("aqua.jl")
end
