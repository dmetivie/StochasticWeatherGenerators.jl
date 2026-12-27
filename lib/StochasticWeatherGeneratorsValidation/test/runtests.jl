using StochasticWeatherGeneratorsValidation
using StochasticWeatherGeneratorsCore
using StochasticWeatherGeneratorsCore: member
using Test, Dates, Random, Statistics
using StatsBase: autocor, corspearman
import Aqua
import StochasticWeatherGeneratorsCore as SWGC

include("helpers.jl")

@testset "StochasticWeatherGeneratorsValidation" begin
    include("statistics.jl")
    include("scores.jl")
    include("compare.jl")
    include("aqua.jl")
end
