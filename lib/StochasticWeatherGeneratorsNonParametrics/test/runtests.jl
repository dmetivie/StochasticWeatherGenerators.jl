using StochasticWeatherGeneratorsNonParametrics
using StochasticWeatherGeneratorsCore
using Test, Dates, Random, Statistics
import Aqua
import StochasticWeatherGeneratorsNonParametrics as NP
import StochasticWeatherGeneratorsCore as SWGC

include("helpers.jl")

@testset "StochasticWeatherGeneratorsNonParametrics" begin
    include("knn.jl")
    include("aqua.jl")
end
