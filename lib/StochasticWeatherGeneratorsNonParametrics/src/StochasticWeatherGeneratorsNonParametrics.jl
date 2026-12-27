"""
Non-parametric weather generators for StochasticWeatherGenerators.jl.
"""
module StochasticWeatherGeneratorsNonParametrics

using Dates
using NearestNeighbors: KDTree, inrange, knn
using Random
using Statistics
using StochasticWeatherGeneratorsCore
import StochasticWeatherGeneratorsCore as SWGC

export KNNResampler, KNNFit

include("knn.jl")

function __init__()
    SWGC.register_type(KNNResampler)
    SWGC.register_type(KNNFit)
    SWGC.register_type(KNNModel)
end

end
