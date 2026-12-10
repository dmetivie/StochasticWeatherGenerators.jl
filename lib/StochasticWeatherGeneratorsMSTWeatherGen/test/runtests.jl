using StochasticWeatherGeneratorsMSTWeatherGen
using Test, Dates, Random, Statistics, LinearAlgebra
using Distributions: Distributions, Bernoulli, Exponential, Gamma, LogNormal, Normal, Poisson, Weibull, cdf, quantile
using OptimizationOptimJL: LBFGS
import Aqua
import Optimization                       # with OptimizationOptimJL, the default solver of the seasonal fits
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
import StochasticWeatherGeneratorsMSTWeatherGen as MST
import StochasticWeatherGeneratorsSpaceTime as ST
using StochasticWeatherGeneratorsSpaceTime: MultivariateGneitingMatern

BLAS.set_num_threads(1)   # the last digits of the simulation factors depend on the BLAS thread count

include("helpers.jl")

@testset "StochasticWeatherGeneratorsMSTWeatherGen" begin
    include("spec.jl")
    include("labels.jl")
    include("transitions.jl")
    include("empirical.jl")
    include("margins.jl")
    include("covariance.jl")
    include("simulate.jl")
    include("fit.jl")
    include("aqua.jl")
end
