"""
    StochasticWeatherGeneratorsSpaceTime

Space-time dependence of the rain amounts for `StochasticWeatherGeneratorsBlocks`: a Gneiting-Matern latent Gaussian field
conditioned on the occurrence through the dry probability, fitted by a pairwise censored likelihood; and the multivariate
Gneiting-Matérn covariance of several variables with its pairwise censored likelihood.
"""
module StochasticWeatherGeneratorsSpaceTime

import ADTypes
import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
import ForwardDiff   # the automatic differentiation of `fit_covariance`
using BesselK: adbesselkxv
using Distributions: Normal, cdf, logcdf, quantile
using LinearAlgebra: Symmetric, diag, eigmin
using Optimization: OptimizationFunction, OptimizationProblem, solve, successful_retcode
using Random: Random, AbstractRNG
using SpecialFunctions: erf, gamma, loggamma
using TruncatedMVN: TruncatedMVN, TruncatedMVNormal

export ConditionalField, PairwiseCensored, GneitingMatern, ForwardSampler, GibbsSampler, MultivariateGneitingMatern,
    AllPairs, SampledPairs

public ConditionalFieldParams, covariance, simulate_latent_field, simulate_latent_field_gibbs, latent_field, rain_amounts,
    pairwise_loglikelihood, fit_covariance, default_covariance_solver, norm_cdf_2d_vfast, norm_cdf_2d_genz, nvariables, lag_covariances,
    default_start, default_bounds, site_pairs, item_pairs, censored_latent, censored_level

include("kernels.jl")
include("gaussian_field.jl")
include("multivariate.jl")
include("pairs.jl")
include("pairwise.jl")
include("fit_real_data.jl")
include("conditional_field.jl")
include("show.jl")
include("persistence.jl")

function __init__()
    _register_types()
end

end
