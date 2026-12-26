"""
    StochasticWeatherGeneratorsMSTWeatherGen

The multivariate space-time weather generator MSTWeatherGen (Obakrim, Benoit and Allard, 2025) as a model class of
the StochasticWeatherGenerators packages: given weather-type labels, a latent Gaussian field over the variables and
sites with per-variable margins.
"""
module StochasticWeatherGeneratorsMSTWeatherGen

import ADTypes
using Dates
using Distributions: Distributions, Bernoulli, ContinuousUnivariateDistribution, Normal, cdf, quantile
using LinearAlgebra
using LogExpFunctions: log1mexp, log1pexp, logaddexp, logistic, logit
using Optimization: OptimizationFunction, OptimizationProblem, solve, successful_retcode
using Random: Random, AbstractRNG
using SpecialFunctions: erf
using Statistics: mean
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
import StochasticWeatherGeneratorsSpaceTime as ST
using SmoothPeriodicStatsModels: parameters
using StochasticWeatherGeneratorsBlocks: Monthly, NearestSites, Seasons, Shrink, marginal, season_basis
using StochasticWeatherGeneratorsSpaceTime: PairwiseCensored, SampledPairs, AllPairs, MultivariateGneitingMatern,
    censored_latent, censored_level, covariance

export MSTWeatherGen, MSTFit, Empirical, Parametric, ZeroInflated, Window, Seasons, Monthly, NearestSites, Shrink, PairwiseCensored,
    SampledPairs, AllPairs

public AbstractMargin, LabelPath, Labels, labels, smooth_parts, WeatherTypes, transition_counts, fit_transitions,
    fitted_regimes, FittedMargin, EmpiricalTables, empirical_tables, ParametricCurves, Standardization, fit_margins,
    fit_margin, fit_standardization, latent_field, from_latent!, from_latent, covariance_settings, covariance_spec,
    CovarianceFit, fit_covariance, parameters_at, structure, LatentFactors, latent_factors, visited_labels,
    simulate_latent!, transport_map, factor_bytes, MSTParams, MarginLaw, covariance, marginal, parameters

include("types.jl")
include("labels.jl")
include("transitions.jl")
include("empirical.jl")
include("standardize.jl")
include("margins.jl")
include("covariance_fit.jl")
include("simulate.jl")
include("fit.jl")
include("persistence.jl")
include("show.jl")

__init__() = _register_types()

end
