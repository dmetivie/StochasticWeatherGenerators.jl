"""
    StochasticWeatherGenerators

Stochastic weather generators: weather data, regime models, rain and temperature blocks, simulation and read-outs.

This package re-exports the interface of `StochasticWeatherGeneratorsCore`, the blocks of
`StochasticWeatherGeneratorsBlocks`, the `RegimeHMM`, `Wilks1998` and `KNNResampler` classes, the statistics and scores of
`StochasticWeatherGeneratorsValidation`, readers of station data and pretrained regime models.
"""
module StochasticWeatherGenerators

using Dates
using LinearAlgebra
using Printf
using CSV, DataFrames, DataFramesMeta
using Impute: Interpolate, impute!
import Downloads
import JSON

# The solver stack: loading it activates the fitting routines of SmoothPeriodicStatsModels and the default solver of Core.
import ForwardDiff, Optimization, OptimizationOptimJL, SimpleNonlinearSolve

import StochasticWeatherGeneratorsBlocks as Blocks

using StochasticWeatherGeneratorsCore: WeatherData, WeatherSimulation, FittedGenerator, Leap366, NoLeap365, Day360,
    fit, simulate, decode, spec, fitinfo, params, loglikelihood, aic, aicc, bic, dof, nobs, icl, fitalgorithm, Chain,
    members, dates, stations, variables, coords, distances, check_complete,
    transitions, correlation, regime_model, save_generator, load_generator,
    longest_spell, pmf_spell, monthly_agg, VCX3
using StochasticWeatherGeneratorsBlocks: Regimes, NoRegimes, Rain, Occurrence, Mixture, Variable, Temperature, AR1,
    Difference, MultisiteGaussian, PairwiseRank, PearsonResiduals, MomentMatching, Monthly, TwoStage,
    ProductGenerator, expand, curve, Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood,
    CurveTarget, EGPD, Spatial, NearestSites, BaumWelch, SpatialEM, Viterbi, OccurrenceFit, MixtureEM, AR1Fit, Independent, Shrink, TailGuard
using StochasticWeatherGeneratorsRegimeHMM: RegimeHMM
using StochasticWeatherGeneratorsWilks: Wilks1998
using StochasticWeatherGeneratorsValidation: wet_probability, mean_wet_amount, monthly_total_quantile,
    monthly_total_std, monthly_mean, monthly_std, mean_spell, spell_distribution, station_quantile, pair_probability,
    amount_correlation, correlation_by_distance, region_share_pmf, region_share_autocor, compare, crps, energy_score,
    variogram_score, split_years
using StochasticWeatherGeneratorsNonParametrics: KNNResampler, KNNFit
using Distributions: Normal, Gamma, Exponential, Weibull, LogNormal, Uniform

# the `additional_loss` helpers of SmoothPeriodicStatsModels, and the direct fit of the loglikelihood
import SmoothPeriodicStatsModels as SPSM
using SmoothPeriodicStatsModels: RidgePenalty, DifferencePenalty, CurvePenalty, DirectLoglikelihood

# Plot functions, defined by the Makie and GeoMakie extensions
include("plot_recipes.jl")

# Data part
include("utilities.jl")
include("data/extracting.jl")
include("data/stations.jl")
include("data/readers.jl")
include("pretrained.jl")
include("example_data.jl")

# ## Core
export WeatherData, WeatherSimulation, FittedGenerator, Leap366, NoLeap365, Day360
export fit, simulate, decode, spec, fitinfo, params, loglikelihood, aic, aicc, bic, dof, nobs, icl, fitalgorithm, Chain
export members, dates, stations, variables, coords, distances, check_complete
export transitions, correlation, regime_model, save_generator, load_generator
export longest_spell, pmf_spell, monthly_agg, VCX3

# ## Blocks
export Regimes, NoRegimes, Rain, Occurrence, Mixture, Variable, Temperature, AR1, Difference
export MultisiteGaussian, PairwiseRank, PearsonResiduals, MomentMatching, Monthly, TwoStage
export ProductGenerator, expand, curve
export Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood, CurveTarget, EGPD, Spatial
export NearestSites
export BaumWelch, SpatialEM, Viterbi, OccurrenceFit, MixtureEM, AR1Fit, Independent, Shrink, TailGuard

# ## Classes
export RegimeHMM, Wilks1998
export KNNResampler, KNNFit

# ## Validation
export wet_probability, mean_wet_amount, monthly_total_quantile, monthly_total_std, monthly_mean, monthly_std
export mean_spell, spell_distribution, station_quantile
export pair_probability, amount_correlation, correlation_by_distance, region_share_pmf, region_share_autocor
export compare, crps, energy_score, variogram_score, split_years

# ## Data
export read_stations, INRAE, ECA, MeteoFrance, pretrained, example_data

# ## Distributions
export Normal, Gamma, Exponential, Weibull, LogNormal, Uniform

# ## Penalties
export RidgePenalty, DifferencePenalty, CurvePenalty, DirectLoglikelihood

# ## Plot
export errorline, errorline!, errorscatter, errorscatter!
export errorlinehist, errorlinehist!, errorscatterhist, errorscatterhist!
export map_with_stations

# the data utilities of version 1, public and not exported
public StationSource, collect_data_ECA, collect_data_ECA!, collect_data_INRAE, clean_data, select_in_range_df,
    isvalid_data_ECA, shortname, dms_to_dd, haversine, LLA, distance_x_to_y, distance_x_to_all_stations,
    onefy, zerofy, vec_triu, my_color, whole_year, dayofyear_Leap

function __init__()
    Base.Experimental.register_error_hint(_plot_error_hint, MethodError)
end

end
