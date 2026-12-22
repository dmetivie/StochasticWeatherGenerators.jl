"""
    StochasticWeatherGenerators

Stochastic weather generators: weather data, regime models, rain and temperature blocks, simulation and read-outs.

This package re-exports the interface of `StochasticWeatherGeneratorsCore`, the blocks of
`StochasticWeatherGeneratorsBlocks`, the `RegimeHMM` and `WGEN` classes, readers of station data and pretrained regime models.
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
    fit, simulate, decode, spec, fitinfo, params, loglikelihood, aic, aicc, bic, dof, nobs, likelihood_kind,
    members, dates, stations, variables, coords, distances, check_complete,
    transitions, correlation, regime_model, save_generator, load_generator,
    longest_spell, pmf_spell, monthly_agg, VCX3
using StochasticWeatherGeneratorsBlocks: Regimes, NoRegimes, Rain, Occurrence, Mixture, Variable, Temperature, AR1,
    Difference, MultisiteGaussian, PairwiseRank, PearsonResiduals, MomentMatching, Monthly, TwoStage,
    ProductGenerator, expand, curve, Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood,
    CurveTarget, EGPD, Spatial, NearestSites
using StochasticWeatherGeneratorsRegimeHMM: RegimeHMM
using StochasticWeatherGeneratorsWGEN: WGEN
using Distributions: Normal, Gamma, Exponential, Weibull, LogNormal, Uniform

# the `additional_loss` helpers of SmoothPeriodicStatsModels
import SmoothPeriodicStatsModels as SPSM
const HAS_PENALTIES = all(n -> isdefined(SPSM, n), (:RidgePenalty, :DifferencePenalty, :CurvePenalty))
@static if HAS_PENALTIES
    using SmoothPeriodicStatsModels: RidgePenalty, DifferencePenalty, CurvePenalty
end
# the direct fit of the loglikelihood, the `finish` of `Spatial`
const HAS_DIRECT = isdefined(SPSM, :DirectLoglikelihood)
@static if HAS_DIRECT
    using SmoothPeriodicStatsModels: DirectLoglikelihood
end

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
export fit, simulate, decode, spec, fitinfo, params, loglikelihood, aic, aicc, bic, dof, nobs, likelihood_kind
export members, dates, stations, variables, coords, distances, check_complete
export transitions, correlation, regime_model, save_generator, load_generator
export longest_spell, pmf_spell, monthly_agg, VCX3

# ## Blocks
export Regimes, NoRegimes, Rain, Occurrence, Mixture, Variable, Temperature, AR1, Difference
export MultisiteGaussian, PairwiseRank, PearsonResiduals, MomentMatching, Monthly, TwoStage
export ProductGenerator, expand, curve
export Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood, CurveTarget, EGPD, Spatial
export NearestSites

# ## Classes
export RegimeHMM, WGEN

# ## Data
export read_stations, INRAE, ECA, MeteoFrance, pretrained, example_data

# ## Distributions
export Normal, Gamma, Exponential, Weibull, LogNormal, Uniform

# ## Penalties
@static if HAS_PENALTIES
    export RidgePenalty, DifferencePenalty, CurvePenalty
end
@static if HAS_DIRECT
    export DirectLoglikelihood
end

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
