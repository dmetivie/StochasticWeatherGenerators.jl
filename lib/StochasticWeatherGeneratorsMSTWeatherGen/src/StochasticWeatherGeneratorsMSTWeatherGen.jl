"""
    StochasticWeatherGeneratorsMSTWeatherGen

The multivariate space-time weather generator MSTWeatherGen (Obakrim, Benoit, Allard et al., 2025) as a model class of
the StochasticWeatherGenerators packages: given weather-type labels, a latent Gaussian field over the variables and
sites with per-variable margins.
"""
module StochasticWeatherGeneratorsMSTWeatherGen

using Dates
using Distributions: Distributions, Bernoulli, ContinuousUnivariateDistribution, Normal, cdf, quantile
using LinearAlgebra
using LogExpFunctions: log1mexp, log1pexp, logaddexp, logistic, logit
using Random: AbstractRNG
using Statistics: mean
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
import StochasticWeatherGeneratorsSpaceTime as ST
using StochasticWeatherGeneratorsBlocks: Monthly, Seasons, season_basis
using StochasticWeatherGeneratorsSpaceTime: PairwiseCensored, SampledPairs, AllPairs, MultivariateGneitingMatern,
    censored_latent, censored_level

export MSTWeatherGen, Empirical, Parametric, ZeroInflated, Window, Seasons, Monthly, PairwiseCensored, SampledPairs,
    AllPairs

public AbstractMargin, LabelPath, Labels, labels, smooth_parts, WeatherTypes, transition_counts, fit_transitions,
    fitted_regimes, FittedMargin, EmpiricalTables, empirical_tables, ParametricCurves, Standardization, fit_margins,
    fit_margin, fit_standardization, latent_field, from_latent!, from_latent, covariance_settings

include("types.jl")
include("labels.jl")
include("transitions.jl")
include("empirical.jl")
include("standardize.jl")
include("margins.jl")
include("show.jl")

end
