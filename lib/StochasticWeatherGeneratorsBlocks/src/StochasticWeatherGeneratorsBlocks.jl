"""
    StochasticWeatherGeneratorsBlocks

Blocks and the product engine of the StochasticWeatherGenerators packages: regime sources, rain, AR(1) and
difference blocks, Gaussian multisite dependence, fit, simulation, read-outs and persistence.
"""
module StochasticWeatherGeneratorsBlocks

using Dates
using Distributions
using LinearAlgebra
using Random
using Statistics
using LogExpFunctions: log1pexp, logistic, logit
using NearestCorrelationMatrix: nearest_cor, nearest_cor!
import ADTypes
using StatsBase: corspearman, cov2cor
import StatsAPI
import SmoothPeriodicStatsModels as SPSM
import StochasticWeatherGeneratorsCore as SWGC
using StochasticWeatherGeneratorsCore: WeatherData, dates, variables

export Regimes, NoRegimes, Rain, Occurrence, Mixture, Variable, Temperature, AR1, Difference
export MultisiteGaussian, PairwiseRank, PearsonResiduals, MomentMatching, Monthly, TwoStage
export ProductGenerator, expand, curve
export Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood, CurveTarget, EGPD, Spatial
export NearestSites
export BaumWelch, SpatialEM, Viterbi, OccurrenceFit, MixtureEM, AR1Fit, Independent, Shrink, TailGuard

# block protocol, engine, dependence, reserved slots and test hooks
public AbstractBlock, AbstractPart, outputs, inputs, memory, fit_block, simulate_block!,
    innovations, nparams, FitContext, BlockSimContext, BlockOutput, hard_regimes, weights, observations,
    past_observations, parent_output, noise_for, is_penalized, default_estimator, accepts_estimator, check_estimator, likelihood_objective,
    derived_quantities, fitted_quantity, AbstractProductClass, reports_likelihood, product, with_regimes, FittedBlock, ProductParams, FittedRegimes, FrozenRegimes,
    AbstractDependence, AbstractStructure, Unstructured, AbstractDependenceEstimator, cov!, draw!, fit_dependence,
    GaussianDependenceParams, factor, FactorCache,
    Seasons, season_basis, season_of_index, marginal, AbstractRegimeEmission, emission_variables,
    pit, register_family, not_available, encode_field, decode_field,
    simulate_noise, simulate_block_noise, pooled_values
# spliced amounts, the amount-dependence protocol and the spatial emission
public SplicedDistribution, SplicedParams, AmountFitData, AmountSimData, fit_amount_dependence,
    simulate_amount_levels!, amount_dependence, check_amount_dependence, needs_pdry, dependence_objective,
    dependence_capabilities, dependence_correlation, dry_probability, fit_solver, bind_loss, encode_solver, Unsaved

include("spsm.jl")
include("season.jl")
include("pooling.jl")
include("reserved.jl")
include("protocol.jl")
include("dependence/types.jl")
include("dependence/pairwise_rank.jl")
include("dependence/pearson.jl")
include("dependence/moment_matching.jl")
include("estimators.jl")
include("regimes/types.jl")
include("regimes/fit.jl")
include("regimes/simulate.jl")
include("parts/occurrence.jl")
include("parts/occurrence_monthly.jl")
include("parts/mixture.jl")
include("amounts/rain_margins.jl")
include("amounts/seasonal.jl")
include("amounts/spliced.jl")
include("dependence/amount_protocol.jl")
include("amounts/pit.jl")
include("regimes/spatial.jl")
include("blocks/rain.jl")
include("blocks/variable.jl")
include("blocks/difference.jl")
include("product/types.jl")
include("product/resolve.jl")
include("product/algorithm.jl")
include("product/fit.jl")
include("product/simulate.jl")
include("product/readouts.jl")
include("show.jl")
include("persistence.jl")

function __init__()
    _register_types()
end

end
