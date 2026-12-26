"""
    StochasticWeatherGeneratorsCore

Interface of the StochasticWeatherGenerators packages: weather data, calendars, the generator protocol,
ensemble simulation, Tables.jl output and persistence.
"""
module StochasticWeatherGeneratorsCore

using Dates
using Random
using PrecompileTools: @setup_workload, @compile_workload
using Statistics: mean, median
import StatsAPI
import StatsAPI: fit, params, loglikelihood, dof, nobs, aic, aicc, bic
import JSON
import Tables

export WeatherData, WeatherSimulation, FittedGenerator, Leap366, NoLeap365, Day360
export fit, simulate, decode, spec, fitinfo, fitalgorithm, params, loglikelihood, aic, aicc, bic, icl, dof, nobs, Chain
export members, dates, stations, variables, coords, distances, check_complete
export transitions, correlation, regime_model, save_generator, load_generator
export longest_spell, pmf_spell, monthly_agg, VCX3

# class-author (T2) protocol and helpers
public AbstractGenerator, AbstractCalendar, AbstractRegimeSource, AbstractFitAlgorithm, resolve, fit_generator,
    simulate_member!, default_algorithm, resolve_algorithm, stages, LikelihoodTerm, requested_variables,
    declared_kinds, capabilities, CAPABILITY_KEYS, timestep, regime_source, nregimes, component, simulated_variables, FitInfo,
    SimContext, SimBuffer, period, period_index, period_indices, calendar, kinds, sites, stream, RNG_DERIVATION,
    default_window, Haversine, partitions, member, provenance, regimes, nsteps, nburnin, past, given, to_plain,
    from_plain, register_type, default_solver, check_count, check_positive, check_distances

include("validation.jl")
include("calendar.jl")
include("rng.jl")
include("variables.jl")
include("weatherdata.jl")
include("sites.jl")
include("window.jl")
include("interface.jl")
include("algorithm.jl")
include("fitinfo.jl")
include("fitted.jl")
include("likelihood.jl")
include("fit.jl")
include("simcontext.jl")
include("weathersimulation.jl")
include("tables.jl")
include("simulate.jl")
include("persistence.jl")
include("solver.jl")
include("indices.jl")
include("precompile.jl")

function __init__()
    _register_core_types()
end

end
