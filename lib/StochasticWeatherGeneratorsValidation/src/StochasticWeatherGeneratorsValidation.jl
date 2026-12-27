"""
    StochasticWeatherGeneratorsValidation

Statistics of daily weather data and of its simulations, and scores that compare them.
"""
module StochasticWeatherGeneratorsValidation

using Dates: Dates, year, month
using Statistics: mean, median, std, quantile, cor
using StatsBase: autocor, corspearman
import StochasticWeatherGeneratorsCore as SWGC
using StochasticWeatherGeneratorsCore: WeatherData, WeatherSimulation, NoLeap365, Day360, dates, stations, distances,
    members, member, pmf_spell

export wet_probability, mean_wet_amount, monthly_total_quantile, monthly_total_std, monthly_mean, monthly_std
export mean_spell, spell_distribution, station_quantile
export pair_probability, amount_correlation, correlation_by_distance, region_share_pmf, region_share_autocor
export compare, crps, energy_score, variogram_score, split_years

include("statistics.jl")
include("scores.jl")
include("compare.jl")

end
