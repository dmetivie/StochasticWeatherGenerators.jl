module StochasticWeatherGeneratorsSpaceTimeOptimizationOptimJLExt

using StochasticWeatherGeneratorsSpaceTime: StochasticWeatherGeneratorsSpaceTime, OptimJLBackend
using OptimizationOptimJL: LBFGS, Optim

StochasticWeatherGeneratorsSpaceTime._default_covariance_solver(::OptimJLBackend) =
    LBFGS(linesearch = Optim.LineSearches.BackTracking())

end
