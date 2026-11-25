@testset "default solver" begin
    ext = :StochasticWeatherGeneratorsCoreOptimizationOptimJLExt
    # this file must run before anything loads OptimizationOptimJL
    @test Base.get_extension(SWGC, ext) === nothing
    @test_throws "load OptimizationOptimJL (`using OptimizationOptimJL`)" SWGC.default_solver()
    @eval using OptimizationOptimJL
    @test Base.get_extension(SWGC, ext) !== nothing
    @test Base.invokelatest(SWGC.default_solver) isa @eval(OptimizationOptimJL.LBFGS)
end
