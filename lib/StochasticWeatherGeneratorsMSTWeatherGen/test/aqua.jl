@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsMSTWeatherGen; ambiguities = false, persistent_tasks = false)
end
