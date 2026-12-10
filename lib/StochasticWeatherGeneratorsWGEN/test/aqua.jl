@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsWGEN; ambiguities = false, persistent_tasks = false)
end
