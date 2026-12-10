@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsBlocks; ambiguities = false, persistent_tasks = false)
end
