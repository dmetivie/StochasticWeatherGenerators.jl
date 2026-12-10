@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsSpaceTime; ambiguities = false, persistent_tasks = false)
end
