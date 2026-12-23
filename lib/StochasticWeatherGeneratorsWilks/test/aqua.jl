@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsWilks; ambiguities = false, persistent_tasks = false)
end
