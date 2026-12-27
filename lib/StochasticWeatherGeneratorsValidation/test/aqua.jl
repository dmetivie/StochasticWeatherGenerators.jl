@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsValidation; ambiguities = false, persistent_tasks = false)
end
