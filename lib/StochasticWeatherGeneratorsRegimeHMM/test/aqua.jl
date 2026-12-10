@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsRegimeHMM; ambiguities = false, persistent_tasks = false)
end
