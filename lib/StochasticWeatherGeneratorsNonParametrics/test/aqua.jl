@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsNonParametrics; ambiguities = false, persistent_tasks = false)
end
