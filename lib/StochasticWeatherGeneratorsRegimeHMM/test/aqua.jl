@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsRegimeHMM; ambiguities = false)
end
