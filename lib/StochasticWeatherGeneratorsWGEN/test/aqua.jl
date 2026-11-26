@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsWGEN; ambiguities = false)
end
