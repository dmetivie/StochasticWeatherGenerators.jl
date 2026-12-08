@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsMSTWeatherGen; ambiguities = false)
end
