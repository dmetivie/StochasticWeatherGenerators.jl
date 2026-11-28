@testset "Aqua" begin
    Aqua.test_all(StochasticWeatherGeneratorsSpaceTime; ambiguities = false)
end
