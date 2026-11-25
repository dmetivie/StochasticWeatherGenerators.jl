# module in which printed specs are evaluated: umbrella-like names only, plus SPSM helpers
@eval module ShowEval
using StochasticWeatherGeneratorsBlocks, Distributions
using StochasticWeatherGeneratorsBlocks: Unstructured, Viterbi, BIC, BaumWelch
import SmoothPeriodicStatsModels
const SliceEM = SmoothPeriodicStatsModels.SliceEM
@static if isdefined(SmoothPeriodicStatsModels, :RidgePenalty)
    using SmoothPeriodicStatsModels: RidgePenalty, DifferencePenalty, CurvePenalty
end
end

roundtrip(x) = Core.eval(ShowEval, Meta.parse(repr(x)))

@testset "show and ==" begin
    specs = spec_examples()
    @testset "round trip: $(repr(s))" for s in specs
        @test roundtrip(s) == s
        @test hash(roundtrip(s)) == hash(s)
    end

    @testset "printed forms" begin
        @test repr(Rain()) == "Rain()"
        @test repr(Rain(amount = nothing, copula = nothing)) == "Rain(amount = nothing, copula = nothing)"
        @test repr(Occurrence(memory = 2, season = Monthly())) == "Occurrence(memory = 2, season = Monthly())"
        @test repr(Temperature()) == "Temperature()"
        @test repr(Temperature(season = 2)) == "Temperature(season = 2)"
        @test repr(Variable(Normal; clip = 0.0)) == "Variable(Normal; clip = 0.0)"
        @test repr(Difference(:TX)) == "Difference(:TX)"
        @test repr(Difference(:TX; season = 2)) == "Difference(:TX; season = 2)"
        @test repr(Mixture(Exponential, 2)) == "Mixture(Exponential, 2)"
        @test repr(Mixture(Exponential, Gamma; season = 2)) == "Mixture(Exponential, Gamma; season = 2)"
        @test repr(MultisiteGaussian(by = :month, independent = (4,))) == "MultisiteGaussian(by = :month, independent = (4,))"
        @test repr(MomentMatching(nsim = 100)) == "MomentMatching(nsim = 100)"
        @test repr(Regimes()) == "Regimes()"
        @test repr(Regimes(K = 2:6)) == "Regimes(K = 2:6)"
        @test repr(NoRegimes()) == "NoRegimes()" && repr(Monthly()) == "Monthly()" && repr(AR1()) == "AR1()"
        @test repr(ProductGenerator(NoRegimes(); RR = Rain(), TX = Temperature())) ==
              "ProductGenerator(NoRegimes(); RR = Rain(), TX = Temperature())"
        @test repr(Regimes(init = SPSM.SliceEM([0], 2, 0.5))) == "Regimes(init = SliceEM([0], 2, 0.5))"
        @test repr(B.FactorCache([ones(2, 2)])) isa String
        hmm = SPSM.SmoothARPeriodicHMM(2, 3, 366; memory = 1, season = (A = 1, B = 1))
        @test occursin("SmoothARPeriodicHMM(K = 2)", repr(Regimes(K = 2, init = hmm)))
        @test roundtrip(Regimes(K = 2, init = hmm)) == Regimes(K = 2)
    end

    @testset "== and hash" begin
        @test Rain() == Rain() && hash(Rain()) == hash(Rain())
        @test Rain() != Rain(amount = nothing)
        @test Rain() != Temperature()
        @test Regimes() == Regimes() && hash(Regimes()) == hash(Regimes())
        @test Regimes() != Regimes(K = 3)
        @test Regimes(init = SPSM.SliceEM([0], 2, 0.5)) == Regimes(init = SPSM.SliceEM([0], 2, 0.5))
        @test Regimes(init = SPSM.SliceEM([0], 2, 0.5)) != Regimes()
        @test Mixture(Exponential, 2) == Mixture(Exponential, Exponential) && Mixture(Exponential, 2) != Mixture(Gamma, 2)
        @test Temperature() == Variable(Normal) && Temperature() != Variable(Normal; clip = 0.0)
        @test ProductGenerator(NoRegimes(); RR = Rain()) == ProductGenerator(; RR = Rain())
        @test ProductGenerator(; RR = Rain()) != ProductGenerator(; RR = Rain(amount = nothing))
        @test Set([Rain(), Rain(), Temperature()]) == Set([Rain(), Temperature()])
        @test MomentMatching() == MomentMatching(nsim = 2000)
    end

    @testset "frozen regimes" begin
        hmm = SPSM.SmoothARPeriodicHMM(2, 3, 366; memory = 1, season = (A = 1, B = 1))
        dts = collect(Date(2001):Day(1):Date(2001, 1, 10))
        ext = Regimes(hmm, (DATE = dts, z = rand(Random.Xoshiro(1), 1:2, 10)); stations = [1, 2, 3])
        @test startswith(repr(ext), "Regimes(#= frozen: K = 2, 3 stations, 2001-01-01")
        named = B.FrozenRegimes(hmm, ones(Int, 10), dts, ["1", "2", "3"], nothing, :demo, false)
        @test repr(named) == "Regimes(pretrained(:demo))"
        @test named == B.FrozenRegimes(hmm, ones(Int, 10), dts, ["1", "2", "3"], nothing, :demo, false)
        @test named != ext
    end
end
