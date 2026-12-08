@testset "construction, show, validation" begin
    w = WGEN()
    @testset "defaults" begin
        @test w.order == 1 && w.season == Monthly() && w.amount === nothing && w.counting === :calendar
        @test w.copula == MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 2000))
        @test WGEN(order = 4) == WGEN(order = 4) && WGEN(order = 4) != WGEN(order = 3)
        @test hash(WGEN(order = 4)) == hash(WGEN(order = 4)) && hash(WGEN(order = 4)) != hash(WGEN(order = 3))
        @test WGEN(copula = nothing) != WGEN()
        @test WGEN(order = 0x03).order === 3
    end

    @testset "show prints runnable Julia" begin
        @test repr(WGEN()) == "WGEN()"
        @test repr(WGEN(order = 4)) == "WGEN(order = 4)"
        @test repr(WGEN(order = 2, counting = :legacy)) == "WGEN(order = 2, counting = :legacy)"
        specs = [WGEN(), WGEN(order = 4), WGEN(copula = nothing), WGEN(counting = :legacy, order = 3),
            WGEN(amount = Mixture(Exponential, 2)), WGEN(amount = Mixture(Gamma, 2; season = 2), order = 2),
            WGEN(copula = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 100, maxiter = 20)))]
        m = Module(:ShowRoundTrip)
        Core.eval(m, :(using StochasticWeatherGeneratorsBlocks, StochasticWeatherGeneratorsWGEN, Distributions))
        for s in specs
            @test Core.eval(m, Meta.parse(repr(s))) == s
        end
    end

    @testset "validation" begin
        for bad in (0, -1, 1.5, true, "2", nothing)
            @test_throws ArgumentError WGEN(order = bad)
        end
        for season in (1, (a = 1,), B.Seasons(A = 1:6, B = 7:12), :monthly)
            err = try WGEN(season = season); nothing catch e; e end
            @test err isa ArgumentError && occursin("not available", err.msg)
        end
        @test_throws ArgumentError WGEN(amount = Normal)
        @test_throws ArgumentError WGEN(amount = 1.0)
        @test_throws ArgumentError WGEN(copula = 3)
        @test_throws ArgumentError WGEN(copula = MultisiteGaussian())                         # by = :regime
        @test_throws ArgumentError WGEN(copula = MultisiteGaussian(by = :pooled, estimator = MomentMatching()))
        @test_throws ArgumentError WGEN(copula = MultisiteGaussian(by = :month, estimator = PairwiseRank()))
        @test_throws ArgumentError WGEN(copula = MultisiteGaussian(by = :month))              # no estimator
        @test_throws ArgumentError WGEN(copula = MultisiteGaussian(by = :month, estimator = MomentMatching(), independent = (1,)))
        @test_throws ArgumentError WGEN(counting = :other)
        @test_throws ArgumentError WGEN(counting = "calendar")
        # the positional constructor validates as well
        @test_throws ArgumentError WGEN(0, Monthly(), nothing, nothing, :calendar)
    end

    @testset "lowering to the product engine" begin
        copula = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 2000))
        for (spec, memory, counting, amount) in ((WGEN(order = 4), 4, :calendar, nothing),
            (WGEN(order = 2, counting = :legacy), 2, :legacy, nothing),
            (WGEN(amount = Mixture(Exponential, 2)), 1, :calendar, Mixture(Exponential, 2)))
            expected = ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(memory = memory, season = Monthly(),
                    from = :data, copula = copula, counting = counting), amount = amount, copula = nothing))
            @test B.product(spec) == expected
            @test expand(spec) == expected
            @test Core.eval(Module(:Lower), quote
                using StochasticWeatherGeneratorsBlocks, Distributions
                $(Meta.parse(repr(expand(spec))))
            end) == expected
        end
        p = B.product(WGEN(copula = nothing))
        @test p.blocks.RR.occurrence.copula === nothing && p.regimes isa NoRegimes
        @test B.memory(p.blocks.RR) == 1
        @test B.outputs(p.blocks.RR, :RR) == (:RO,)
        @test B.outputs(B.product(WGEN(amount = Mixture(Exponential, 2))).blocks.RR, :RR) == (:RR,)
    end

    @testset "traits" begin
        @test SWGC.requested_variables(w) == [:RR]
        @test SWGC.likelihood_kind(w) == :none && SWGC.likelihood_kind(WGEN) == :none
        @test !SWGC.capabilities(w).regimes
        @test SWGC.regime_source(w) isa NoRegimes
        @test w isa B.AbstractProductClass && w isa SWGC.AbstractGenerator
    end

    @testset "spec round trip through JSON" begin
        for s in (WGEN(), WGEN(order = 4, counting = :legacy), WGEN(copula = nothing),
            WGEN(amount = Mixture(Exponential, 2), order = 3),
            WGEN(copula = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 100))))
            back = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(s))))
            @test back == s && typeof(back) == typeof(s)
        end
    end
end
