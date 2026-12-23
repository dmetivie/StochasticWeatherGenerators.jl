@testset "construction, show, validation" begin
    w = Wilks1998()
    @testset "defaults" begin
        @test w.order == 1 && w.season == Monthly() && w.amount === nothing && fieldnames(Wilks1998) == (:order, :season, :amount, :dependence)
        @test w.dependence == MultisiteGaussian(by = :month)
        @test Wilks1998(order = 4) == Wilks1998(order = 4) && Wilks1998(order = 4) != Wilks1998(order = 3)
        @test hash(Wilks1998(order = 4)) == hash(Wilks1998(order = 4)) && hash(Wilks1998(order = 4)) != hash(Wilks1998(order = 3))
        @test Wilks1998(dependence = nothing) != Wilks1998()
        @test Wilks1998(order = 0x03).order === 3
    end

    @testset "show prints runnable Julia" begin
        @test repr(Wilks1998()) == "Wilks1998()"
        @test repr(Wilks1998(order = 4)) == "Wilks1998(order = 4)"
        @test repr(Wilks1998(order = 2, dependence = nothing)) == "Wilks1998(order = 2, dependence = nothing)"
        specs = [Wilks1998(), Wilks1998(order = 4), Wilks1998(dependence = nothing), Wilks1998(dependence = nothing, order = 3),
            Wilks1998(amount = Mixture(Exponential, 2)), Wilks1998(amount = Mixture(Gamma, 2; season = 2), order = 2)]
        m = Module(:ShowRoundTrip)
        Core.eval(m, :(using StochasticWeatherGeneratorsBlocks, StochasticWeatherGeneratorsWilks, Distributions))
        for s in specs
            @test Core.eval(m, Meta.parse(repr(s))) == s
        end
    end

    @testset "validation" begin
        for bad in (0, -1, 1.5, true, "2", nothing)
            @test_throws ArgumentError Wilks1998(order = bad)
        end
        for season in (1, (a = 1,), B.Seasons(A = 1:6, B = 7:12), :monthly)
            err = try Wilks1998(season = season); nothing catch e; e end
            @test err isa ArgumentError && occursin("not available", err.msg)
        end
        @test_throws ArgumentError Wilks1998(amount = Normal)
        @test_throws ArgumentError Wilks1998(amount = 1.0)
        @test_throws ArgumentError Wilks1998(dependence = 3)
        @test_throws ArgumentError Wilks1998(dependence = MultisiteGaussian())                         # by = :regime
        @test_throws ArgumentError Wilks1998(dependence = MultisiteGaussian(by = :pooled))
        @test_throws ArgumentError Wilks1998(dependence = MultisiteGaussian(by = :month, independent = (1,)))
        # the estimator of the copula belongs to the algorithm
        @test_throws ArgumentError fit(Wilks1998(), rr_data(), TwoStage(RR = (occurrence = OccurrenceFit(from = :data,
            dependence = PairwiseRank()),)))
        # the counting of the transitions belongs to the algorithm
        @test_throws MethodError Wilks1998(counting = :legacy)
        # the positional constructor validates as well
        @test_throws ArgumentError Wilks1998(0, Monthly(), nothing, nothing)
    end

    @testset "lowering to the product engine" begin
        dependence = MultisiteGaussian(by = :month)
        for (spec, memory, amount) in ((Wilks1998(order = 4), 4, nothing),
            (Wilks1998(amount = Mixture(Exponential, 2)), 1, Mixture(Exponential, 2)))
            expected = ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(memory = memory, season = Monthly(),
                    dependence = dependence), amount = amount, dependence = nothing))
            @test B.product(spec) == expected
            @test SWGC.default_algorithm(spec) == TwoStage()
            @test expand(spec) == expected
            @test Core.eval(Module(:Lower), quote
                using StochasticWeatherGeneratorsBlocks, Distributions
                $(Meta.parse(repr(expand(spec))))
            end) == expected
        end
        p = B.product(Wilks1998(dependence = nothing))
        @test p.blocks.RR.occurrence.dependence === nothing && p.regimes isa NoRegimes
        @test B.memory(p.blocks.RR) == 1
        @test B.outputs(p.blocks.RR, :RR) == (:RO,)
        @test B.outputs(B.product(Wilks1998(amount = Mixture(Exponential, 2))).blocks.RR, :RR) == (:RR,)
    end

    @testset "traits" begin
        @test SWGC.requested_variables(w) == [:RR]
        @test !B.reports_likelihood(w) && SWGC.default_algorithm(w) isa B.TwoStage
        @test !SWGC.capabilities(w).regimes
        @test SWGC.regime_source(w) isa NoRegimes
        @test w isa B.AbstractProductClass && w isa SWGC.AbstractGenerator
    end

    @testset "spec round trip through JSON" begin
        for s in (Wilks1998(), Wilks1998(order = 4), Wilks1998(dependence = nothing),
            Wilks1998(amount = Mixture(Exponential, 2), order = 3))
            back = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(s))))
            @test back == s && typeof(back) == typeof(s)
        end
    end
end
