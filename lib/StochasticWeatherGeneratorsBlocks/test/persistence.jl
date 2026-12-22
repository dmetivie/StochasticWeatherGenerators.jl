struct MyFamilyForTest end

@testset "persistence of specs" begin
    plain_roundtrip(x) = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x))))
    helpers = if isdefined(SPSM, :RidgePenalty) && isdefined(SPSM, :DifferencePenalty) && isdefined(SPSM, :CurvePenalty)
        [SPSM.RidgePenalty(1.0), SPSM.DifferencePenalty(2.0; order = 3, cyclic = false), SPSM.CurvePenalty(10.0; order = 2)]
    else
        []
    end

    @testset "spec round trip" begin
        for s in spec_examples()
            @test plain_roundtrip(s) == s
        end
        tree = SWGC.to_plain(Rain())
        @test tree["_type"] == "StochasticWeatherGeneratorsBlocks.Rain"
        @test tree["_package"] == "StochasticWeatherGeneratorsBlocks"
    end

    @testset "additional_loss helpers" begin
        for h in helpers
            for s in (AR1Fit(additional_loss = h), MaximumLikelihood(additional_loss = h), BaumWelch(additional_loss = h),
                      SpatialEM(additional_loss = h), OccurrenceFit(additional_loss = h), MixtureEM(additional_loss = h),
                      TwoStage(regimes = BaumWelch(additional_loss = h), RR = (occurrence = OccurrenceFit(additional_loss = h),)))
                @test plain_roundtrip(s) == s
            end
        end
        @test B._encode_loss(nothing) === nothing
        if !isempty(helpers)
            @test B._encode_loss(helpers[1]) == (additional_loss = "RidgePenalty", λ = 1.0)
            @test B._encode_loss(helpers[2]) == (additional_loss = "DifferencePenalty", λ = 2.0, order = 3, cyclic = false)
            @test B._encode_loss(helpers[3]) == (additional_loss = "CurvePenalty", λ = 10.0, order = 2)
        end
    end

    @testset "a user additional_loss function cannot be saved" begin
        f(phi, θ, p) = 0.0
        for s in (AR1Fit(additional_loss = f), BaumWelch(additional_loss = f),
                  TwoStage(RR = (occurrence = OccurrenceFit(additional_loss = f),)))
            err = try SWGC.to_plain(s); nothing catch e; e end
            @test err isa ArgumentError && occursin("user additional_loss function cannot be saved", err.msg)
        end
    end

    @testset "field encoding" begin
        @test B.encode_field(Normal) == (family = "Normal",)
        @test B.encode_field((Exponential, Gamma)) == ((family = "Exponential",), (family = "Gamma",))
        @test B.decode_field(B.encode_field((Exponential, Gamma))) == (Exponential, Gamma)
        @test B._eq(B.decode_field(B.encode_field(SPSM.SliceEM([0, 1], 2, 0.5))), SPSM.SliceEM([0, 1], 2, 0.5))
        @test B.decode_field((maxiter = 5, tol = 0.1)) == (maxiter = 5, tol = 0.1)
        @test B.encode_field(:regime) === :regime && B.encode_field(nothing) === nothing
        @test_throws ArgumentError B.encode_field(MyFamilyForTest)
        @test_throws ArgumentError B.encode_field(sin)
        @test_throws ArgumentError B.decode_field((family = "Nope",))
        @test_throws ArgumentError B.decode_field((additional_loss = "Nope", λ = 1.0))
        tag = B.register_family(MyFamilyForTest; tag = "MyFamilyForTest")
        @test tag == "MyFamilyForTest" && B.decode_field(B.encode_field(MyFamilyForTest)) === MyFamilyForTest
        @test B.register_family(MyFamilyForTest) == "MyFamilyForTest"
        for D in (Normal, Gamma, Exponential, Weibull, LogNormal)
            @test B.decode_field(B.encode_field(D)) === D
        end
    end

    @testset "a file lacking fields, and fitted parameters" begin
        tree = SWGC.to_plain(Rain())
        delete!(tree["fields"], "amount")
        err = try SWGC.from_plain(JSON.parse(JSON.json(tree))); nothing catch e; e end
        @test err isa ArgumentError && occursin("lacks fields amount", err.msg)
        # fitted parameters are written through the block that owns them
        g = manual_fit(ProductGenerator(; RR = Rain()), (RR = Rain(),))
        tree = SWGC.to_plain(SWGC.params(g).regimes)
        @test tree["_type"] == "StochasticWeatherGeneratorsBlocks.FittedRegimes"
        p = SWGC.from_plain(JSON.parse(JSON.json(tree)))
        @test p isa B.FittedRegimes && p.K == 1 && p.path == SWGC.params(g).regimes.path && p.A == ones(1, 1, 366)
        hmm = SPSM.SmoothARPeriodicHMM(2, 1, 366; memory = 1, season = (A = 1, B = 1))
        fr = B.FrozenRegimes(hmm, [1, 2], [Date(2001), Date(2001, 1, 2)], ["a"], (LAT = [45.0], LON = [3.0]), :demo, false)
        fr2 = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(fr))))
        @test fr2 == fr && fr2.coords == (LAT = [45.0], LON = [3.0]) && fr2.name === :demo && fr2.stations == ["a"]
        @test B._hmm_coefs(fr2.hmm) == B._hmm_coefs(hmm)
    end
end
