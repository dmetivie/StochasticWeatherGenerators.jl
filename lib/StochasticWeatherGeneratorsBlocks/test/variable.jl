@testset "variable" begin
    @testset "Variable" begin
        v = Temperature()
        @test v.marginal === Normal && v.dynamics isa AR1 && v.season == 1 && v.clip === nothing
        @test v.copula == MultisiteGaussian(by = :regime, estimator = PearsonResiduals())
        @test v == Variable(Normal)
        @test Variable(Normal; clip = 0).clip === 0.0
        @test Variable(Normal; clip = 0.5f0).clip === 0.5
        # the names of a season are kept in the order of the parameters, so equal seasons give equal specs
        a, b = Temperature(season = (σ = 1, μ = 2, ρ = 1)), Temperature(season = (μ = 2, ρ = 1, σ = 1))
        @test a.season == (μ = 2, ρ = 1, σ = 1) && a == b && hash(a) == hash(b)
        @test Temperature(copula = nothing).copula === nothing
        @test B.memory(v) == 1
        @test B.has_additional_loss(Temperature(additional_loss = identity)) && !B.has_additional_loss(v)

        @test_throws ArgumentError Temperature(season = -1)
        @test_throws ArgumentError Temperature(season = (μ = 1, ρ = 1))
        @test_throws ArgumentError Temperature(season = (μ = 1, ρ = 1, σ = 1, x = 1))
        @test_throws ArgumentError Temperature(season = Monthly())
        @test_throws ArgumentError Temperature(copula = 1)
    end

    @testset "reserved values" begin
        for f in (() -> Variable(Gamma), () -> Variable(Exponential; clip = 0.0), () -> Temperature(dynamics = :ar2),
                  () -> Temperature(dynamics = Regimes()), () -> B.LatentAR1(), () -> B.LatentAR1(1),
                  () -> Temperature(clip = "a"), () -> Temperature(clip = (0.0, 1.0)),
                  () -> Temperature(copula = MultisiteGaussian(estimator = PairwiseRank())),
                  () -> Temperature(season = B.Seasons(A = 1:6, B = 7:12)))
            err = try f(); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin("not available", err.msg)
        end
    end

    @testset "_ar1_init" begin
        @test B._ar1_init([1.0], [1], 1, 366) == (μ = 0.0, ρ = 0.0, σ = 1.0)
        n2t = repeat(1:366, 3)
        y = 10 .+ 5 .* cos.(2π .* n2t ./ 366) .+ randn(Random.Xoshiro(2), length(n2t))
        init = B._ar1_init(y, n2t, 2, 366)
        @test length(init.μ) == 5 && all(isfinite, init.μ) && -0.9 <= init.ρ <= 0.9 && init.σ > 0
        # a series seen once per period index has no defined ρ
        @test B._ar1_init(randn(Random.Xoshiro(1), 50), collect(1:50), 1, 366).ρ == 0.0

        # the legacy starting points of the fixtures
        fd = fixture_data()
        ref = readfix("ar1.json")["init"]
        n2t = [SWGC.period_index(SWGC.Leap366(), d) for d in dates(fd.wd)]
        for (iv, v) in enumerate((:TX, :QQ, :ETPP)), s in 1:3
            init = B._ar1_init(Float64.(fd.wd[v][s, :]), n2t, 1, 366)
            r = ref[iv][s]
            @test init.μ ≈ Float64.(r["μ"]) rtol = 1e-12
            @test init.ρ ≈ r["ρ"] rtol = 1e-12
            @test init.σ ≈ r["σ"] rtol = 1e-12
        end
    end

    @testset "AR1Params" begin
        θ = B.AR1Params([nothing], zeros(1, 366, 1), zeros(1, 366, 1), ones(1, 366, 1), Any[nothing], nothing, 0.0, -1.0, 10, 3)
        @test θ.clip === 0.0 && θ.dof == 3
    end
end
