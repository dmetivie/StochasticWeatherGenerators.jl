@testset "spatial regimes" begin
    @testset "Spatial spec" begin
        s = Spatial()
        @test (s.range0, s.season, s.distances) == (500.0, nothing, nothing)
        @test Spatial(range0 = 500).range0 === 500.0 && Spatial(range0 = 500) == Spatial()
        h = [0 1.5 2; 1.5 0 1; 2 1 0]
        @test Spatial(distances = h).distances == Float64.(h) && Spatial(distances = h).distances isa Matrix{Float64}
        @test Spatial(season = 0).season == 0
        @test_throws ArgumentError Spatial(range0 = 0)
        @test_throws ArgumentError Spatial(range0 = -5.0)
        @test_throws ArgumentError Spatial(range0 = NaN)
        @test_throws ArgumentError Spatial(range0 = Inf)
        @test_throws ArgumentError Spatial(season = -1)
        @test_throws ArgumentError Spatial(season = 1.5)
        # the distance matrix: square, finite, symmetric, zero diagonal, nonnegative
        @test_throws ArgumentError Spatial(distances = [0.0 1.0 2.0; 1.0 0.0 1.0])
        @test_throws ArgumentError Spatial(distances = [0.0, 1.0])
        @test_throws ArgumentError Spatial(distances = [1.0 1.0; 1.0 0.0])
        @test_throws ArgumentError Spatial(distances = [0.0 1.0; 2.0 0.0])
        @test_throws ArgumentError Spatial(distances = [0.0 NaN; NaN 0.0])
        @test_throws ArgumentError Spatial(distances = [0.0 -1.0; -1.0 0.0])
        @test_throws ArgumentError Spatial(distances = zeros(0, 0))
        @test Spatial(distances = zeros(1, 1)).distances == zeros(1, 1)
        @test hash(Spatial(distances = h)) == hash(Spatial(distances = h)) && Spatial(distances = h) != Spatial()
        # the fit settings are the estimator's
        @test_throws MethodError Spatial(QMC_m = 5)
    end

    @testset "SpatialEM" begin
        e = SpatialEM()
        @test (e.init, e.QMC_m, e.QMC_E, e.pair_fraction, e.maxiter, e.maxiters_R, e.tol, e.robust, e.solver,
            e.additional_loss) == (BaumWelch(), 30, 1, 0.3, 20, 100, 1e-3, false, nothing, nothing)
        @test_throws ArgumentError SpatialEM(QMC_m = 0)
        @test_throws ArgumentError SpatialEM(QMC_m = 2.5)
        @test_throws ArgumentError SpatialEM(QMC_E = 0)
        @test_throws ArgumentError SpatialEM(maxiter = -1)
        @test_throws ArgumentError SpatialEM(maxiters_R = 0)
        @test_throws ArgumentError SpatialEM(maxiter = true)
        @test_throws ArgumentError SpatialEM(pair_fraction = 0.0)
        @test_throws ArgumentError SpatialEM(pair_fraction = 1.5)
        @test_throws ArgumentError SpatialEM(tol = 0.0)
        @test_throws ArgumentError SpatialEM(robust = 1)
        @test_throws ArgumentError SpatialEM(init = 3)
        @test SpatialEM(maxiter = 0).maxiter == 0
        @test SpatialEM(QMC_m = 5) != SpatialEM() && SpatialEM(solver = LBFGS()) == SpatialEM(solver = LBFGS())
        @test SpatialEM(init = BaumWelch(starts = 2)).init == BaumWelch(starts = 2)
    end

    @testset "the estimator of spatial regimes" begin
        src = Regimes(emission = Spatial())
        f = SPSM.DirectLoglikelihood(maxiters = 5)
        @test B._resolve_regimes(src, nothing) == SpatialEM()
        @test B._resolve_regimes(src, SWGC.Chain(SpatialEM(), f)) == SWGC.Chain(SpatialEM(), f)
        # without the EM, the direct fit starts from the independent HMM or from `init`
        @test B._resolve_regimes(src, SWGC.Chain(SpatialEM(maxiter = 0), f)) == SWGC.Chain(SpatialEM(maxiter = 0), f)
        err = try B._resolve_regimes(src, SpatialEM(maxiter = 0)) catch e e end
        @test err isa ArgumentError && occursin("DirectLoglikelihood", err.msg)
        fq = SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood(emission = SPSM.FixedQMC(points = 50)))
        @test SWGC.stages(B._resolve_regimes(src, fq))[2].emission.points == 50
        # only a FixedQMC objective has a gradient
        for e in (SPSM.EPOrthant(), SPSM.RandomQMC())
            err = try B._resolve_regimes(src, SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood(emission = e))) catch e e end
            @test err isa ArgumentError && occursin("FixedQMC", err.msg)
        end
        @test_throws ArgumentError B._resolve_regimes(src, SWGC.Chain(SpatialEM(), :direct))
        @test_throws ArgumentError B._resolve_regimes(src, SWGC.Chain(SpatialEM(), SPSM.FixedQMC()))
        @test_throws ArgumentError B._resolve_regimes(src, SWGC.Chain(SpatialEM(), f, f))
        @test_throws ArgumentError B._resolve_regimes(src, SWGC.Chain(f, SpatialEM()))
        @test_throws ArgumentError B._resolve_regimes(src, BaumWelch())
        @test SWGC.Chain(SpatialEM(), f) == SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood(maxiters = 5))
        @test SWGC.Chain(SpatialEM(), f) != SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood(maxiters = 6))
        @test hash(SWGC.Chain(SpatialEM(), f)) == hash(SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood(maxiters = 5)))
        # printed as the call that builds it
        alg = TwoStage(regimes = SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood()))
        @test repr(alg) == "TwoStage(regimes = Chain(SpatialEM(), DirectLoglikelihood()))"
        long = TwoStage(regimes = SWGC.Chain(SpatialEM(maxiter = 0), SPSM.DirectLoglikelihood(maxiters = 5, rounds = 2,
            emission = SPSM.FixedQMC(points = 50, seed = 3))))
        @test repr(long) == "TwoStage(regimes = Chain(SpatialEM(maxiter = 0), DirectLoglikelihood(maxiters = 5, " *
                            "rounds = 2, emission = FixedQMC(points = 50, seed = 3))))"
        @test Core.eval(Module(), Meta.parse("using SmoothPeriodicStatsModels: DirectLoglikelihood, FixedQMC; " *
                                             "using StochasticWeatherGeneratorsCore: Chain; " *
                                             "using StochasticWeatherGeneratorsBlocks: TwoStage, SpatialEM; " *
                                             repr(long))) == long
    end

    @testset "Regimes with an emission" begin
        r = Regimes(K = 3, emission = Spatial(range0 = 300.0))
        @test r.emission == Spatial(range0 = 300.0) && r.K == 3
        @test Regimes().emission === Independent()
        @test r != Regimes(K = 3) && r == Regimes(K = 3, emission = Spatial(range0 = 300.0))
        @test hash(r) == hash(Regimes(K = 3, emission = Spatial(range0 = 300.0))) && hash(r) != hash(Regimes(K = 3))
        @test_throws ArgumentError Regimes(K = 2:4, emission = Spatial())
        @test_throws ArgumentError Regimes(emission = 3)
        @test_throws ArgumentError Regimes(emission = :spatial)
        # a spatial HMM as `init` is a start of the spatial EM
        D, K = 3, 2
        spm = SPSM.SmoothARPeriodicHMMSpatial(fill(0.5, K), zeros(K, K - 1, 3), zeros(K, D, 2, 3), zeros(K, 3), 366,
            [0.0 1 2; 1 0 1; 2 1 0]; QMC_m = 5)
        @test_throws ArgumentError BaumWelch(init = spm)
        @test SpatialEM(init = spm).init === spm
        @test occursin("init = SmoothARPeriodicHMMSpatial(K = 2)", repr(SpatialEM(init = spm)))
        # the spec of a generator carries the emission through the engine's copies
        g = ProductGenerator(Regimes(K = 2, emission = Spatial()); RR = Rain())
        @test B.with_regimes(g, Regimes(K = 3, emission = Spatial())).regimes.emission == Spatial()
        @test B._nregimes(Regimes(K = 3, emission = Spatial())) == 3
    end
end
