@testset "spatial regimes" begin
    @testset "Spatial spec" begin
        s = Spatial()
        @test (s.range0, s.season, s.distances) == (500.0, nothing, nothing)
        @test Spatial(range0 = 500).range0 === 500.0 && Spatial(range0 = 500) == Spatial()
        h = [0 1.5 2; 1.5 0 1; 2 1 0]
        @test Spatial(distances = h).distances == Float64.(h) && Spatial(distances = h).distances isa Matrix{Float64}
        @test Spatial(season = 0).season == 0
        for bad in ((range0 = 0,), (range0 = -5.0,), (range0 = NaN,), (range0 = Inf,), (season = -1,), (season = 1.5,))
            @test_throws ArgumentError Spatial(; bad...)
        end
        # the distance matrix: square, finite, symmetric, zero diagonal, nonnegative
        for distances in ([0.0 1.0 2.0; 1.0 0.0 1.0], [0.0, 1.0], [1.0 1.0; 1.0 0.0], [0.0 1.0; 2.0 0.0], [0.0 NaN; NaN 0.0],
                          [0.0 -1.0; -1.0 0.0], zeros(0, 0))
            @test_throws ArgumentError Spatial(; distances)
        end
        @test Spatial(distances = zeros(1, 1)).distances == zeros(1, 1)
        @test hash(Spatial(distances = h)) == hash(Spatial(distances = h)) && Spatial(distances = h) != Spatial()
        # the fit settings are the estimator's
        @test_throws MethodError Spatial(QMC_m = 5)
    end

    @testset "SpatialEM" begin
        e = SpatialEM()
        @test (e.init, e.QMC_m, e.QMC_E, e.pair_fraction, e.maxiter, e.maxiters_R, e.tol, e.robust, e.solver,
            e.additional_loss) == (BaumWelch(), 30, 1, 0.3, 20, 100, 1e-3, false, nothing, nothing)
        for bad in ((QMC_m = 0,), (QMC_m = 2.5,), (QMC_E = 0,), (maxiter = -1,), (maxiters_R = 0,), (maxiter = true,),
                    (pair_fraction = 0.0,), (pair_fraction = 1.5,), (tol = 0.0,), (robust = 1,), (init = 3,))
            @test_throws ArgumentError SpatialEM(; bad...)
        end
        @test SpatialEM(maxiter = 0).maxiter == 0 && SpatialEM(pair_fraction = 1).pair_fraction === 1.0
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
        for stages in ((SpatialEM(), :direct), (SpatialEM(), SPSM.FixedQMC()), (SpatialEM(), f, f), (f, SpatialEM()))
            @test_throws ArgumentError B._resolve_regimes(src, SWGC.Chain(stages...))
        end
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
