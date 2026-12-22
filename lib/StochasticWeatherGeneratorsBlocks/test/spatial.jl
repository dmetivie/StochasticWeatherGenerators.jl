@testset "spatial regimes" begin
    @testset "Spatial spec" begin
        s = Spatial()
        @test (s.R0, s.QMC_m, s.tdist, s.maxiter, s.maxiters_R, s.tol, s.QMC_E, s.robust, s.season, s.distances, s.solver) ==
              (500.0, 30, 0.3, 20, 100, 1e-3, 1, false, nothing, nothing, nothing)
        @test Spatial(R0 = 500).R0 === 500.0 && Spatial(R0 = 500) == Spatial()
        h = [0 1.5 2; 1.5 0 1; 2 1 0]
        @test Spatial(distances = h).distances == Float64.(h) && Spatial(distances = h).distances isa Matrix{Float64}
        @test Spatial(season = 0).season == 0
        @test_throws ArgumentError Spatial(R0 = 0)
        @test_throws ArgumentError Spatial(R0 = -5.0)
        @test_throws ArgumentError Spatial(R0 = NaN)
        @test_throws ArgumentError Spatial(R0 = Inf)
        @test_throws ArgumentError Spatial(QMC_m = 0)
        @test_throws ArgumentError Spatial(QMC_m = 2.5)
        @test_throws ArgumentError Spatial(QMC_E = 0)
        @test_throws ArgumentError Spatial(maxiter = 0)
        @test_throws ArgumentError Spatial(maxiters_R = 0)
        @test_throws ArgumentError Spatial(maxiter = true)
        @test_throws ArgumentError Spatial(tdist = 0.0)
        @test_throws ArgumentError Spatial(tdist = 1.5)
        @test_throws ArgumentError Spatial(tol = 0.0)
        @test_throws ArgumentError Spatial(robust = 1)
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
        @test Spatial(QMC_m = 5) != Spatial() && Spatial(solver = LBFGS()) == Spatial(solver = LBFGS())
        @test hash(Spatial(distances = h)) == hash(Spatial(distances = h)) && Spatial(distances = h) != Spatial()
    end

    @testset "Spatial finish" begin
        @test Spatial().finish === nothing
        f = SPSM.DirectLoglikelihood(maxiters = 5)
        @test Spatial(finish = f).finish === f
        # without the EM, the direct fit starts from the independent HMM or from `init`
        @test Spatial(maxiter = 0, finish = f).maxiter == 0
        @test_throws ArgumentError Spatial(maxiter = -1, finish = f)
        @test Spatial(finish = SPSM.DirectLoglikelihood(emission = SPSM.FixedQMC(points = 50))).finish.emission.points == 50
        # only a FixedQMC objective has a gradient
        for e in (SPSM.EPOrthant(), SPSM.RandomQMC())
            err = try Spatial(finish = SPSM.DirectLoglikelihood(emission = e)) catch e e end
            @test err isa ArgumentError && occursin("FixedQMC", err.msg)
        end
        @test_throws ArgumentError Spatial(finish = :direct)
        @test_throws ArgumentError Spatial(finish = SPSM.FixedQMC())
        @test Spatial(finish = f) == Spatial(finish = SPSM.DirectLoglikelihood(maxiters = 5)) && Spatial(finish = f) != Spatial()
        @test Spatial(finish = f) != Spatial(finish = SPSM.DirectLoglikelihood(maxiters = 6))
        @test hash(Spatial(finish = f)) == hash(Spatial(finish = SPSM.DirectLoglikelihood(maxiters = 5)))
        # printed as the call that builds it
        @test repr(Spatial(finish = SPSM.DirectLoglikelihood())) == "Spatial(finish = DirectLoglikelihood())"
        long = Spatial(maxiter = 0, finish = SPSM.DirectLoglikelihood(maxiters = 5, rounds = 2,
            emission = SPSM.FixedQMC(points = 50, seed = 3)))
        @test repr(long) == "Spatial(maxiter = 0, finish = DirectLoglikelihood(maxiters = 5, rounds = 2, " *
                            "emission = FixedQMC(points = 50, seed = 3)))"
        @test Core.eval(Module(), Meta.parse("using SmoothPeriodicStatsModels: DirectLoglikelihood, FixedQMC; " *
                                             "using StochasticWeatherGeneratorsBlocks: Spatial; " * repr(long))) == long
    end

    @testset "Regimes with an emission" begin
        r = Regimes(K = 3, emission = Spatial(R0 = 300.0))
        @test r.emission == Spatial(R0 = 300.0) && r.K == 3
        @test Regimes().emission === nothing && Regimes(K = 2:5).emission === nothing
        @test r != Regimes(K = 3) && r == Regimes(K = 3, emission = Spatial(R0 = 300.0))
        @test hash(r) == hash(Regimes(K = 3, emission = Spatial(R0 = 300.0))) && hash(r) != hash(Regimes(K = 3))
        # a range of K would select K by BIC on a noisy likelihood
        err = try Regimes(K = 2:4, emission = Spatial()) catch e e end
        @test err isa ArgumentError && occursin("not available", err.msg) && occursin("range", err.msg)
        @test_throws ArgumentError Regimes(emission = 3)
        @test_throws ArgumentError Regimes(emission = :spatial)
        # the 9-field positional form of version 1.0 still builds regimes without emission
        old = Regimes(r.K, r.season, r.init, r.em, r.order_by, r.criterion, r.estimator, r.ref_station, r.additional_loss)
        @test old == Regimes(K = 3)
        # a spatial HMM as `init` needs the spatial emission
        D, K = 3, 2
        spm = SPSM.SmoothARPeriodicHMMSpatial(fill(0.5, K), zeros(K, K - 1, 3), zeros(K, D, 2, 3), zeros(K, 3), 366,
            [0.0 1 2; 1 0 1; 2 1 0]; QMC_m = 5)
        err = try Regimes(K = 2, init = spm) catch e e end
        @test err isa ArgumentError && occursin("emission = Spatial()", err.msg)
        @test Regimes(K = 2, init = spm, emission = Spatial()).init === spm
        @test occursin("init = SmoothARPeriodicHMMSpatial(K = 2)", repr(Regimes(K = 2, init = spm, emission = Spatial())))
        @test_throws ArgumentError Regimes(init = 3)
        # the spec of a generator carries the emission through the engine's copies
        g = ProductGenerator(Regimes(K = 2, emission = Spatial()); RR = Rain())
        @test B.with_regimes(g, Regimes(K = 3, emission = Spatial())).regimes.emission == Spatial()
        @test B._nregimes(Regimes(K = 3, emission = Spatial())) == 3
    end
end
