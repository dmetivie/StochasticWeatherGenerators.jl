@testset "regimes" begin
    hmm = SPSM.SmoothARPeriodicHMM(2, 3, 366; memory = 1, season = (A = 1, B = 1))
    dts = collect(Date(2001):Day(1):Date(2001, 1, 10))
    z = [1, 2, 2, 1, 1, 2, 1, 2, 2, 1]

    @testset "Regimes constructor" begin
        r = Regimes()
        @test r.K == 4 && r.season == 1 && r.order_by === :wetness && r.ref_station == 1
        @test r.em == (maxiter = 10_000, tol = 1e-3, robust = true)
        @test B._eq(r.init, SPSM.SliceEM([-12, -7, 0, 6, 13], 1, 0.8))
        @test r.criterion isa B.BIC && r.estimator isa B.BaumWelch && r.additional_loss === nothing
        @test Regimes(K = 2:6).K === 2:6 && Regimes(K = 3).K === 3
        @test Regimes(K = Int8(3)).K === 3
        @test Regimes(em = (maxiter = 10,)).em == (maxiter = 10, tol = 1e-3, robust = true)
        @test Regimes(additional_loss = identity).additional_loss === identity
        @test Regimes(init = hmm).init === hmm

        @test_throws ArgumentError Regimes(K = 1)
        @test_throws ArgumentError Regimes(K = 1:3)
        @test_throws ArgumentError Regimes(K = 3:2)
        @test_throws ArgumentError Regimes(K = 2.5)
        @test_throws ArgumentError Regimes(K = true)
        @test_throws ArgumentError Regimes(K = [2, 3])
        @test_throws ArgumentError Regimes(season = 0)
        @test_throws ArgumentError Regimes(season = 1.5)
        @test_throws ArgumentError Regimes(init = :foo)
        @test_throws ArgumentError Regimes(init = nothing)
        @test_throws ArgumentError Regimes(em = (maxiter = 0,))
        @test_throws ArgumentError Regimes(em = (tol = -1.0,))
        @test_throws ArgumentError Regimes(em = (robust = 1,))
        @test_throws ArgumentError Regimes(em = (foo = 1,))
        @test_throws ArgumentError Regimes(em = 5)
        @test_throws ArgumentError Regimes(order_by = :wet)
        @test_throws ArgumentError Regimes(criterion = :bic)
        @test_throws ArgumentError Regimes(ref_station = 0)
        @test_throws ArgumentError Regimes(ref_station = 1.0)
    end

    @testset "reserved values raise not_available" begin
        for f in (() -> Regimes(criterion = B.ICL()), () -> Regimes(estimator = B.Viterbi()),
                  () -> Regimes(season = Monthly()), () -> Regimes(season = (A = 1, B = 1)),
                  () -> Regimes(season = B.Seasons(1:3)), () -> TwoStage(decode = B.Posterior()))
            err = try f(); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin("is not available in this version of StochasticWeatherGeneratorsBlocks", err.msg)
        end
        @test_throws ArgumentError TwoStage(decode = :viterbi)
        @test TwoStage().decode isa B.Viterbi && TwoStage(decode = B.Viterbi()) == TwoStage()
    end

    @testset "frozen regimes from an HMM and a path" begin
        f = Regimes(hmm, (DATE = dts, z = z))
        @test f isa B.FrozenRegimes && f.external && f.name === nothing
        @test f.path == z && f.dates == dts && f.stations === nothing && f.coords === nothing
        @test B._nregimes(f) == 2 && Regimes(f) === f
        @test Regimes(hmm, (dts, z)).path == z
        @test Regimes(hmm, (date = dts, regime = z)).path == z
        @test Regimes(hmm, (TIME = dts, z_hat = z)).dates == dts
        @test Regimes(hmm, (DATE = dts, z = z); stations = [10, 20, 30]).stations == ["10", "20", "30"]
        @test B._nregimes(NoRegimes()) == 1 && B._nregimes(Regimes()) == 4 && B._nregimes(Regimes(K = 2:3)) === nothing

        @test_throws ArgumentError Regimes(hmm, (DATE = dts, z = z[1:9]))
        @test_throws ArgumentError Regimes(hmm, (DATE = dts[[1:4; 6:10]], z = z[1:9]))   # a gap
        @test_throws ArgumentError Regimes(hmm, (DATE = reverse(dts), z = z))
        @test_throws ArgumentError Regimes(hmm, (DATE = dts, z = fill(3, 10)))           # K = 2
        @test_throws ArgumentError Regimes(hmm, (DATE = dts, z = fill(0, 10)))
        @test_throws ArgumentError Regimes(hmm, (DATE = dts, z = Float64.(z)))
        @test_throws ArgumentError Regimes(hmm, (DATE = Date[], z = Int[]))
        @test_throws ArgumentError Regimes(hmm, (DATE = dts, foo = z))
        @test_throws ArgumentError Regimes(hmm, (day = dts, z = z))
        @test_throws ArgumentError Regimes(hmm, (DATE = dts, z = z, regime = z))
        @test_throws ArgumentError Regimes(hmm, 1)
        @test_throws ArgumentError Regimes(:hmm, (DATE = dts, z = z))
        err = try Regimes(hmm, (DATE = dts[[1:4; 6:10]], z = z[1:9])); nothing catch e; e end
        @test occursin("consecutive", err.msg) && occursin("2001-01-04", err.msg)
        err = try Regimes(hmm, (DATE = dts, z = fill(3, 10))); nothing catch e; e end
        @test occursin("1:2", err.msg)
    end

    @testset "Regimes(g) freezes a fitted generator" begin
        spec = ProductGenerator(Regimes(K = 2); RR = Rain())
        learned = manual_fit(spec, (RR = Rain(),); K = 2, path = [1, 2, 2, 1, 2], source = Regimes(K = 2))
        f = Regimes(learned)
        @test f isa B.FrozenRegimes && !f.external && f.name === nothing
        @test f.path == [1, 2, 2, 1, 2] && f.dates == collect(dates(fixture_data().wd))[1:5]
        @test f.stations == ["1", "2", "3"] && f.hmm === SWGC.params(learned).regimes.hmm
        frozen = Regimes(hmm, (DATE = dts, z = z))
        from_frozen = manual_fit(ProductGenerator(frozen; RR = Rain()), (RR = Rain(),); K = 2, source = frozen)
        @test Regimes(from_frozen) === frozen
        none = manual_fit(ProductGenerator(NoRegimes(); RR = Rain()), (RR = Rain(),))
        @test_throws ArgumentError Regimes(none)
    end
end
