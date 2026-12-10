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
        @test_throws ArgumentError Regimes(season = -1)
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
        # the random starts of the HMM with independent stations
        @test r.starts == 1 && Regimes(starts = 5).starts == 5 && Regimes(starts = Int8(2)).starts === 2
        for bad in (0, -1, 2.5, true, "5", nothing)
            @test_throws ArgumentError Regimes(starts = bad)
        end
        err = try Regimes(init = hmm, starts = 2) catch e e end
        @test err isa ArgumentError && occursin("SliceEM", err.msg)
        @test Regimes(init = hmm, starts = 1).starts == 1
        @test Regimes(K = 2:3, starts = 3) != Regimes(K = 2:3) && Regimes(starts = 3) == Regimes(starts = 3)
        # the positional forms of the earlier fields
        @test Regimes(2, 1, r.init, r.em, :wetness, B.BIC(), B.BaumWelch(), 1, nothing).starts == 1
        @test Regimes(2, 1, r.init, r.em, :wetness, B.BIC(), B.BaumWelch(), 1, nothing, nothing).starts == 1
    end

    @testset "a given init has the seasons of the fit" begin
        start(src, occ) = B._regimes_start(Xoshiro(0), src, 2, 3, 366, 1, occ, falses(3, 10), ones(Int, 10), falses(3, 1))
        @test start(Regimes(K = 2, init = hmm), Occurrence()) === hmm
        for (src, occ, msg) in ((Regimes(K = 2, season = 2, init = hmm), Occurrence(), "(A = 1, B = 1) and this fit asks for (A = 2, B = 1)"),
                                (Regimes(K = 2, init = hmm), Occurrence(season = 0), "asks for (A = 1, B = 0)"))
            err = try start(src, occ) catch e e end
            @test err isa ArgumentError && occursin(msg, err.msg)
        end
        # a spatial init also has the range curve R; degree 0 is the constant basis, and a basis that is not
        # TrigBasis(366, d), of another kind or period, matches no degree
        bases(R) = (basis_A = SPSM.TrigBasis(366, 1), basis_B = SPSM.TrigBasis(366, 0), basis_R = R)
        @test B._check_init_seasons(bases(SPSM.TrigBasis(366, 2)), (A = 1, B = 0, R = 2), 366) === nothing
        err = try B._check_init_seasons(bases(SPSM.TrigBasis(366, 2)), (A = 1, B = 0, R = 1), 366) catch e e end
        @test err isa ArgumentError && occursin("R = 2) and this fit asks for (A = 1, B = 0, R = 1)", err.msg) &&
              occursin("Spatial(season)", err.msg)
        for other in (B.season_basis(Monthly()), SPSM.TrigBasis(365, 2))
            err = try B._check_init_seasons(bases(other), (A = 1, B = 0, R = 2), 366) catch e e end
            @test err isa ArgumentError && occursin("R = another basis", err.msg)
        end
    end

    @testset "reserved values raise not_available" begin
        for f in (() -> Regimes(season = Monthly()), () -> Regimes(season = (A = 1, B = 1)))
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

@testset "regime sources on data" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    dts = collect(dates(wd))
    N = length(dts)
    ref = readfix("hmm_occurrence.json")
    θA, θB = nestedarray(ref["theta_A"]), nestedarray(ref["theta_B"])
    fixture_hmm = SPSM.SmoothARPeriodicHMM(Float64.(ref["a"]), θA, θB, 366)

    @testset "NoRegimes" begin
        R, idx = B.fit_regimes(NoRegimes(), wd, (;), nothing; seed = 1)
        @test idx == 1:N && R.K == 1 && R.path == ones(Int, N) && R.pathdates == dts
        @test size(R.A) == (1, 1, 366) && R.A[1, 1, 5] == 1.0 && R.loglikelihood === nothing && R.dof == 0
    end

    @testset "frozen regimes: window, overlap and calendar" begin
        src = Regimes(fixture_hmm, (DATE = dts, z = z))
        R, idx = B.fit_regimes(src, wd, (;), nothing; seed = 1)
        @test idx == 1:N && R.K == 2 && R.path == z && R.fullpath == z && R.pathdates == dts
        @test R.A ≈ SPSM.curve(fixture_hmm, :A) && R.hmm === fixture_hmm && !R.owns_occurrence
        @test size(R.clim) == (2, 366) && all(sum(R.clim; dims = 1) .≈ 1) && sum(R.freq) ≈ 1
        @test R.freq ≈ [count(==(1), z), count(==(2), z)] ./ N
        # the climatology is the frequency by period index
        t1 = SWGC.period_index(SWGC.Leap366(), Date(2001, 7, 14))
        days = findall(d -> SWGC.period_index(SWGC.Leap366(), d) == t1, dts)
        @test R.clim[1, t1] ≈ count(==(1), z[days]) / length(days)

        part = Regimes(fixture_hmm, (DATE = dts[366:1000], z = z[366:1000]))
        @test_logs (:info, r"fitting on the overlap 2002-01-01") begin
            R2, idx2 = B.fit_regimes(part, wd, (;), nothing; seed = 1, verbose = true)
            @test idx2 == 366:1000 && R2.path == z[366:1000] && R2.pathdates == dts[366:1000]
            @test R2.fullpath == z[366:1000]
        end
        # a path longer than the data on both sides
        wide = Regimes(fixture_hmm, (DATE = Date(2000):Day(1):Date(2008, 12, 31),
            z = ones(Int, length(Date(2000):Day(1):Date(2008, 12, 31)))))
        R3, idx3 = B.fit_regimes(wide, wd, (;), nothing; seed = 1)
        @test idx3 == 1:N && R3.path == ones(Int, N) && length(R3.fullpath) == length(Date(2000):Day(1):Date(2008, 12, 31))

        none = Regimes(fixture_hmm, (DATE = Date(1990):Day(1):Date(1990, 1, 10), z = ones(Int, 10)))
        err = try B.fit_regimes(none, wd, (;), nothing; seed = 1); nothing catch e; e end
        @test err isa ArgumentError && occursin("frozen regimes cover 1990-01-01", err.msg) && occursin("no overlap", err.msg)

        nl = SWGC.WeatherData((TX = ones(1, 3),), Date(2001, 1, 1):Day(1):Date(2001, 1, 3); calendar = SWGC.NoLeap365())
        @test_throws ArgumentError B.fit_regimes(src, nl, (;), nothing; seed = 1)
    end

    @testset "relabelling" begin
        swapped = B._relabel(fixture_hmm, [2, 1])
        @test SPSM.curve(swapped, :A) ≈ SPSM.curve(fixture_hmm, :A)[[2, 1], [2, 1], :]
        @test B._hmm_p(swapped) ≈ B._hmm_p(fixture_hmm)[[2, 1], :, :, :]
        @test B._hmm_a(swapped) ≈ B._hmm_a(fixture_hmm)[[2, 1]]
        back = B._relabel(swapped, [2, 1])
        @test B._hmm_coefs(back).A ≈ θA && B._hmm_coefs(back).B ≈ θB
        # three regimes: the coefficients of the last column are re-referenced
        h3 = SPSM.SmoothARPeriodicHMM(3, 2, 366; memory = 1, season = (A = 1, B = 1))
        c = B._hmm_coefs(h3)
        rng = Random.Xoshiro(5)
        h3 = B._hmm_build([0.2, 0.3, 0.5], 0.3 .* randn(rng, size(c.A)), randn(rng, size(c.B)), 366)
        r3 = B._relabel(h3, [3, 1, 2])
        @test SPSM.curve(r3, :A) ≈ SPSM.curve(h3, :A)[[3, 1, 2], [3, 1, 2], :]
    end

    @testset "learned regimes reproduce the legacy HMM fit (L1)" begin
        init = SPSM.SmoothARPeriodicHMM(Float64.(ref["init"]["a"]), nestedarray(ref["init"]["theta_A"]),
            nestedarray(ref["init"]["theta_B"]), 366)
        src = Regimes(K = 2, init = init, em = (maxiter = 1000, tol = 1e-8, robust = true))
        R, idx = B.fit_regimes(src, wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        @test idx == 2:N && R.K == 2 && R.pathdates == dts[2:end]
        c = B._hmm_coefs(R.hmm)
        @test isapprox(c.A, θA; rtol = 1e-6, atol = 1e-8)
        @test isapprox(c.B, θB; rtol = 1e-6, atol = 1e-8)
        @test isapprox(B._hmm_a(R.hmm), Float64.(ref["a"]); atol = 1e-6)
        zhat = CSV.File(joinpath(FIX, "hmm_viterbi.csv")).z_hat
        @test R.path == zhat && R.fullpath == zhat
        @test R.owns_occurrence && R.history.converged && R.history.iterations > 10
        @test isapprox(R.loglikelihood, last(Float64.(ref["logtots"])); rtol = 1e-6)
        @test R.dof > 0 && R.selection === nothing && R.A ≈ SPSM.curve(R.hmm, :A)
        # the learned regimes are the wetter first
        p = B._hmm_p(R.hmm)
        @test mean(p[1, :, 1, :]) > mean(p[2, :, 1, :])
        # from=:data keeps the occurrence apart from the regimes
        R2, _ = B.fit_regimes(Regimes(K = 2, init = init, em = (maxiter = 3, tol = 1e-8, robust = true)), wd, (;),
            :RR => Rain(occurrence = Occurrence(from = :data)); seed = 1, solver = LBFGS())
        @test !R2.owns_occurrence
    end

    @testset "learned regimes are ordered by wetness" begin
        dry_first = B._relabel(fixture_hmm, [2, 1])
        src = Regimes(K = 2, init = dry_first, em = (maxiter = 20, tol = 1e-8, robust = true))
        R, _ = B.fit_regimes(src, wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        p = B._hmm_p(R.hmm)
        @test mean(p[1, :, 1, :]) > mean(p[2, :, 1, :])
        R0, _ = B.fit_regimes(Regimes(K = 2, init = dry_first, order_by = :none, em = (maxiter = 20, tol = 1e-8, robust = true)),
            wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        p0 = B._hmm_p(R0.hmm)
        @test mean(p0[1, :, 1, :]) < mean(p0[2, :, 1, :])
        # the Viterbi path of the relabelled model is the path of the other labelling, relabelled
        @test R.path == 3 .- R0.path
    end

    @testset "errors of learned regimes" begin
        @test_throws ArgumentError B.fit_regimes(Regimes(K = 2), wd, (;), nothing; seed = 1)
        @test_throws ArgumentError B.fit_regimes(Regimes(K = 2, init = SPSM.SmoothARPeriodicHMM(3, 3, 366; memory = 1,
            season = (A = 1, B = 1))), wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        @test_throws ArgumentError B.fit_regimes(Regimes(K = 2, init = SPSM.SmoothARPeriodicHMM(2, 3, 366; memory = 2,
            season = (A = 1, B = 1))), wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        @test_throws ArgumentError B.fit_regimes(Regimes(K = 2), wd, (;),
            :RR => Rain(occurrence = Occurrence(season = Monthly())); seed = 1, solver = LBFGS())
    end

    @testset "K selection by BIC" begin
        src = Regimes(K = 2:3, init = SPSM.SliceEM([0], 1, 0.8), em = (maxiter = 15, tol = 1e-3, robust = true))
        R, idx = B.fit_regimes(src, wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        @test R.selection isa Vector && [s.K for s in R.selection] == [2, 3]
        @test R.K == R.selection[argmin([s.bic for s in R.selection])].K
        @test all(s -> s.bic ≈ -2 * s.loglikelihood + s.dof * log(N - 1), R.selection)
        @test R.K in (2, 3) && size(R.A) == (R.K, R.K, 366) && length(R.path) == N - 1
        # the selected K keeps the starts of the spec
        sel = B._with_selected_K(ProductGenerator(Regimes(K = 2:3, starts = 2); RR = Rain()), R)
        @test B.product(sel).regimes.K == R.K && B.product(sel).regimes.starts == 2
    end

    @testset "random starts: the best of several independent fits" begin
        em = (maxiter = 15, tol = 1e-3, robust = true)
        init = SPSM.SliceEM([0], 1, 0.8)
        R1, _ = B.fit_regimes(Regimes(; K = 2, init, em), wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        src3 = Regimes(; K = 2, init, em, starts = 3)
        R3, _ = B.fit_regimes(src3, wd, (;), :RR => Rain(); seed = 1, solver = LBFGS())
        # the starts are drawn in turn from the stream of the fit, so the first is the fit of one start
        Y = Matrix{Bool}(Matrix{Float64}(wd[:RR]) .> 0)
        Ypast, Yfit = Y[:, 1:1], Y[:, 2:end]
        n2t = [SWGC.period_index(SWGC.Leap366(), d) for d in dts[2:end]]
        rng = SWGC.stream(1, :fit, "regimes/K=2")
        fits = [B._fit_hmm(B._regimes_start(rng, src3, 2, 3, 366, 1, Occurrence(), Yfit, n2t, Ypast), Yfit; n2t,
            past = (; Y = Ypast), solver = LBFGS(), em...) for _ in 1:3]
        ℓs = SWGC.loglikelihood.(fits)
        @test length(unique(ℓs)) > 1    # the starts differ
        @test R1.loglikelihood ≈ ℓs[1] rtol = 1e-12
        @test R3.loglikelihood ≈ maximum(ℓs) rtol = 1e-12
        @test R3.loglikelihood >= R1.loglikelihood
    end
end
