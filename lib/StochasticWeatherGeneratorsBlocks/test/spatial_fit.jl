# Learned spatial regimes: the fit through the engine, the relabelling, decoding, simulation and the resolve checks.

@testset "learned spatial regimes: fit" begin
    fd = fixture_data()
    wd = fd.wd
    D, T = 3, 366
    M = [0.0 80 150; 80 0 100; 150 100 0]
    sp = Spatial(range0 = 100.0, distances = M)
    bw = BaumWelch(init = SPSM.SliceEM([0], 1, 0.8), maxiter = 30, tol = 1e-3, robust = true)
    spem = SpatialEM(init = bw, QMC_m = 5, maxiter = 2, maxiters_R = 20)
    regs = Regimes(K = 2, order_by = :none, emission = sp)
    alg = TwoStage(regimes = spem)
    rain0 = Rain(amount = nothing, dependence = nothing)
    spec = ProductGenerator(regs; RR = rain0)
    g = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(spec, wd, alg; seed = 1, solver = LBFGS(),
        verbose = false)
    R = SWGC.params(g).regimes
    N = length(dates(wd))
    Y = Matrix{Bool}(Matrix{Float64}(wd[:RR]) .> 0)
    n2t = Int[SWGC.period_index(SWGC.Leap366(), d) for d in dates(wd)][2:end]

    @testset "the fitted regimes" begin
        @test R.hmm isa SPSM.SmoothARPeriodicHMMSpatial && R.K == 2 && R.source == regs
        @test SWGC.fitalgorithm(g).regimes == spem
        @test size(R.A) == (2, 2, T) && all(isapprox.(sum(R.A; dims = 2), 1))
        @test length(R.path) == N - 1 && all(in(1:2), R.path) && R.pathdates == collect(dates(wd))[2:end]
        h = R.history
        @test keys(h) == (:converged, :iterations, :loglikelihood, :complete_loglikelihood, :best_iteration, :logtots,
            :independent)
        @test h.iterations <= 2 && length(h.logtots) == h.iterations && h.best_iteration in 0:2
        @test h.independent isa NamedTuple && keys(h.independent) == (:converged, :iterations, :loglikelihood)
        @test h.loglikelihood == R.loglikelihood && isfinite(R.loglikelihood) && R.dof > 0
        @test R.owns_occurrence
        # the range of each regime over the year, from the initial 100 km
        Rcurve = SPSM.curve(R.hmm, :R)
        @test size(Rcurve) == (2, T) && all(>(0), Rcurve)
        lr = SWGC.fitinfo(g).likelihood.regimes
        @test (lr.objective, lr.numerics, lr.loglikelihood) === (:marginal, :mc, R.loglikelihood) && isfinite(SWGC.icl(g))
        @test SWGC.nregimes(g) == 2 && SWGC.transitions(g) == R.A && SWGC.regime_model(g) === R.hmm
        # the occurrence of the block is the spatial HMM, sampled by SPSM
        oc = g[:RO].occurrence
        @test oc isa B.DelegatedOccurrenceParams && oc.model === R.hmm && oc.loglik == 0.0
        @test size(oc.P) == (2, 3, 2, T) && oc.P == Array{Float64}(SPSM.curve(R.hmm, :p))
    end

    @testset "the fit is the independent HMM, the spatial start and the spatial EM (wiring)" begin
        Yfit, Ypast = Y[:, 2:end], Y[:, 1:1]
        # the calls of SPSM written out: the stream is used by the SliceEM start and then by the spatial EM
        rng2 = SWGC.stream(1, :fit, "regimes/K=2")
        init = B._regimes_start(rng2, regs, bw, 2, D, T, 1, Occurrence(), Yfit, n2t, Ypast)
        ind = SPSM.fit(SPSM.SeasonalFit, init, Yfit; n2t, past = (; Y = Ypast), solver = LBFGS(), maxiter = 30, tol = 1e-3,
            robust = true)
        c = B._hmm_coefs(ind.model)
        θR = [j == 1 ? log(100.0) : 0.0 for _ in 1:2, j in 1:3]
        start = SPSM.SmoothARPeriodicHMMSpatial(fill(0.5, 2), c.A, c.B, θR, T, M; QMC_m = 5, basis_A = ind.model.basis_A,
            basis_B = ind.model.basis_B, basis_R = SPSM.TrigBasis(T, 1))
        direct = SPSM.fit(SPSM.SeasonalFit, start, Yfit; n2t, past = (; Y = Ypast), solver = LBFGS(), maxiter = 2, tol = 1e-3,
            robust = false, tdist = 0.3, QMC_E = 1, maxiters_R = 20, rng = rng2)
        @test SPSM.coef(direct.model) == SPSM.coef(R.hmm) && direct.history.logtots == R.history.logtots
    end

    @testset "the direct fit of the loglikelihood after the EM" begin
        fin = SPSM.DirectLoglikelihood(maxiters = 5)
        chain = SWGC.Chain(spem, fin)
        gf = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(spec, wd, TwoStage(regimes = chain);
            seed = 1, solver = LBFGS(), verbose = false)
        Rf = SWGC.params(gf).regimes
        hf = Rf.history
        # the EM of the fit without finish, then the loglikelihood of the direct fit
        @test hf.iterations == R.history.iterations && hf.logtots[1:end-1] == R.history.logtots
        @test length(hf.logtots) == hf.iterations + 1 && hf.best_iteration == length(hf.logtots)
        @test hf.loglikelihood == hf.logtots[end] == Rf.loglikelihood && isfinite(Rf.loglikelihood)
        @test SPSM.coef(Rf.hmm) != SPSM.coef(R.hmm) && Rf.dof == R.dof
        @test size(Rf.A) == (2, 2, T) && all(isapprox.(sum(Rf.A; dims = 2), 1)) && all(in(1:2), Rf.path)
        # the wiring: the direct fit of SPSM after the EM of the same stream
        Yfit, Ypast = Y[:, 2:end], Y[:, 1:1]
        rng2 = SWGC.stream(1, :fit, "regimes/K=2")
        init = B._regimes_start(rng2, regs, bw, 2, D, T, 1, Occurrence(), Yfit, n2t, Ypast)
        ind = SPSM.fit(SPSM.SeasonalFit, init, Yfit; n2t, past = (; Y = Ypast), solver = LBFGS(), maxiter = 30, tol = 1e-3,
            robust = true)
        start = B._spatial_start(ind.model, 2, T, M, sp, spem, 1)
        direct = SPSM.fit(SPSM.SeasonalFit, start, Yfit; n2t, past = (; Y = Ypast), solver = LBFGS(), maxiter = 2, tol = 1e-3,
            robust = false, tdist = 0.3, QMC_E = 1, maxiters_R = 20, rng = rng2, finish = fin)
        @test SPSM.coef(direct.model) == SPSM.coef(Rf.hmm) && direct.history.logtots == hf.logtots

        # with `maxiter = 0` the direct fit replaces the EM, here from a spatial `init`
        chain0 = SWGC.Chain(SpatialEM(init = R.hmm, QMC_m = 5, maxiter = 0, maxiters_R = 20), fin)
        g0 = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(spec, wd, TwoStage(regimes = chain0);
            seed = 1, solver = LBFGS(), verbose = false)
        R0f = SWGC.params(g0).regimes
        @test R0f.history.iterations == 0 && length(R0f.history.logtots) == 1 && R0f.history.independent === nothing
        @test SPSM.coef(R0f.hmm) != SPSM.coef(R.hmm)
        # a fitted generator with a finish is saved and loaded with it
        io = IOBuffer()
        SWGC.save_generator(io, gf)
        g2 = SWGC.load_generator(IOBuffer(String(take!(io))))
        @test SWGC.fitalgorithm(g2).regimes == chain
        @test SWGC.params(g2).regimes.history.logtots == hf.logtots && SWGC.params(g2).regimes.path == Rf.path
    end

    @testset "another seed gives another fit" begin
        g3 = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(spec, wd, alg; seed = 2, solver = LBFGS(),
            verbose = false)
        @test SPSM.coef(SWGC.params(g3).regimes.hmm) != SPSM.coef(R.hmm)
    end

    @testset "a spatial init skips the independent fit" begin
        m = R.hmm
        alg1 = TwoStage(regimes = SpatialEM(init = m, QMC_m = 5, maxiter = 1, maxiters_R = 20))
        g1 = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(spec, wd, alg1; seed = 1, solver = LBFGS(),
            verbose = false)
        R1 = SWGC.params(g1).regimes
        @test R1.history.independent === nothing && R1.history.iterations <= 1
        # the HMM is rebuilt with the distances of the spec and the budget of the estimator
        @test R1.hmm.stored.QMC_m == 5 && R1.hmm.stored.h == M
        # a spatial init of another size is refused
        bad = SPSM.SmoothARPeriodicHMMSpatial(fill(1 / 3, 3), zeros(3, 2, 3), zeros(3, D, 2, 3), zeros(3, 3), T, M; QMC_m = 5)
        err = try SWGC.fit(spec, wd, TwoStage(regimes = SpatialEM(init = bad)); seed = 1, solver = LBFGS(),
            verbose = false) catch e e end
        @test err isa ArgumentError && occursin("init has 3 regimes", err.msg)
    end

    @testset "relabelling by wetness keeps the model" begin
        regsw = Regimes(K = 2, order_by = :wetness, emission = sp)
        gw = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(ProductGenerator(regsw; RR = rain0), wd, alg;
            seed = 1, solver = LBFGS(), verbose = false)
        Rw = SWGC.params(gw).regimes
        wetness(m) = [mean(SPSM.curve(m, :p)[k, :, 1, :]) for k in 1:2]
        @test issorted(wetness(Rw.hmm); rev = true)
        # the same fit as the unsorted one, with its regimes in the order of wetness
        perm = sortperm(wetness(R.hmm); rev = true)
        @test wetness(Rw.hmm) ≈ wetness(R.hmm)[perm] rtol = 1e-10
        @test SPSM.curve(Rw.hmm, :R) ≈ SPSM.curve(R.hmm, :R)[perm, :] rtol = 1e-10
        @test SPSM.curve(Rw.hmm, :A) ≈ SPSM.curve(R.hmm, :A)[perm, perm, :] rtol = 1e-10
        @test Rw.path == invperm(perm)[R.path]
        @test Rw.A ≈ R.A[perm, perm, :] rtol = 1e-10
    end

    @testset "relabel of a spatial HMM" begin
        rng = Random.Xoshiro(3)
        K, Dd = 3, 4
        h = [abs(i - j) * 50.0 for i in 1:Dd, j in 1:Dd]
        m = SPSM.SmoothARPeriodicHMMSpatial([0.2, 0.3, 0.5], 0.4 .* randn(rng, K, K - 1, 3), 0.5 .* randn(rng, K, Dd, 2, 3),
            [4.0 .+ 0.3 * randn(rng, K) 0.2 .* randn(rng, K, 2)], T, h; QMC_m = 7)
        for perm in ([2, 1, 3], [3, 1, 2], [1, 2, 3], [3, 2, 1])
            new = B._relabel(m, perm)
            @test new isa SPSM.SmoothARPeriodicHMMSpatial
            @test SPSM.curve(new, :A) ≈ SPSM.curve(m, :A)[perm, perm, :] rtol = 1e-10
            @test SPSM.curve(new, :p) ≈ SPSM.curve(m, :p)[perm, :, :, :] rtol = 1e-10
            @test SPSM.curve(new, :R) ≈ SPSM.curve(m, :R)[perm, :] rtol = 1e-10
            @test new.stored.a == m.stored.a[perm] && new.stored.h == h && new.stored.QMC_m == 7
            @test new.basis_A == m.basis_A && new.basis_B == m.basis_B && new.basis_R == m.basis_R
            @test B._relabel(new, invperm(perm)).stored.a ≈ m.stored.a
        end
    end

    @testset "decode and simulate" begin
        d = SWGC.decode(g)
        @test d.regime == R.path && length(d.regime) == N - 1
        dd = SWGC.decode(g, wd; rng = Random.Xoshiro(1))
        @test length(dd.regime) == N - 1 && all(in(1:2), dd.regime)
        @test SWGC.decode(g, wd; rng = Random.Xoshiro(1)).regime == dd.regime
        days = dates(wd)[end] + Day(1):Day(1):dates(wd)[end] + Day(60)
        past = wd[dates(wd)[end]:Day(1):dates(wd)[end]]
        s1 = SWGC.simulate(g, days; nsim = 3, seed = 5, past)
        @test size(s1[:RO]) == (3, 60, 3) && all(x -> x in (0.0, 1.0), s1[:RO]) && any(==(1.0), s1[:RO])
        @test SWGC.simulate(g, days; nsim = 3, seed = 5, past)[:RO] == s1[:RO]
        @test SWGC.simulate(g, days; nsim = 3, seed = 5, past, threads = false)[:RO] == s1[:RO]
        @test SWGC.simulate(g, days; nsim = 3, seed = 6, past)[:RO] != s1[:RO]
    end

    @testset "learned spatial regimes with amounts" begin
        rain = Rain(amount = Mixture(Exponential, 2))
        alga = TwoStage(regimes = spem, RR = MixtureEM(maxiter = 30, tol = 1e-3, robust = true))
        ga = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(ProductGenerator(regs; RR = rain), wd, alga;
            seed = 1, solver = LBFGS(), verbose = false)
        θ = ga[:RR]
        @test θ.occurrence isa B.DelegatedOccurrenceParams && SWGC.params(ga).regimes.owns_occurrence
        @test SPSM.coef(SWGC.params(ga).regimes.hmm) == SPSM.coef(R.hmm)
        sa = SWGC.simulate(ga, Date(2007, 1, 1):Day(1):Date(2007, 3, 1); nsim = 2, seed = 3)
        @test size(sa[:RR]) == (3, 60, 2) && all(>=(0), sa[:RR]) && any(>(0), sa[:RR])
        # with `from = :data` the occurrence is refitted given the regimes, with independent stations
        gd = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(spec, wd,
            TwoStage(regimes = spem, RR = OccurrenceFit(from = :data)); seed = 1, solver = LBFGS(), verbose = false)
        @test !(gd[:RO].occurrence isa B.DelegatedOccurrenceParams) && !SWGC.params(gd).regimes.owns_occurrence
        @test SPSM.coef(SWGC.params(gd).regimes.hmm) == SPSM.coef(R.hmm)
    end

    @testset "resolve checks the distances and the estimator" begin
        # no coordinates in the data and no distances in the spec
        err = try SWGC.fit(ProductGenerator(Regimes(K = 2, emission = Spatial()); RR = rain0), wd,
            TwoStage(regimes = SpatialEM(maxiter = 1)); seed = 1, solver = LBFGS(), verbose = false) catch e e end
        @test err isa ArgumentError && occursin("LAT", err.msg) && occursin("distances", err.msg)
        # distances of the wrong size
        err = try SWGC.fit(ProductGenerator(Regimes(K = 2, emission = Spatial(distances = [0.0 1.0; 1.0 0.0])); RR = rain0), wd;
            seed = 1, solver = LBFGS(), verbose = false) catch e e end
        @test err isa ArgumentError && occursin("3 stations", err.msg)
        @test_throws ArgumentError SWGC.resolve(ProductGenerator(Regimes(K = 2, emission = Spatial(distances = ones(2, 2) - I(2)));
            RR = rain0), wd)
        # a single station has no pair to tie
        wd1 = WeatherData((RR = Float64.(wd[:RR][1:1, :]),), dates(wd); stations = [7])
        err = try SWGC.resolve(ProductGenerator(Regimes(K = 2, emission = Spatial(distances = zeros(1, 1))); RR = rain0), wd1); nothing catch e; e end
        @test err isa ArgumentError && occursin("at least two stations", err.msg)
        # a monthly occurrence is not learned by regimes
        @test_throws ArgumentError SWGC.fit(ProductGenerator(regs; RR = Rain(occurrence = Occurrence(season = Monthly()),
            amount = nothing, dependence = nothing)), wd, alg; seed = 1, solver = LBFGS(), verbose = false)
        # the estimator of the regimes fits their emission
        for bad in (BaumWelch(), SpatialEM(maxiter = 0))
            err = try SWGC.fit(spec, wd, TwoStage(regimes = bad); seed = 1, solver = LBFGS(), verbose = false) catch e e end
            @test err isa ArgumentError
        end
        # the spec resolves when the distances are right
        @test SWGC.resolve(spec, wd) === spec
    end

    @testset "the number of threads does not change the fit" begin
        # `spatial_threads.jl` fits the `spec` of this testset with its seed and solver in a subprocess with another number of
        # threads and prints the digest of the fit; here is the digest of `g`
        c = SPSM.coef(R.hmm)
        here = hash((vec(Array{Float64}(c.A)), vec(Array{Float64}(c.B)), vec(Array{Float64}(c.R)), R.path, R.history.logtots))
        script = joinpath(@__DIR__, "spatial_threads.jl")
        cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) -t $(Threads.nthreads() == 1 ? 2 : 1) $script`
        out = read(pipeline(cmd; stderr = devnull), String)
        @test only(m.captures[1] for m in eachmatch(r"coef=(\d+)", out)) == string(here)
    end
end
