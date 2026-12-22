# Persistence, read-outs and information criteria of spliced amounts and spatial regimes.

# a dependence of the amounts that is composite, keeps a correlation matrix and draws independent levels
struct _CorrParams
    C::Matrix{Float64}
end
struct _FitCompDep <: B.AbstractDependence end
B.amount_dependence(::_FitCompDep) = true
B.dependence_objective(::_FitCompDep) = :composite
B.fit_amount_dependence(::_FitCompDep, est, ctx, a) = _CorrParams([1.0 0.5; 0.5 1.0])
B.dependence_correlation(θ::_CorrParams; lag = 0, kw...) = lag == 0 ? θ.C : θ.C .* 0.5^lag
B.simulate_amount_levels!(rng, U, ::_FitCompDep, θ, s) = B.simulate_amount_levels!(rng, U, nothing, nothing, s)

@testset "amounts: persistence, read-outs and criteria" begin
    plain_roundtrip(x) = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x))))
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    T = 366

    @testset "distributions and losses as fields" begin
        @test B.encode_field(Uniform(0.1, 1.0)) == (distribution = "Uniform", params = [0.1, 1.0])
        @test B.decode_field(B.encode_field(Uniform(0.1, 1.0))) == Uniform(0.1, 1.0)
        e = EGPD(1.2, 3.0, 0.2)
        @test B.encode_field(e) == (distribution = "EGPD", params = [1.2, 3.0, 0.2])
        @test params(B.decode_field(B.encode_field(e))) == params(e)
        @test B.decode_field(B.encode_field(Bernoulli(0.3))) == Bernoulli(0.3)
        for D in (Uniform, EGPD, Bernoulli)
            @test B.decode_field(B.encode_field(D)) === D
        end
        err = try B.encode_field(truncated(Exponential(0.5), 0.1, 1.0)) catch e e end
        @test err isa ArgumentError && occursin("cannot be saved", err.msg)
        for c in (CurveTarget(:κ), CurveTarget(:ξ; target = 0.2, scale = 2.0, weights = :uniform))
            @test B.encode_field(c).additional_loss == "CurveTarget"
            @test B.decode_field(B.encode_field(c)) == c
            @test plain_roundtrip(MaximumLikelihood(additional_loss = c)) == MaximumLikelihood(additional_loss = c)
        end
    end

    @testset "spec round trip" begin
        direct = SPSM.DirectLoglikelihood(maxiters = 5, rounds = 2, emission = SPSM.FixedQMC(points = 50, seed = 3))
        mlfit = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), maxiters = 500, pooled_maxiters = 100,
            tolerance_scale = :mean, solve_kwargs = (g_abstol = 1e-6,),
            additional_loss = CurveTarget(:κ; target = 1.5, scale = 0.2, weights = :uniform))
        specs = Any[
            Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0),
            Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = (κ = 1, σ = 2, ξ = 0)); at = 1.0,
                weight = SeasonalProbability(season = 2)),
            mlfit, MaximumLikelihood(init = collect(Float64, 1:9)),
            Spliced(Uniform(0.2, 2.0), Seasonal(EGPD); at = 2.0),
            Seasonal(EGPD), SeasonalProbability(season = 3), Spatial(), Spatial(range0 = 250.0, season = 2),
            SpatialEM(tol = 1e-4, robust = true), Spatial(distances = [0.0 1.5 3.0; 1.5 0.0 2.0; 3.0 2.0 0.0]),
            Regimes(K = 3, emission = Spatial()), SpatialEM(maxiter = 3),
            SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood()), SWGC.Chain(SpatialEM(maxiter = 0), direct),
            Rain(amount = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0), dependence = nothing),
            ProductGenerator(Regimes(K = 2, emission = Spatial(range0 = 300.0)); RR = Rain(amount = Spliced(Uniform(0.1, 1.0), EGPD;
                at = 1.0), dependence = MultisiteGaussian(by = :pooled))),
            TwoStage(regimes = SWGC.Chain(SpatialEM(maxiter = 0), direct),
                RR = (amount = (tail = mlfit, weight = MaximumLikelihood()),)),
        ]
        for s in specs
            @test plain_roundtrip(s) == s
        end
        @test plain_roundtrip(LogitLeastSquares()) == LogitLeastSquares() && plain_roundtrip(MaximumLikelihood()) == MaximumLikelihood()
        # a solver is not saved: the placeholder names it, and it is saved again as it was
        s = MaximumLikelihood(solver = NelderMead(), adtype = B.ADTypes.NoAutoDiff())
        r = plain_roundtrip(s)
        @test r.solver == B.Unsaved("NelderMead()") && r.adtype == B.Unsaved("NoAutoDiff()")
        @test r != s && plain_roundtrip(r) == r
        @test plain_roundtrip(SpatialEM(solver = LBFGS())).solver == B.Unsaved("LBFGS()")
        @test plain_roundtrip(SpatialEM(solver = LBFGS(m = 3))).solver == B.Unsaved("LBFGS(…)")
        # a spatial HMM as `init` is saved with its data
        rng = Random.Xoshiro(3)
        K, D = 2, 3
        sp = SPSM.SmoothARPeriodicHMMSpatial([0.3, 0.7], 0.5 .* randn(rng, K, K - 1, 3), 0.8 .* randn(rng, K, D, 2, 3),
            [4.0 .+ randn(rng, K) 0.1 .* randn(rng, K, 2)], T, [0.0 1 2; 1 0 1; 2 1 0]; QMC_m = 7)
        r2 = plain_roundtrip(SpatialEM(init = sp))
        @test r2 == SpatialEM(init = sp) && r2.init.stored.QMC_m == 7 && r2.init.stored.h == sp.stored.h
        for name in (:A, :p, :R)
            @test SPSM.curve(r2.init, name) ≈ SPSM.curve(sp, name) rtol = 1e-12
        end
    end

    margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 1); at = 1.0)
    tailfit = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 100,
        additional_loss = CurveTarget(:κ))
    spec = ProductGenerator(NoRegimes(); RR = Rain(amount = margins))
    alg = TwoStage(RR = (occurrence = OccurrenceFit(from = :data), amount = (tail = tailfit,)))
    g = SWGC.fit(spec, wd, alg; seed = 1, solver = LBFGS(), verbose = false)
    days = Date(2007, 1, 1):Day(1):Date(2007, 4, 30)
    mixfit = TwoStage(RR = (occurrence = OccurrenceFit(from = :data), amount = MixtureEM(maxiter = 20, tol = 1e-3, robust = true)))
    @testset "a fitted generator round-trips and simulates the same" begin
        io = IOBuffer()
        SWGC.save_generator(io, g)
        saved = String(take!(io))
        g2 = SWGC.load_generator(IOBuffer(saved))
        θ, θ2 = g[:RR].θ.amounts, g2[:RR].θ.amounts
        @test θ2 isa B.SplicedParams && θ2.weight == θ.weight && θ2.tailcoef == θ.tailcoef && θ2.pooled === nothing
        @test θ2.fallback == θ.fallback && θ2.p == θ.p
        qs = [0.1, 0.5, 0.9, 0.999]
        @test size(θ2.laws) == size(θ.laws)
        @test all(quantile.(Ref(θ2.laws[1, t, s]), qs) == quantile.(Ref(θ.laws[1, t, s]), qs) for t in (1, 100, 366), s in 1:3)
        @test all(SPSM.coef(θ2.tails[k, s]) == SPSM.coef(θ.tails[k, s]) for k in 1:1, s in 1:3)
        @test B._marginal(g2[:RR], 2, 1, 200) == B._marginal(g[:RR], 2, 1, 200)
        @test SWGC.simulate(g2, days; nsim = 3, seed = 5)[:RR] == SWGC.simulate(g, days; nsim = 3, seed = 5)[:RR]
        @test SWGC.loglikelihood(g2) == SWGC.loglikelihood(g) && SWGC.dof(g2) == SWGC.dof(g)
        @test curve(g2, :RR, :κ; station = 2) == curve(g, :RR, :κ; station = 2)
        # the solver of the tail was not saved, so it cannot be fitted again until it is passed again
        @test SWGC.spec(g2) == SWGC.spec(g)
        @test SWGC.fitalgorithm(g2).blocks.RR.amount.tail.solver == B.Unsaved("NelderMead()")
        @test SWGC.fitalgorithm(g2).blocks.RR.amount.tail.additional_loss == CurveTarget(:κ)
        err = try SWGC.fit(SWGC.spec(g2), wd, SWGC.fitalgorithm(g2); seed = 1, solver = LBFGS(), verbose = false) catch e e end
        @test err isa ArgumentError && occursin("not saved", err.msg) && occursin("NelderMead()", err.msg)
        # saving it again keeps the placeholder
        io2 = IOBuffer()
        SWGC.save_generator(io2, g2)
        @test SWGC.fitalgorithm(SWGC.load_generator(IOBuffer(String(take!(io2))))).blocks.RR.amount.tail.solver ==
              B.Unsaved("NelderMead()")
    end

    @testset "curves of a spliced amount" begin
        θ = g[:RR].θ.amounts
        for name in (:κ, :σ, :ξ)
            c = curve(g, :RR, name; station = 2)
            @test size(c) == (1, T) && all(isfinite, c) && all(>(0), c)
            @test curve(g, :RR, name; station = 2, regime = 1) == vec(c)
        end
        k = curve(g, :RR, :κ; station = 2)
        @test k[1, :] ≈ [params(θ.laws[1, t, 2].tail)[1] for t in 1:T] rtol = 1e-12
        @test curve(g, :RR, :σ; station = 3)[1, 50] ≈ params(θ.laws[1, 50, 3].tail)[2] rtol = 1e-12
        @test curve(g, :RR, :ξ; station = 1)[1, 366] ≈ params(θ.laws[1, 366, 1].tail)[3] rtol = 1e-12
        sc = curve(g, :RR, :splice; station = 3)
        @test size(sc) == (1, T) && sc == θ.p[:, :, 3] && all(0 .< sc .< 1)
        @test curve(g, :RR, :splice; station = 3, regime = 1) == vec(sc)
        @test curve(g, :RR, :p; station = 1) == g[:RR].θ.occurrence.P[:, 1, 1, :]
        for par in (:α, :θ, :foo)
            err = try curve(g, :RR, par; station = 1) catch e e end
            @test err isa ArgumentError && occursin(":splice", err.msg) && occursin(":κ", err.msg)
        end
        @test_throws ArgumentError curve(g, :RR, :κ; station = 9)
        @test_throws ArgumentError curve(g, :RR, :κ; station = 1, regime = 2)
        # the law of the wet-day amounts, by period index or by date
        laws = θ.laws
        @test B.marginal(g, :RR; station = 2, t = 200) === laws[1, 200, 2]
        day = Date(2003, 7, 19)
        @test B.marginal(g, :RR; station = 3, regime = 1, t = day) === laws[1, SWGC.period_index(SWGC.Leap366(), day), 3]
        for bad in ((station = 9, t = 1), (station = 1, regime = 2, t = 1), (station = 1, t = 0), (station = 1, t = 367))
            @test_throws ArgumentError B.marginal(g, :RR; bad...)
        end
        # a mixture keeps its parameters
        gm = SWGC.fit(ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2))), wd, mixfit; seed = 1,
            solver = LBFGS(), verbose = false)
        @test size(curve(gm, :RR, :α; station = 1)) == (1, T)
        @test_throws ArgumentError curve(gm, :RR, :κ; station = 1)
    end

    @testset "the correlation of a dependence in time, and the composite likelihood" begin
        bg = SWGC.fit(ProductGenerator(NoRegimes(); RR = Rain(amount = margins, dependence = _FitCompDep())),
            wd[dates(wd)[1]:Day(1):dates(wd)[400]], alg; seed = 1, solver = LBFGS(), verbose = false)
        @test SWGC.fitalgorithm(bg).blocks.RR.dependence === nothing
        @test SWGC.fitinfo(bg).likelihood.RR.objective === :composite
        @test SWGC.correlation(bg, :RR) == [1.0 0.5; 0.5 1.0]
        @test SWGC.correlation(bg, :RR; lag = 2) == [1.0 0.5; 0.5 1.0] .* 0.25
        for f in (SWGC.bic, SWGC.aic, SWGC.aicc)
            err = try f(bg) catch e e end
            @test err isa ArgumentError && occursin("composite likelihood of RR", err.msg) && occursin("CLIC", err.msg)
        end
        err = try SWGC.bic(bg; by = :components) catch e e end
        @test err isa ArgumentError && occursin("composite", err.msg)
        # the Gaussian copula has no lag
        gg = SWGC.fit(ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2),
            dependence = MultisiteGaussian(by = :pooled))), wd, mixfit; seed = 1, solver = LBFGS(), verbose = false)
        @test SWGC.correlation(gg, :RR) == SWGC.correlation(gg, :RR; lag = 0) && size(SWGC.correlation(gg, :RR)) == (3, 3)
        err = try SWGC.correlation(gg, :RR; lag = 1) catch e e end
        @test err isa ArgumentError && occursin("not available", err.msg)
        @test isfinite(SWGC.bic(gg))
    end

    @testset "learned spatial regimes round-trip" begin
        M = [0.0 80 150; 80 0 100; 150 100 0]
        regs = Regimes(K = 2, emission = Spatial(range0 = 100.0, distances = M))
        salg = TwoStage(regimes = SpatialEM(init = BaumWelch(init = SPSM.SliceEM([0], 1, 0.8), maxiter = 30, tol = 1e-3,
                robust = true), QMC_m = 5, maxiter = 2, maxiters_R = 20, solver = LBFGS()),
            RR = MixtureEM(maxiter = 20, tol = 1e-3, robust = true))
        gs = @test_logs (:warn, r"weakly identified") match_mode = :any SWGC.fit(ProductGenerator(regs;
            RR = Rain(amount = Mixture(Exponential, 2))), wd, salg; seed = 1, solver = LBFGS(), verbose = false)
        io = IOBuffer()
        SWGC.save_generator(io, gs)
        g2 = SWGC.load_generator(IOBuffer(String(take!(io))))
        R, R2 = SWGC.params(gs).regimes, SWGC.params(g2).regimes
        @test R2.hmm isa SPSM.SmoothARPeriodicHMMSpatial && R2.K == 2 && R2.path == R.path
        for name in (:A, :p, :R)
            @test SPSM.curve(R2.hmm, name) ≈ SPSM.curve(R.hmm, name) rtol = 1e-12
        end
        @test R2.hmm.stored.QMC_m == 5 && R2.hmm.stored.h == M
        @test R2.A ≈ R.A rtol = 1e-12
        @test R2.history.logtots == R.history.logtots && R2.history.best_iteration == R.history.best_iteration
        @test R2.history.independent == R.history.independent
        @test SWGC.spec(g2) == SWGC.spec(gs) && SWGC.fitalgorithm(g2).regimes.solver == B.Unsaved("LBFGS()")
        @test SWGC.fitinfo(g2).likelihood.regimes.numerics === :mc && SWGC.fitinfo(g2).likelihood == SWGC.fitinfo(gs).likelihood
        @test SWGC.icl(g2) == SWGC.icl(gs) && isfinite(SWGC.icl(gs))
        @test SWGC.decode(g2).regime == SWGC.decode(gs).regime
        past = wd[dates(wd)[end]:Day(1):dates(wd)[end]]
        d2 = Date(2007, 1, 1):Day(1):Date(2007, 2, 15)
        @test SWGC.simulate(g2, d2; nsim = 2, seed = 4, past)[:RR] == SWGC.simulate(gs, d2; nsim = 2, seed = 4, past)[:RR]
        # the placeholder of the spatial solver must be replaced to fit again
        err = try SWGC.fit(SWGC.spec(g2), wd, SWGC.fitalgorithm(g2); seed = 1, solver = LBFGS(), verbose = false) catch e e end
        @test err isa ArgumentError && occursin("not saved", err.msg) && occursin("LBFGS()", err.msg)
    end
end
