correlation_of(g, v, k) = SWGC.correlation(g, v; regime = k)

@testset "fitted generators: read-outs, information criteria and persistence" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    dts = collect(dates(wd))
    N = length(dts)
    ref = readfix("hmm_occurrence.json")
    hmm = SPSM.SmoothARPeriodicHMM(Float64.(ref["a"]), nestedarray(ref["theta_A"]), nestedarray(ref["theta_B"]), 366)
    frozen = Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "3"])
    spec = ProductGenerator(frozen; RR = Rain(), TX = Temperature(), TN = Difference(:TX))
    g = SWGC.fit(spec, wd; solver = LBFGS(), seed = 7, verbose = false)
    # the same generator with learned regimes
    gl = SWGC.fit(ProductGenerator(Regimes(K = 2); RR = Rain(amount = nothing, dependence = nothing)), wd,
        TwoStage(regimes = BaumWelch(init = hmm, maxiter = 8, tol = 1e-3, robust = true)); solver = LBFGS(), seed = 1,
        verbose = false)
    prm = SWGC.params(g)
    @test prm.order == [:RR, :TX, :TN] && SWGC.nregimes(g) == 2
    # the resolved algorithm has every default filled in, and refits to the same generator
    @test SWGC.fitalgorithm(g) == TwoStage(RR = (occurrence = OccurrenceFit(), amount = MixtureEM(), dependence = PairwiseRank()),
        TX = (dynamics = AR1Fit(), dependence = PearsonResiduals()), TN = MaximumLikelihood())
    @test SWGC.fitalgorithm(gl) == TwoStage(regimes = BaumWelch(init = hmm, maxiter = 8),
        RR = (occurrence = OccurrenceFit(), amount = nothing, dependence = nothing))
    gl0 = SWGC.fit(SWGC.spec(gl), wd, SWGC.fitalgorithm(gl); solver = LBFGS(), seed = 1, verbose = false)
    @test SWGC.fitalgorithm(gl0) == SWGC.fitalgorithm(gl)
    @test SWGC.fitinfo(gl0).likelihood == SWGC.fitinfo(gl).likelihood && SWGC.decode(gl0).regime == SWGC.decode(gl).regime
    @test SWGC.transitions(gl0) == SWGC.transitions(gl)
    @test SWGC.simulated_variables(g) == [:RR, :TX, :TN]

    @testset "curves" begin
        c = curve(g, :TX, :μ; station = "2")
        @test c == prm.blocks.TX.θ.μ[:, :, 2] && size(c) == (2, 366)
        @test curve(g, :TX, :σ; station = 3, regime = 1) == prm.blocks.TX.θ.σ[1, :, 3]
        @test curve(g, :RR, :p; station = "1") == prm.blocks.RR.θ.occurrence.P[:, 1, 1, :]
        @test curve(g, :RR, :p; station = "1", h = 2, regime = 2) == prm.blocks.RR.θ.occurrence.P[2, 1, 2, :]
        @test curve(g, :RR, :α; station = "1") == permutedims(prm.blocks.RR.θ.expmix[1][1, :, :, 1])
        @test curve(g, :RR, :θ; station = "1", component = 2, regime = 1) == prm.blocks.RR.θ.expmix[2][2, :, 1, 1]
        @test curve(g, :TN, :α; station = "1") == prm.blocks.TN.θ.shape[:, :, 1]
        @test curve(g, :TN, :θ; station = "1") == prm.blocks.TN.θ.scale[:, :, 1]
        @test curve(g, :TN, :ρ; station = "2", regime = 2) == prm.blocks.TN.θ.ρ[2, :, 2]
        # the curves are those of the fitted models
        @test isapprox(curve(g, :TX, :ρ; station = "1"), SPSM.curve(prm.blocks.TX.θ.models[1], :ρ))
        for (f, msg) in ((() -> curve(g, :TX, :ρ; station = "9"), "no station"), (() -> curve(g, :TX, :x; station = "1"), "μ, :ρ, :σ"),
                         (() -> curve(g, :TX, :μ; station = "1", regime = 3), "1:2"),
                         (() -> curve(g, :RR, :p; station = "1", h = 3), "1:2"),
                         (() -> curve(g, :RR, :α; station = "1", component = 3), "1:2"),
                         (() -> curve(g, :QQ, :μ; station = "1"), "QQ"))
            err = try f(); nothing catch e; e end
            @test err isa ArgumentError && occursin(msg, err.msg)
        end
        @test_throws ArgumentError curve(g, :TX, :μ; station = "1", history = true)
    end

    @testset "correlation" begin
        @test correlation_of(g, :RR, 1) == prm.blocks.RR.θ.dependence.used[1]
        @test correlation_of(g, :RR, 2) == Matrix(1.0I, 3, 3)             # the driest regime is independent
        @test correlation_of(g, :TX, 2) == prm.blocks.TX.θ.dependence.estimated[2]
        for f in (() -> SWGC.correlation(g, :RR), () -> SWGC.correlation(g, :TN; regime = 1), () -> SWGC.correlation(g, :TX; regime = 3),
                  () -> SWGC.correlation(g, :TX; regime = 1.5))
            @test_throws ArgumentError f()
        end
    end

    @testset "information criteria by component" begin
        bb = SWGC.bic(g; by = :components)
        @test keys(bb) == (:RR, :TX, :TN)
        for name in (:RR, :TX, :TN)
            fb = prm.blocks[name]
            @test bb[name] ≈ -2fb.loglik + fb.dof * log(fb.nobs)
        end
        @test SWGC.aic(g; by = :TX) ≈ -2prm.blocks.TX.loglik + 2prm.blocks.TX.dof
        @test SWGC.aicc(g; by = :TX) > SWGC.aic(g; by = :TX)
        @test SWGC.bic(g) ≈ sum(bb)
        @test SWGC.loglikelihood(g) ≈ sum(fb.loglik for fb in values(prm.blocks))
        @test all(t -> t.objective === :conditional && t.numerics === :exact, SWGC.fitinfo(g).likelihood)
        @test_throws ArgumentError SWGC.bic(g; by = :other)
        @test_throws ArgumentError SWGC.icl(g)
        # with learned regimes the marginal likelihood of the regimes is a term of its own, which a total cannot add
        R = SWGC.params(gl).regimes
        bl = SWGC.bic(gl; by = :components)
        @test keys(bl) == (:regimes, :RR) && bl.regimes ≈ -2 * R.loglikelihood + R.dof * log(N - 1)
        @test SWGC.fitinfo(gl).likelihood.regimes.objective === :marginal
        err = try SWGC.loglikelihood(gl) catch e e end
        @test err isa ArgumentError && occursin("by = :components", err.msg)
        @test_throws ArgumentError SWGC.bic(gl)
        # the ICL of the regimes, from the joint log-likelihood of the rain occurrence and the decoded path
        Y = Matrix{Bool}(Matrix{Float64}(wd[:RR]) .> 0)
        n2t = [SWGC.period_index(SWGC.calendar(wd), d) for d in dts[2:end]]
        ccl = SPSM.complete_loglikelihood(R.hmm, Y[:, 2:end], Y[:, 1:1], R.path; n2t)
        @test SWGC.icl(gl) ≈ ccl - R.dof * log(N - 1) / 2
        @test ccl < R.loglikelihood
    end

    @testset "decode with data" begin
        dl = SWGC.decode(gl)
        @test SWGC.decode(gl, wd).regime == dl.regime && SWGC.decode(gl, wd).DATE == dl.DATE
        @test SWGC.decode(gl, wd; method = :viterbi).regime == dl.regime
        # on a table of the same data, stations in another order
        tbl = (DATE = vcat((dts for _ in 1:3)...), STAID = repeat([3, 1, 2], inner = N),
            RR = vcat((Float64.(wd[:RR][s, :]) for s in (3, 1, 2))...))
        @test SWGC.decode(gl, tbl).regime == dl.regime
        # a frozen path decoded with the reused emissions follows the data
        d = SWGC.decode(g, wd)
        @test length(d.regime) == N - 1 && all(in(1:2), d.regime) && d.DATE == dts[2:end]
        @test mean(d.regime .== z[2:end]) > 0.7
        # shorter data: the first days are the lag
        @test SWGC.decode(g, wd[dts[11]:Day(1):dts[end]]).regime == d.regime[11:end] ||
              mean(SWGC.decode(g, wd[dts[11]:Day(1):dts[end]]).regime .== d.regime[11:end]) > 0.99
        @test_throws ArgumentError SWGC.decode(g, wd; method = :posterior)
        @test_throws ArgumentError SWGC.decode(g, wd; method = :other)
        none = SWGC.fit(ProductGenerator(NoRegimes(); TX = Temperature()), wd; seed = 1, verbose = false)
        @test_throws ArgumentError SWGC.decode(none, wd)
        @test_throws ArgumentError SWGC.decode(none)
    end

    @testset "JSON round trip" begin
        io = IOBuffer()
        SWGC.save_generator(io, g)
        saved = String(take!(io))
        g2 = SWGC.load_generator(IOBuffer(saved))
        p2 = SWGC.params(g2)
        @test SWGC.spec(g2) == SWGC.spec(g) && SWGC.nregimes(g2) == 2 && p2.training === nothing
        @test SWGC.fitalgorithm(g2) == SWGC.fitalgorithm(g)
        @test p2.order == prm.order && p2.maxmemory == prm.maxmemory && SWGC.fitinfo(g2).likelihood == SWGC.fitinfo(g).likelihood
        @test SWGC.loglikelihood(g2) == SWGC.loglikelihood(g) && SWGC.dof(g2) == SWGC.dof(g) && SWGC.fitinfo(g2).seed == 7
        @test p2.regimes.path == prm.regimes.path && p2.regimes.A == prm.regimes.A && p2.regimes.clim == prm.regimes.clim
        @test p2.regimes.freq == prm.regimes.freq && p2.regimes.fullpath == prm.regimes.fullpath
        @test B._hmm_coefs(p2.regimes.hmm) == B._hmm_coefs(prm.regimes.hmm) && B._hmm_a(p2.regimes.hmm) == B._hmm_a(prm.regimes.hmm)
        for name in (:RR, :TX, :TN)
            @test p2.blocks[name].spec == prm.blocks[name].spec && p2.blocks[name].loglik == prm.blocks[name].loglik
            @test p2.blocks[name].dof == prm.blocks[name].dof && p2.blocks[name].nobs == prm.blocks[name].nobs
        end
        r1, r2 = prm.blocks.RR.θ, p2.blocks.RR.θ
        @test r2.occurrence.P == r1.occurrence.P && r2.occurrence.pwet == r1.occurrence.pwet && r2.occurrence.reused && r2.occurrence isa B.PeriodicOccurrenceParams
        @test r2.expmix == r1.expmix && r2.mixtures === nothing && r2.dependence.used == r1.dependence.used
        @test r2.dependence.independent == r1.dependence.independent && r2.dependence.by === r1.dependence.by
        @test B.factor(r2.dependence, 1) == B.factor(r1.dependence, 1)
        @test [SPSM.coef(m) for m in r2.amounts] == [SPSM.coef(m) for m in r1.amounts]
        a1, a2 = prm.blocks.TX.θ, p2.blocks.TX.θ
        @test a2.μ == a1.μ && a2.ρ == a1.ρ && a2.σ == a1.σ && a2.init == a1.init && a2.dependence.used == a1.dependence.used
        @test [SPSM.coef(m) for m in a2.models] == [SPSM.coef(m) for m in a1.models] && a2.nobs == a1.nobs
        d1, d2 = prm.blocks.TN.θ, p2.blocks.TN.θ
        @test d2.shape == d1.shape && d2.scale == d1.scale && d2.u == d1.u && d2.ρ == d1.ρ
        # the same simulation, whatever the threads
        past = wd[dts[end]:Day(1):dts[end]]
        days = Date(2007, 1, 1):Day(1):Date(2007, 12, 31)
        s1 = SWGC.simulate(g, days; nsim = 3, seed = 21, past)
        s2 = SWGC.simulate(g2, days; nsim = 3, seed = 21, past)
        for v in (:RR, :TX, :TN, :regime)
            @test s1[v] == s2[v]
        end
        @test all(s1[:TN] .< s1[:TX]) && all(s1[:RR] .>= 0)
        # readouts survive
        @test SWGC.decode(g2).regime == SWGC.decode(g).regime && curve(g2, :TX, :μ; station = "1") == curve(g, :TX, :μ; station = "1")
        @test SWGC.bic(g2; by = :components) == SWGC.bic(g; by = :components) && SWGC.transitions(g2) == SWGC.transitions(g)
        # a file, and a package that is not loaded
        path = tempname()
        SWGC.save_generator(path, g)
        @test SWGC.spec(SWGC.load_generator(path)) == SWGC.spec(g)
        rm(path)
        err = try SWGC.load_generator(IOBuffer(replace(saved, "StochasticWeatherGeneratorsBlocks.Rain" => "SomePackage.Rain"))); nothing catch e; e end
        @test err isa ArgumentError && occursin("load package", err.msg)
    end

    @testset "spatial regimes round-trip" begin
        rng = Random.Xoshiro(2)
        sp = SPSM.SmoothARPeriodicHMMSpatial(fill(0.5, 2), 0.5 .* randn(rng, 2, 1, 3), 0.8 .* randn(rng, 2, 3, 2, 3),
            randn(rng, 2, 3), 366, [0.0 1 2; 1 0 1; 2 1 0]; QMC_m = 5)
        rt = B._decode(SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(B._encode(sp))))))
        @test rt isa SPSM.SmoothARPeriodicHMMSpatial
        for name in (:A, :p, :R)
            @test isapprox(SPSM.curve(rt, name), SPSM.curve(sp, name); rtol = 1e-12)
        end
        @test rt.stored.QMC_m == 5 && rt.stored.h == sp.stored.h && rt.stored.a == sp.stored.a
    end

end
