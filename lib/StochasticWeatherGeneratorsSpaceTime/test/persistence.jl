@testset "persistence" begin
    cp = codepaper_field()
    (; h, truth) = cp
    D = size(h, 1)
    plain_roundtrip(x) = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x))))

    @testset "the specs" begin
        specs = [ConditionalField(), ConditionalField(lag = 3, ties = :jitter, resolution = 0.5, clamp = 1e-3),
            ConditionalField(truth), ConditionalField(truth; distances = h, lag = 2),
            ConditionalField(GneitingMatern; distances = h, ties = :jitter), PairwiseCensored(maxdist = 0.4, maxlag = 5,
                start = [300.0, 1.0, 0.7, 0.4, 0.3, 0.8], lower = [100.0, 0.1, 0.0, 0.0, 0.0, 0.1],
                upper = [900.0, 5.0, 1.0, 1.0, 5.0, 5.0], threshold_clamp = 5.0, maxiters = 7, nchunks = 4),
            ConditionalField(sampler = GibbsSampler()), ConditionalField(truth; lag = 2, sampler = GibbsSampler(sweeps = 5)),
            PairwiseCensored(), PairwiseCensored(maxdist = 3 // 5, σ² = 2.0), PairwiseCensored(maxdist = 0.25),
            PairwiseCensored(reltol = nothing), PairwiseCensored(reltol = 1e-8)]
        for s in specs
            @test plain_roundtrip(s) == s
        end
        @test plain_roundtrip(ForwardSampler()) === ForwardSampler() && plain_roundtrip(GibbsSampler(sweeps = 7)) === GibbsSampler(7)
        @test plain_roundtrip(ConditionalField(sampler = GibbsSampler(sweeps = 2))).sampler === GibbsSampler(2)
        @test plain_roundtrip(truth) === truth
        tree = SWGC.to_plain(ConditionalField())
        @test tree["_type"] == "StochasticWeatherGeneratorsSpaceTime.ConditionalField"
        @test tree["_package"] == "StochasticWeatherGeneratorsSpaceTime" && tree["_version"] == string(pkgversion(ST))
        # a rational fraction stays rational, a float stays a float
        @test plain_roundtrip(PairwiseCensored(maxdist = 3 // 5)).maxdist === 3 // 5 && plain_roundtrip(PairwiseCensored(maxdist = 0.25)).maxdist === 0.25
        # the structure of a spec to fit is a family name, and of a spec to freeze its parameters
        @test SWGC.to_plain(ConditionalField())["fields"]["structure"]["_type"] == "NamedTuple"
        @test plain_roundtrip(ConditionalField()).structure === GneitingMatern
        # a solver and a backend are written as placeholders, and a loaded estimator is not the one that was saved
        est = PairwiseCensored(solver = LBFGS(), adtype = Optimization.AutoForwardDiff())
        loaded = plain_roundtrip(est)
        @test loaded.solver == Blocks.Unsaved("LBFGS()") && loaded.adtype == Blocks.Unsaved("AutoForwardDiff()") && loaded != est
        @test SWGC.to_plain(PairwiseCensored(solver = LBFGS(m = 3)))["fields"]["solver"]["data"] == Any["LBFGS(…)"]
        @test plain_roundtrip(PairwiseCensored(solver = NelderMead())).solver == Blocks.Unsaved("NelderMead()")
        # a file that lacks a field
        tree = SWGC.to_plain(PairwiseCensored())
        delete!(tree["fields"], "nchunks")
        err = try SWGC.from_plain(tree) catch e e end
        @test err isa ArgumentError && occursin("lacks fields nchunks", err.msg)
        tree = SWGC.to_plain(ConditionalField())
        delete!(tree["fields"], "lag"); delete!(tree["fields"], "ties")
        err = try SWGC.from_plain(tree) catch e e end
        @test err isa ArgumentError && occursin("lacks fields lag, ties", err.msg)
        # an estimator written before `reltol` loads with the behaviour of the versions that lacked it
        tree = SWGC.to_plain(PairwiseCensored(maxiters = 7))
        delete!(tree["fields"], "reltol")
        @test SWGC.from_plain(tree) == PairwiseCensored(maxiters = 7, reltol = nothing)
        # a file with an invalid value is refused by the constructor
        tree = SWGC.to_plain(ConditionalField())
        tree["fields"]["ties"]["value"] = "rank"
        @test_throws ArgumentError SWGC.from_plain(tree)
        tree = SWGC.to_plain(ConditionalField(sampler = GibbsSampler()))
        tree["fields"]["sampler"]["fields"]["sweeps"] = 0
        err = try SWGC.from_plain(tree) catch e e end
        @test err isa ArgumentError && occursin("sweeps", err.msg)
    end

    @testset "the fitted field" begin
        θ = ST.ConditionalFieldParams(truth, h, 4; loglik = -123.5, converged = false, iterations = 17, npairs = (9, 24),
            start = [280.0, 2 / 3, 1.0, 0.5, 0.1, 0.5])
        θ2 = plain_roundtrip(θ)
        @test θ2 == θ && θ2.regressions == θ.regressions && θ2.structure === truth && θ2.npairs === (9, 24)
        @test θ2.loglik == -123.5 && !θ2.converged && θ2.iterations == 17 && θ2.distances == h && θ2.lag == 4
        # a loglikelihood that is not a number survives
        @test isnan(plain_roundtrip(ST.ConditionalFieldParams(truth, h, 2)).loglik)
        tree = SWGC.to_plain(θ)
        @test !haskey(tree["fields"], "regressions")
        delete!(tree["fields"], "start")
        err = try SWGC.from_plain(tree) catch e e end
        @test err isa ArgumentError && occursin("lacks fields start", err.msg)
        # the family is registered for the structure of a spec to fit
        @test Blocks.decode_field(Blocks.encode_field(GneitingMatern)) === GneitingMatern
    end

    @testset "a fitted generator" begin
        start = [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5]
        field = ConditionalField(GneitingMatern; ties = :jitter, sampler = GibbsSampler(sweeps = 1))
        alg = TwoStage(RR = (amount = field_margins_estimator(maxiters = 40),
            dependence = PairwiseCensored(solver = LBFGS(), maxiters = 3, start = start)))
        g = SWGC.fit(ProductGenerator(NoRegimes(); RR = Rain(amount = field_margins(), dependence = field)), cp.wd, alg; seed = 1,
            solver = LBFGS())
        θ = SWGC.params(g).blocks.RR.θ
        @test θ.dependence isa ST.ConditionalFieldParams
        io = IOBuffer()
        SWGC.save_generator(io, g)
        saved = String(take!(io))
        @test occursin("StochasticWeatherGeneratorsSpaceTime.ConditionalFieldParams", saved) && occursin("GneitingMatern", saved)
        g2 = SWGC.load_generator(IOBuffer(saved))
        θ2 = SWGC.params(g2).blocks.RR.θ
        @test θ2.dependence == θ.dependence && θ2.dependence.regressions == θ.dependence.regressions
        # the loaded generator simulates the same members, and reads out the same field
        sims = SWGC.simulate(g, 2005; nsim = 2, seed = 3)
        @test SWGC.simulate(g2, 2005; nsim = 2, seed = 3)[:RR] == sims[:RR] && any(>(0), sims[:RR])
        C = SWGC.correlation(g, :RR; lag = 2)
        @test C == ST.covariance(θ.dependence.structure, θ.dependence.distances, 2) && SWGC.correlation(g2, :RR; lag = 2) == C
        @test θ.dependence.distances ≈ h rtol = 1e-10     # the haversine distances of the coordinates, up to rounding
        # the solvers were not saved: the algorithm holds placeholders, and refitting asks for them
        @test SWGC.spec(g2).blocks.RR.dependence == field
        est2 = SWGC.fitalgorithm(g2).blocks.RR.dependence
        @test est2 isa PairwiseCensored && est2.solver == Blocks.Unsaved("LBFGS()") && est2.start == start
        refit = ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2), dependence = ConditionalField(GneitingMatern)))
        err = try SWGC.fit(refit, cp.wd, TwoStage(RR = (dependence = est2,)); seed = 1) catch e e end
        @test err isa ArgumentError && occursin("PairwiseCensored", err.msg) && occursin("not saved", err.msg) && occursin("LBFGS()", err.msg)
    end
end
