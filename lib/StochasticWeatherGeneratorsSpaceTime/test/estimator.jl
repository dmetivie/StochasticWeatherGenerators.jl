# The settings of PairwiseCensored that the multivariate field shares: the pair design, the conditioning and the start and
# bounds by name; the files written before them; the latent transform of the censored margins.

# a saved tree as written before `pairs`: the codepaper's start, bounds and conditioning in place of `nothing`
function as_old_file!(x, old)
    if x isa AbstractDict
        if get(x, "_type", nothing) == "StochasticWeatherGeneratorsSpaceTime.PairwiseCensored"
            f = x["fields"]
            delete!(f, "pairs")
            for k in ("start", "lower", "upper", "given")
                f[k] === nothing && (f[k] = old[k])
            end
        end
        foreach(v -> as_old_file!(v, old), values(x))
    elseif x isa AbstractVector
        foreach(v -> as_old_file!(v, old), x)
    end
    return x
end

@testset "PairwiseCensored settings" begin
    cp = codepaper_field()
    h = cp.h
    plain_roundtrip(x) = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x))))
    message(f) = try f(); "" catch e e isa ArgumentError ? e.msg : rethrow() end
    old = JSON.parse(JSON.json(SWGC.to_plain(PairwiseCensored(start = ST.COV_START, lower = ST.COV_LOWER, upper = ST.COV_UPPER,
        given = :occurrence))))["fields"]

    @testset "pair design, conditioning, start and bounds" begin
        e = PairwiseCensored()
        @test e.pairs === nothing && e.given === nothing && e.start === e.lower === e.upper === nothing
        @test ST._pair_design(e) === AllPairs() && ST._pair_design(PairwiseCensored(maxdist = 0.5)) === AllPairs(maxdist = 0.5)
        @test ST._maxdist(PairwiseCensored(pairs = AllPairs(maxdist = 1 // 2)), h) === maximum(h) / 2
        @test ST._maxdist(PairwiseCensored(pairs = AllPairs(maxdist = 0.3)), h) === ST._maxdist(PairwiseCensored(maxdist = 0.3), h)
        @test PairwiseCensored(pairs = SampledPairs(ncenters = 4)).pairs === SampledPairs(ncenters = 4)
        @test PairwiseCensored(pairs = AllPairs(), maxdist = 2 // 3).pairs === AllPairs()
        @test PairwiseCensored(given = :none).given === :none && PairwiseCensored(given = :occurrence).given === :occurrence
        @test e.bivariate_cdf === nothing && PairwiseCensored(bivariate_cdf = :genz).bivariate_cdf === :genz &&
              PairwiseCensored(bivariate_cdf = :tsay_ke).bivariate_cdf === :tsay_ke
        @test ConditionalField(estimator = PairwiseCensored(bivariate_cdf = :genz)).estimator.bivariate_cdf === :genz
        @test e.schedule === nothing && PairwiseCensored(schedule = :joint).schedule === :joint &&
              PairwiseCensored(schedule = :stepwise).schedule === :stepwise
        # a ConditionalField fits its parameters in one step
        @test ConditionalField(estimator = PairwiseCensored(schedule = :joint)).estimator.schedule === :joint
        @test occursin("schedule = :joint", message(() -> ConditionalField(estimator = PairwiseCensored(schedule = :stepwise))))
        # by name: some of the parameters, the others the codepaper's
        e = PairwiseCensored(start = (α = 0.9, c = 300), lower = (c = 250.0,), upper = [900.0, 10.0, 1.0, 1.0, 10.0, 10.0])
        @test e.start === (α = 0.9, c = 300.0) && e.lower === (c = 250.0,) && e.upper isa Vector{Float64}
        @test ST._gneiting_settings(e) == ([300.0, 2 / 3, 0.9, 0.5, 0.1, 0.5], [250.0, 0.1, 0.0, 0.0, 0.0, 0.1],
            [900.0, 10.0, 1.0, 1.0, 10.0, 10.0])
        @test ST._gneiting_settings(PairwiseCensored(start = [300.0, 1.0, 0.7, 0.4, 0.3, 0.8]))[1] == [300.0, 1.0, 0.7, 0.4, 0.3, 0.8]
        @test ConditionalField(estimator = e).estimator === e
        # a start by name for another structure is checked when the structure is known
        e = PairwiseCensored(start = (a₁ = 2.0, c_1 = 100.0))
        @test e.start == (a₁ = 2.0, c_1 = 100.0)
        @test occursin("parameters of a GneitingMatern are c, a, α, β, δ, ν", message(() -> ConditionalField(estimator = e)))
        @test occursin("start must lie within", message(() -> ConditionalField(estimator = PairwiseCensored(start = (c = 100.0,)))))
        @test occursin("lower must not exceed upper", message(() -> ConditionalField(estimator = PairwiseCensored(lower = (c = 2000.0,)))))
        # the estimator of a ConditionalField: given the occurrence, all the pairs within a distance
        @test ConditionalField(estimator = PairwiseCensored(given = :occurrence, pairs = AllPairs(maxdist = 0.5))) isa ConditionalField
        @test occursin("given = :occurrence", message(() -> ConditionalField(estimator = PairwiseCensored(given = :none))))
        @test occursin("AllPairs", message(() -> ConditionalField(estimator = PairwiseCensored(pairs = SampledPairs()))))
        # errors
        @test occursin("not both", message(() -> PairwiseCensored(pairs = AllPairs(), maxdist = 0.5)))
        @test occursin("not both", message(() -> PairwiseCensored(pairs = SampledPairs(), maxdist = 1 // 2)))
        for kw in ((pairs = :all,), (pairs = AllPairs,), (pairs = 3,), (given = :dry,), (given = "none",), (start = (c = NaN,),),
            (start = (c = true,),), (start = (c = "300",),), (lower = (c = Inf,),), (upper = [1.0, 2.0],), (start = (300.0,),),
            (start = [300.0, 1.0, 0.7, 0.4, 0.3, NaN],), (bivariate_cdf = :exact,), (bivariate_cdf = "genz",),
            (bivariate_cdf = :Genz,), (schedule = :both,), (schedule = "joint",), (schedule = :Joint,), (schedule = true,))
            @test_throws ArgumentError PairwiseCensored(; kw...)
        end
        @test occursin("bivariate_cdf must be nothing, :tsay_ke or :genz, got :exact",
            message(() -> PairwiseCensored(bivariate_cdf = :exact)))
        @test occursin("schedule must be nothing, :stepwise or :joint, got :both", message(() -> PairwiseCensored(schedule = :both)))
    end

    @testset "a design or a start by name fits as the codepaper's settings" begin
        fitted(est) = SWGC.params(SWGC.fit(cp.wd, ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2),
            copula = ConditionalField(GneitingMatern; lag = 2, estimator = est))); seed = 1)).blocks.RR.θ.copula
        θ = fitted(PairwiseCensored(maxdist = 0.4, start = [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5], lower = ST.COV_LOWER,
            solver = LBFGS(), maxiters = 3, given = :occurrence))
        θ2 = fitted(PairwiseCensored(pairs = AllPairs(maxdist = 0.4), start = (α = 0.9,), solver = LBFGS(), maxiters = 3))
        @test θ2 == θ && θ2.start == [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5] && θ.npairs == length.(ST._near_pairs(h, 0.4maximum(h)))
        # the bivariate normal cdf of a ConditionalField is Tsay and Ke's unless Genz's is asked for
        θ3 = fitted(PairwiseCensored(pairs = AllPairs(maxdist = 0.4), start = (α = 0.9,), solver = LBFGS(), maxiters = 3,
            bivariate_cdf = :tsay_ke))
        θ4 = fitted(PairwiseCensored(pairs = AllPairs(maxdist = 0.4), start = (α = 0.9,), solver = LBFGS(), maxiters = 3,
            bivariate_cdf = :genz))
        @test θ3 == θ && θ4.structure != θ.structure && isapprox(θ4.loglik, θ.loglik; rtol = 1e-2)
        # its fit is one step: schedule = :joint is its default
        @test fitted(PairwiseCensored(pairs = AllPairs(maxdist = 0.4), start = (α = 0.9,), solver = LBFGS(), maxiters = 3,
            schedule = :joint)) == θ
    end

    @testset "equality, printing and persistence" begin
        specs = [PairwiseCensored(), PairwiseCensored(pairs = AllPairs()), PairwiseCensored(pairs = AllPairs(maxdist = 1 // 2)),
            PairwiseCensored(pairs = AllPairs(maxdist = 0.3)), PairwiseCensored(pairs = SampledPairs(ncenters = 4, npartners = 3,
                scale = 50.0)), PairwiseCensored(start = (c = 300.0, ν = 0.7)), PairwiseCensored(start = (a₁ = 2.0, c_1 = 100.0)),
            PairwiseCensored(lower = (c = 100.0,), upper = [900.0, 5.0, 1.0, 1.0, 5.0, 5.0]), PairwiseCensored(given = :none),
            PairwiseCensored(given = :occurrence), PairwiseCensored(start = ST.COV_START),
            ConditionalField(estimator = PairwiseCensored(pairs = AllPairs(maxdist = 0.4), start = (β = 0.3,))),
            PairwiseCensored(bivariate_cdf = :genz), PairwiseCensored(bivariate_cdf = :tsay_ke),
            PairwiseCensored(pairs = SampledPairs(), given = :none, bivariate_cdf = :genz),
            ConditionalField(estimator = PairwiseCensored(bivariate_cdf = :genz)), PairwiseCensored(schedule = :joint),
            PairwiseCensored(schedule = :stepwise), PairwiseCensored(pairs = SampledPairs(), given = :none, schedule = :joint),
            ConditionalField(estimator = PairwiseCensored(schedule = :joint))]
        for s in specs
            @test plain_roundtrip(s) == s && hash(plain_roundtrip(s)) == hash(s)
            @test eval(Meta.parse(repr(s))) == s
        end
        @test allunique(specs)
        @test repr(PairwiseCensored()) == "PairwiseCensored()"
        @test repr(PairwiseCensored(pairs = SampledPairs(ncenters = 4), given = :none)) ==
              "PairwiseCensored(pairs = SampledPairs(ncenters = 4), given = :none)"
        @test repr(PairwiseCensored(start = (c = 300.0,))) == "PairwiseCensored(start = (c = 300.0,))"
        @test repr(PairwiseCensored(given = :none, bivariate_cdf = :genz)) ==
              "PairwiseCensored(given = :none, bivariate_cdf = :genz)"
        @test repr(PairwiseCensored(maxlag = 1, schedule = :joint)) == "PairwiseCensored(maxlag = 1, schedule = :joint)"
        # a file written before `bivariate_cdf` loads as `nothing`, and an invalid value is refused
        tree = SWGC.to_plain(PairwiseCensored(maxiters = 7, bivariate_cdf = :genz))
        @test SWGC.from_plain(JSON.parse(JSON.json(tree))) == PairwiseCensored(maxiters = 7, bivariate_cdf = :genz)
        tree["fields"]["bivariate_cdf"]["value"] = "exact"
        @test occursin("bivariate_cdf", message(() -> SWGC.from_plain(tree)))
        delete!(tree["fields"], "bivariate_cdf")
        @test SWGC.from_plain(tree) == PairwiseCensored(maxiters = 7)
        tree = SWGC.to_plain(ConditionalField(estimator = PairwiseCensored(bivariate_cdf = :genz)))
        delete!(tree["fields"]["estimator"]["fields"], "bivariate_cdf")
        @test SWGC.from_plain(tree) == ConditionalField()
        # likewise `schedule`
        tree = SWGC.to_plain(PairwiseCensored(maxiters = 7, schedule = :joint))
        @test SWGC.from_plain(JSON.parse(JSON.json(tree))) == PairwiseCensored(maxiters = 7, schedule = :joint)
        tree["fields"]["schedule"]["value"] = "both"
        @test occursin("schedule", message(() -> SWGC.from_plain(tree)))
        delete!(tree["fields"], "schedule")
        @test SWGC.from_plain(tree) == PairwiseCensored(maxiters = 7)
        @test PairwiseCensored(start = (c = 300.0,)) != PairwiseCensored(start = [300.0, 2 / 3, 1.0, 0.5, 0.1, 0.5])
        @test plain_roundtrip(PairwiseCensored(pairs = AllPairs(maxdist = 1 // 2))).pairs.maxdist === 1 // 2
        @test plain_roundtrip(AllPairs(maxdist = 0.3)) === AllPairs(maxdist = 0.3) && plain_roundtrip(AllPairs()) === AllPairs()
        @test plain_roundtrip(SampledPairs(npartners = 2)) === SampledPairs(npartners = 2)
        @test plain_roundtrip(SampledPairs(nstart = 3)) === SampledPairs(nstart = 3) && SampledPairs(nstart = 3) != SampledPairs()
        @test hash(SampledPairs(nstart = 3)) != hash(SampledPairs())
        # a saved design with an invalid value is refused by the constructor
        tree = SWGC.to_plain(SampledPairs())
        tree["fields"]["ncenters"] = 0
        @test occursin("ncenters", message(() -> SWGC.from_plain(tree)))
        tree = SWGC.to_plain(SampledPairs())
        tree["fields"]["nstart"] = 0
        @test occursin("nstart", message(() -> SWGC.from_plain(tree)))
        # a design written before `nstart` loads with one start, also inside an estimator
        tree = SWGC.to_plain(SampledPairs(ncenters = 4))
        delete!(tree["fields"], "nstart")
        @test SWGC.from_plain(tree) === SampledPairs(ncenters = 4, nstart = 1)
        tree = JSON.parse(JSON.json(SWGC.to_plain(PairwiseCensored(pairs = SampledPairs(npartners = 3), given = :none))))
        delete!(tree["fields"]["pairs"]["fields"], "nstart")
        @test SWGC.from_plain(tree) == PairwiseCensored(pairs = SampledPairs(npartners = 3, nstart = 1), given = :none)
    end

    @testset "the files written before pair designs" begin
        # the codepaper's start, bounds and conditioning were written as values: they load as the defaults
        tree = as_old_file!(JSON.parse(JSON.json(SWGC.to_plain(PairwiseCensored()))), old)
        @test !haskey(tree["fields"], "pairs") && tree["fields"]["start"] == old["start"]
        @test SWGC.from_plain(tree) == PairwiseCensored()
        tree = as_old_file!(JSON.parse(JSON.json(SWGC.to_plain(ConditionalField()))), old)
        @test SWGC.from_plain(tree) == ConditionalField()
        # other values are kept
        e = PairwiseCensored(maxdist = 0.4, start = [300.0, 1.0, 0.7, 0.4, 0.3, 0.8], lower = [100.0, 0.1, 0.0, 0.0, 0.0, 0.1],
            maxiters = 7)
        @test SWGC.from_plain(as_old_file!(JSON.parse(JSON.json(SWGC.to_plain(e))), old)) == e
        # a fitted generator loads and simulates as before
        start = [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5]
        field = ConditionalField(GneitingMatern; lag = 3, estimator = PairwiseCensored(solver = LBFGS(), maxiters = 3, start = start))
        g = SWGC.fit(cp.wd, ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2), copula = field)); seed = 1)
        io = IOBuffer()
        SWGC.save_generator(io, g)
        saved = String(take!(io))
        oldfile = JSON.json(as_old_file!(JSON.parse(saved), old))
        @test oldfile != saved && !occursin("\"pairs\"", oldfile)
        g2 = SWGC.load_generator(IOBuffer(oldfile))
        @test SWGC.params(g2).blocks.RR.θ.copula == SWGC.params(g).blocks.RR.θ.copula
        @test SWGC.simulate(g2, 2005; nsim = 2, seed = 3)[:RR] == SWGC.simulate(g, 2005; nsim = 2, seed = 3)[:RR]
        estimator = SWGC.spec(g2).blocks.RR.copula.estimator
        @test estimator == PairwiseCensored(solver = Blocks.Unsaved("LBFGS()"), maxiters = 3, start = start) &&
              estimator.lower === estimator.upper === estimator.given === nothing
    end

    @testset "the latent value of a censored margin" begin
        for p₀ in (0.0, 0.3, 0.9, 0.999), u in (1e-6, 0.01, 0.5, 0.99, 1 - 1e-6)
            z = ST.censored_latent(u, p₀)
            @test z === quantile(Normal(), p₀ + (1 - p₀) * clamp(u, 1e-6, 1 - 1e-6))
            @test z > quantile(Normal(), p₀) && isapprox(ST.censored_level(z, p₀), u; atol = 1e-9)
            @test ST.censored_level(z, p₀) === (cdf(Normal(), z) - p₀) / (1 - p₀)
        end
        for p₀ in (0.0, 0.3, 0.9), z in (-1.0, 0.5, 2.0, 4.0)
            z > quantile(Normal(), p₀) || continue
            @test ST.censored_latent(ST.censored_level(z, p₀), p₀) ≈ z rtol = 1e-9
        end
        # the level is clamped
        @test ST.censored_latent(0.0, 0.3) == ST.censored_latent(1e-6, 0.3) && ST.censored_latent(1.0, 0.3) == ST.censored_latent(1 - 1e-6, 0.3)
        @test ST.censored_latent(0.0, 0.3; clamp = 1e-3) == quantile(Normal(), 0.3 + 0.7 * 1e-3)
        @test isfinite(ST.censored_latent(1.0, 0.0)) && isapprox(ST.censored_level(quantile(Normal(), 0.3), 0.3), 0; atol = 1e-15)
        # the level of the field's amounts
        @test ST._level(0.7, 0.3) === ST.censored_level(0.7, 0.3) && ST._level(6.5, 1.0) === ST.censored_level(6.5, cdf(Normal(), 6.0))
    end
end
