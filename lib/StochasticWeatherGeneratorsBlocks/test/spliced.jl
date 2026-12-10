@testset "spliced amounts: laws and specs" begin
    # the show output evaluated again in a module that has the names of the package
    show_env = Module(:SplicedShowEnv)
    Core.eval(show_env, :(using StochasticWeatherGeneratorsBlocks, Distributions, Optim))
    roundtrip(x) = Core.eval(show_env, Meta.parse(repr(x)))

    @testset "EGPD" begin
        d = EGPD(1.2, 3.0, 0.2)
        @test d isa ContinuousUnivariateDistribution
        @test params(d) == (1.2, 3.0, 0.2)
        @test minimum(d) == 0.0 && maximum(d) == Inf
        @test insupport(d, 0.0) && insupport(d, 5.0) && !insupport(d, -1e-9)
        # F(y) = H(G(y)): the carrier is a rescaled truncated beta
        l, u = B.TBETA_SUPPORT
        H = (truncated(Beta(1.2, 1.2), l, u) - l) / (u - l)
        G = GeneralizedPareto(0.0, 3.0, 0.2)
        for y in (0.0, 0.3, 1.0, 4.0, 50.0)
            @test cdf(d, y) == cdf(H, cdf(G, y))
            @test logpdf(d, y) == logpdf(H, cdf(G, y)) + logpdf(G, y)
        end
        for q in (0.001, 0.01, 0.3, 0.5, 0.9, 0.999)
            @test cdf(d, quantile(d, q)) ≈ q rtol = 1e-10
        end
        @test quantile(d, 0.0) ≈ 0 atol = 1e-12
        @test quantile(d, 1.0) == Inf
        @test cdf(d, -1.0) == 0.0 && logpdf(d, -1.0) == -Inf
        # the density is the derivative of the cdf
        for y in (0.5, 2.0, 7.0)
            h = 1e-6 * y
            @test exp(logpdf(d, y)) ≈ (cdf(d, y + h) - cdf(d, y - h)) / 2h rtol = 1e-5
        end
        x = rand(Random.Xoshiro(1), d, 2000)
        @test all(>(0), x) && all(isfinite, x)
        @test isapprox(mean(cdf.(d, x)), 0.5; atol = 0.03)   # probability integral transform of its own draws
        @test rand(Random.Xoshiro(2), d) == rand(Random.Xoshiro(2), d)
        # κ = 1 is the generalized Pareto with the carrier uniform on [1/32, 1/2] rescaled to [0, 1]
        @test EGPD(1, 2.0, 0.1) isa EGPD
        @test_throws DomainError EGPD(-1.0, 1.0, 0.1)
    end

    @testset "SplicedDistribution: Uniform body" begin
        tail = EGPD(1.2, 3.0, 0.2)
        d = B.SplicedDistribution(0.3, Uniform(0.1, 1.0), tail, 1.0)
        @test minimum(d) == 0.1 && maximum(d) == Inf
        @test d isa ContinuousUnivariateDistribution
        # the formulas of the paper code, bit for bit
        paper_cdf(r) = r <= 1.0 ? 0.3 * clamp((r - 0.1) / (1.0 - 0.1), 0, 1) : 0.3 + (1 - 0.3) * cdf(tail, r - 1.0)
        paper_q(q) = q <= 0.3 ? 0.1 + (1.0 - 0.1) * q / 0.3 : 1.0 + quantile(tail, (q - 0.3) / (1 - 0.3))
        for r in (0.0, 0.05, 0.1, 0.55, 1.0, 1.0 + 1e-12, 1.5, 4.0, 20.0)
            @test cdf(d, r) == paper_cdf(r)
        end
        for q in (1e-9, 0.1, 0.3, 0.3 + 1e-12, 0.5, 0.9, 0.999999)
            @test quantile(d, q) == paper_q(q)
        end
        # the round trip at the precision of the quantile of the tail
        for r in (0.1, 0.25, 0.7, 0.999, 1.0)
            @test quantile(d, cdf(d, r)) ≈ r rtol = 1e-12
        end
        for r in (1.001, 1.5, 3.0, 12.0)
            @test quantile(d, cdf(d, r)) ≈ r rtol = 1e-9
        end
        # the cdf is continuous where the body ends and at the probability of the body
        @test cdf(d, 1.0) == 0.3
        @test cdf(d, nextfloat(1.0)) ≈ 0.3 atol = 1e-12
        @test quantile(d, 0.3) ≈ 1.0 rtol = 1e-15
        @test cdf(d, 0.1) == 0.0 && cdf(d, 0.0) == 0.0 && cdf(d, -3.0) == 0.0
        @test logpdf(d, 0.5) == log(0.3) + logpdf(Uniform(0.1, 1.0), 0.5)
        @test logpdf(d, 2.0) == log1p(-0.3) + logpdf(tail, 1.0)
        @test logpdf(d, 0.05) == -Inf
        # the density integrates to one, in the body and in the tail
        body_mass = sum(exp(logpdf(d, r)) * 0.9 / 1000 for r in range(0.1 + 0.45e-3, 1.0 - 0.45e-3; length = 1000))
        @test body_mass ≈ 0.3 rtol = 1e-9
        @test quantile(d, 0.999999) < Inf
        x = rand(Random.Xoshiro(3), d, 5000)
        @test all(>=(0.1), x)
        @test isapprox(mean(x .<= 1.0), 0.3; atol = 0.03)
    end

    @testset "SplicedDistribution: general body and extreme probabilities" begin
        tail = EGPD(1.0, 2.0, 0.1)
        body = truncated(Exponential(0.4), 0.1, 1.0)
        d = B.SplicedDistribution(0.5, body, tail, 1.0)
        for r in (0.1, 0.3, 0.8, 1.0, 1.7, 6.0)
            @test quantile(d, cdf(d, r)) ≈ r rtol = 1e-9
        end
        @test cdf(d, 0.1) == 0.0 && cdf(d, 1.0) ≈ 0.5
        # p = 1 puts the whole mass in the body; p = 0 in the tail
        d1 = B.SplicedDistribution(1.0, Uniform(0.1, 1.0), tail, 1.0)
        @test cdf(d1, 1.0) == 1.0 && quantile(d1, 0.999) ≈ 0.1 + 0.9 * 0.999
        d0 = B.SplicedDistribution(0.0, Uniform(0.1, 1.0), tail, 1.0)
        @test cdf(d0, 1.0) == 0.0 && quantile(d0, 0.5) == 1.0 + quantile(tail, 0.5)
        @test logpdf(d0, 2.0) == logpdf(tail, 1.0)
        # a probability close to 0 or 1 keeps the quantile finite for the levels the engine uses
        for p in (1e-12, 1 - 1e-12)
            dd = B.SplicedDistribution(p, Uniform(0.1, 1.0), tail, 1.0)
            @test isfinite(B._quantile(dd, 0.5)) && isfinite(B._quantile(dd, prevfloat(1.0)))
        end
    end

    @testset "Spliced specs" begin
        m = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)
        @test m.tail == Seasonal(EGPD) && m.weight == SeasonalProbability(season = 1) && m.at == 1.0
        m2 = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 3); at = 1)
        @test m2.at === 1.0 && m2.weight.season == 3
        m3 = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = (κ = 1, σ = 2, ξ = 0)); at = 1.0)
        @test m3.weight.season == 1
        @test Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0, weight = SeasonalProbability(season = 2, estimator = MaximumLikelihood())).weight.estimator ==
              MaximumLikelihood()
        @test B.has_additional_loss(Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; additional_loss = CurveTarget(:κ)); at = 1.0))
        @test !B.has_additional_loss(m)
        # the body must end at `at`, be positive, and `at` must be positive
        @test_throws ArgumentError Spliced(Uniform(0.1, 1.0), EGPD; at = 2.0)
        @test_throws ArgumentError Spliced(Uniform(-0.1, 1.0), EGPD; at = 1.0)
        # a Float32 body has the lower bound 0.10000000149 > 0.1: the amounts of 0.1 mm would fall below it
        @test_throws ArgumentError Spliced(Uniform(0.1f0, 1.0f0), EGPD; at = 1.0)
        @test_throws ArgumentError Spliced(Uniform(0.1, 1.0), EGPD; at = NaN)
        @test_throws UndefKeywordError Spliced(Uniform(0.1, 1.0), EGPD)
        @test_throws ArgumentError Spliced(Uniform(0.1, 1.0), 3; at = 1.0)
        @test_throws ArgumentError Spliced(Uniform(0.1, 1.0), Uniform(0, 1); at = 1.0)
        @test_throws ArgumentError Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0, weight = 0.3)
        @test_throws ArgumentError Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0, weight = LogitLeastSquares())
        # equality and hash are field-wise
        @test m == Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0) && hash(m) == hash(Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0))
        @test m != m2 && m != Spliced(Uniform(0.2, 1.0), EGPD; at = 1.0)
        @test m != Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; maxiters = 5); at = 1.0)
    end

    @testset "Seasonal specs" begin
        s = Seasonal(EGPD)
        @test s.season == 1 && s.init === nothing && s.solver === nothing && s.adtype === nothing && s.maxiters == 1000 &&
              s.pooled_maxiters === nothing && s.tolerance_scale === :sum && s.solve_kwargs == (;) && s.additional_loss === nothing
        @test Seasonal(EGPD; season = 2, init = (κ = 1.0, σ = 5.0, ξ = 0.8)).init == (κ = 1.0, σ = 5.0, ξ = 0.8)
        @test Seasonal(EGPD; init = [0, 1, 2, 3, 4, 5, 6, 7, 8]).init == Float64.(0:8)
        @test Seasonal(Gamma; season = (α = 1, θ = 2)).season == (α = 1, θ = 2)
        @test Seasonal(EGPD; maxiters = 2000, pooled_maxiters = 100).pooled_maxiters == 100
        @test Seasonal(EGPD; solver = NelderMead()).solver isa NelderMead
        @test_throws ArgumentError Seasonal(EGPD; season = -1)
        @test_throws ArgumentError Seasonal(EGPD; season = 1.5)
        @test_throws ArgumentError Seasonal(EGPD; season = (κ = 1,))
        @test_throws ArgumentError Seasonal(Gamma; season = (κ = 1, σ = 1))
        @test_throws ArgumentError Seasonal(EGPD; init = (κ = 1.0,))
        @test_throws ArgumentError Seasonal(EGPD; init = (κ = 1.0, σ = 5.0, ξ = "a"))
        @test_throws ArgumentError Seasonal(EGPD; init = 3.0)
        @test_throws ArgumentError Seasonal(EGPD; init = ["a"])
        @test_throws ArgumentError Seasonal(EGPD; maxiters = 0)
        @test_throws ArgumentError Seasonal(EGPD; maxiters = true)
        @test_throws ArgumentError Seasonal(EGPD; pooled_maxiters = 0)
        @test_throws ArgumentError Seasonal(EGPD; tolerance_scale = :total)
        @test_throws ArgumentError Seasonal(EGPD; solve_kwargs = Dict(:a => 1))
        # the shrinkage toward the pooled fit, which it needs
        @test s.shrinkage === 0.0 && s.harmonic_shrinkage === (;)
        sh = Seasonal(EGPD; season = 2, pooled_maxiters = 10, shrinkage = 1, harmonic_shrinkage = (ξ = 10,))
        @test sh.shrinkage === 1.0 && sh.harmonic_shrinkage === (ξ = 10.0,)
        @test Seasonal(EGPD; harmonic_shrinkage = (ξ = 0.0,)).harmonic_shrinkage == (ξ = 0.0,)   # no pull: no pooled fit needed
        for kw in ((shrinkage = 1.0,), (harmonic_shrinkage = (ξ = 1.0,),), (shrinkage = 1e-300,))
            err = try Seasonal(EGPD; kw...) catch e e end
            @test err isa ArgumentError && occursin("pooled_maxiters", err.msg)
        end
        for kw in ((shrinkage = -1.0,), (shrinkage = NaN,), (shrinkage = Inf,), (shrinkage = true,), (shrinkage = "1",),
                   (harmonic_shrinkage = (ζ = 1.0,),), (harmonic_shrinkage = (ξ = -1.0,),), (harmonic_shrinkage = (ξ = NaN,),),
                   (harmonic_shrinkage = [1.0],), (harmonic_shrinkage = (ξ = "1",),))
            @test_throws ArgumentError Seasonal(EGPD; pooled_maxiters = 10, kw...)
        end
        @test sh != Seasonal(EGPD; season = 2, pooled_maxiters = 10, shrinkage = 1) && hash(sh) != hash(Seasonal(EGPD; season = 2))
        # the weights of the coefficients [κ; σ; ξ], the constant of each first: those of the paper code
        n = 5
        @test B._shrinkage_weights(sh) == [fill(1.0, 2n + 1); fill(1.0 + 10.0, n - 1)]
        @test B._shrinkage_weights(Seasonal(EGPD; season = (κ = 0, σ = 1, ξ = 2), pooled_maxiters = 10, shrinkage = 0.5,
            harmonic_shrinkage = (σ = 2.0,))) == [0.5, 0.5, 2.5, 2.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        @test B._shrinkage_weights(Seasonal(EGPD; season = 2)) === nothing
        @test B._shrinkage_weights(Seasonal(EGPD; harmonic_shrinkage = (ξ = 0.0,))) === nothing
        @test B._shrinkage_weights(Seasonal(EGPD; season = 1, pooled_maxiters = 10, harmonic_shrinkage = (ξ = 3.0,))) ==
              [0, 0, 0, 0, 0, 0, 0, 3, 3]
        # a family without a `seasonal_family` declaration says how to add one
        err = try Seasonal(Uniform) catch e e end
        @test err isa ArgumentError && occursin("seasonal_family", err.msg)
        @test Seasonal(EGPD; season = 2) == Seasonal(EGPD; season = 2) && Seasonal(EGPD) != Seasonal(Gamma)
        @test Seasonal(EGPD; solver = NelderMead()) == Seasonal(EGPD; solver = NelderMead())
        @test Seasonal(EGPD; solver = LBFGS()) == Seasonal(EGPD; solver = LBFGS())
        @test hash(Seasonal(EGPD; solver = LBFGS())) == hash(Seasonal(EGPD; solver = LBFGS()))
        @test Seasonal(EGPD; solver = NelderMead()) != Seasonal(EGPD; solver = LBFGS()) && Seasonal(EGPD; solver = NelderMead()) != Seasonal(EGPD)
        # a Seasonal is not an amount by itself, and a Rain takes a Spliced
        err = try Rain(amount = Seasonal(EGPD)) catch e e end
        @test err isa ArgumentError && occursin("Spliced", err.msg)
        @test Rain(amount = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)).amount isa Spliced
        @test_throws ArgumentError Rain(amount = EGPD)
    end

    @testset "SeasonalProbability and estimators" begin
        @test SeasonalProbability().season == 1 && SeasonalProbability().estimator == MaximumLikelihood()
        @test SeasonalProbability().shrinkage === 0.0 && SeasonalProbability(shrinkage = 2).shrinkage === 2.0
        @test SeasonalProbability(season = 0, estimator = LogitLeastSquares()).estimator == LogitLeastSquares()
        @test_throws ArgumentError SeasonalProbability(season = -1)
        @test_throws ArgumentError SeasonalProbability(estimator = :ls)
        @test_throws ArgumentError SeasonalProbability(estimator = Seasonal)
        for bad in (-1.0, NaN, Inf, true, "1", nothing)
            @test_throws ArgumentError SeasonalProbability(shrinkage = bad)
        end
        # least squares has no shrinkage
        err = try SeasonalProbability(estimator = LogitLeastSquares(), shrinkage = 1.0) catch e e end
        @test err isa ArgumentError && occursin("MaximumLikelihood", err.msg)
        @test SeasonalProbability(estimator = LogitLeastSquares(), shrinkage = 0).shrinkage == 0.0
        @test SeasonalProbability(season = 2) == SeasonalProbability(season = 2) && SeasonalProbability(season = 2) != SeasonalProbability()
        @test SeasonalProbability(shrinkage = 1.0) != SeasonalProbability() && hash(SeasonalProbability(shrinkage = 1.0)) != hash(SeasonalProbability())
        @test LogitLeastSquares() == LogitLeastSquares() && LogitLeastSquares() != MaximumLikelihood()
    end

    @testset "CurveTarget" begin
        c = CurveTarget(:κ)
        @test c.name === :κ && c.target == 1.0 && c.scale == 0.1 && c.weights === :data
        @test CurveTarget(:σ; target = 2, scale = 1, weights = :uniform) ==
              CurveTarget(:σ; target = 2.0, scale = 1.0, weights = :uniform)
        @test_throws ArgumentError CurveTarget(:κ; scale = 0.0)
        @test_throws ArgumentError CurveTarget(:κ; scale = -1.0)
        @test_throws ArgumentError CurveTarget(:κ; scale = NaN)
        @test_throws ArgumentError CurveTarget(:κ; target = Inf)
        @test_throws ArgumentError CurveTarget(:κ; weights = :total)
        # weights = :data needs the observations, :uniform does not
        phi = (t, θ) -> (κ = fill(2.0, length(t)),)
        @test_throws ArgumentError c(phi, nothing, (; T = 4))
        @test CurveTarget(:κ; weights = :uniform)(phi, nothing, (; T = 4)) == 10.0
        @test B.has_additional_loss(Seasonal(EGPD; additional_loss = c))
        b = B.bind_loss(c, [1, 1, 2, 4], 4)
        @test b isa B._BoundCurveTarget && b.w == [0.5, 0.25, 0.0, 0.25]
        @test b(phi, nothing, (; T = 4)) == 10.0                           # Σ w (2 - 1)² / 0.1
        @test B.bind_loss(CurveTarget(:κ; weights = :uniform), [1], 4).w == fill(0.25, 4)
        @test B.bind_loss(identity, [1], 4) === identity
        @test B.bind_loss(c, Int[], 4).w == zeros(4)                       # no observation: no weight, no division by zero
    end

    @testset "show prints runnable code" begin
        specs = Any[
            Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0),
            Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0, weight = SeasonalProbability(season = 1)),
            Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2, init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(),
                maxiters = 10_000, pooled_maxiters = 5_000, additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1));
                at = 1.0, weight = SeasonalProbability(season = 2, estimator = LogitLeastSquares())),
            Spliced(truncated(Exponential(0.5), 0.1, 1.0), Seasonal(Gamma; season = (α = 1, θ = 2)); at = 1.0,
                weight = SeasonalProbability(estimator = MaximumLikelihood())),
            Seasonal(EGPD), Seasonal(EGPD; init = Float64.(0:8), tolerance_scale = :mean, solve_kwargs = (g_abstol = 1e-6,)),
            Seasonal(EGPD; adtype = nothing, solver = nothing), SeasonalProbability(), SeasonalProbability(season = 3),
            CurveTarget(:κ), CurveTarget(:ξ; target = 0.2, scale = 2.0, weights = :uniform),
            LogitLeastSquares(), MaximumLikelihood(),
            Rain(amount = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0), copula = nothing),
            Regimes(K = 3, emission = Spatial()), Regimes(emission = Spatial(R0 = 250.0, QMC_m = 10, tdist = 0.5, maxiter = 3,
                maxiters_R = 20, tol = 1e-4, QMC_E = 2, robust = true, season = 2)),
            Regimes(K = 2, emission = Spatial(distances = [0.0 1.5; 1.5 0.0])), Spatial(), Spatial(solver = LBFGS()),
            Regimes(K = 3, starts = 5), Regimes(K = 2:4, starts = 2, emission = nothing),
            Seasonal(EGPD; season = 2, pooled_maxiters = 50, shrinkage = 1.0, harmonic_shrinkage = (ξ = 10.0,)),
            Seasonal(EGPD; pooled_maxiters = 50, harmonic_shrinkage = (κ = 0.5, ξ = 2.0)),
            SeasonalProbability(season = 2, shrinkage = 3.0), SeasonalProbability(estimator = LogitLeastSquares()),
            Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2, pooled_maxiters = 50, shrinkage = 0.5); at = 1.0,
                weight = SeasonalProbability(season = 2, shrinkage = 0.5)),
        ]
        for x in specs
            @test roundtrip(x) == x
            @test hash(roundtrip(x)) == hash(x)
        end
        @test repr(Spatial()) == "Spatial()" && repr(Regimes(K = 4, emission = Spatial())) == "Regimes(emission = Spatial())"
        @test repr(Seasonal(EGPD)) == "Seasonal(EGPD)" && repr(CurveTarget(:κ)) == "CurveTarget(:κ)"
        @test repr(Regimes(starts = 5)) == "Regimes(starts = 5)" && repr(SeasonalProbability(shrinkage = 2.0)) ==
              "SeasonalProbability(shrinkage = 2.0)"
        @test repr(SeasonalProbability(estimator = LogitLeastSquares())) == "SeasonalProbability(estimator = LogitLeastSquares())"
        @test repr(Seasonal(EGPD; pooled_maxiters = 9, shrinkage = 1.0, harmonic_shrinkage = (ξ = 2.0,))) ==
              "Seasonal(EGPD; pooled_maxiters = 9, shrinkage = 1.0, harmonic_shrinkage = (ξ = 2.0,))"
        @test repr(Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)) == "Spliced(Uniform(0.1, 1.0), Seasonal(EGPD); at = 1.0)"
        # the weight is printed whenever it is not the one the tail implies, and when it is not the default
        @test !occursin("weight", repr(Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)))
        @test occursin("weight = SeasonalProbability()",
            repr(Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0, weight = SeasonalProbability())))
        # the weight a tail of degree 2 implies is not the default of SeasonalProbability, and is printed
        @test occursin("weight = SeasonalProbability(season = 2)",
            repr(Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0)))
        # a solver that is not the default of its type prints as a comment standing for `nothing`
        sp = Seasonal(EGPD; solver = LBFGS(m = 3))
        @test occursin("#= LBFGS(…) =# nothing", repr(sp))
        @test Meta.parse(repr(sp)) isa Expr
        @test repr(Seasonal(EGPD; solver = B.Unsaved("NelderMead()"))) == "Seasonal(EGPD; solver = Unsaved(\"NelderMead()\"))"
    end
end
