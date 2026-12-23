# The fit of the blocks with the posterior weights of the regimes: TwoStage(decode = Posterior()).

@testset "decode = Posterior()" begin
    @testset "the posteriors are those of the enumeration of every path" begin
        rng = Random.Xoshiro(5)
        for (K, N, T) in ((2, 4, 2), (3, 5, 3), (2, 1, 1))
            a = rand(rng, K) .+ 0.1; a ./= sum(a)
            A = rand(rng, K, K, T) .+ 0.05
            A ./= sum(A; dims = 2)
            LL = randn(rng, N, K) .* 3
            n2t = rand(rng, 1:T, N)
            γ = zeros(N, K)
            for path in Iterators.product(ntuple(_ -> 1:K, N)...)
                p = a[path[1]] * exp(LL[1, path[1]])
                for n in 2:N
                    p *= A[path[n-1], path[n], n2t[n-1]] * exp(LL[n, path[n]])
                end
                for n in 1:N
                    γ[n, path[n]] += p
                end
            end
            γ ./= sum(γ; dims = 2)
            @test B._posteriors(a, A, LL, n2t) ≈ γ
        end
        # a state of zero probability, and emissions of -Inf, stay finite where a path exists
        γ = B._posteriors([1.0, 0.0], cat([0.5 0.5; 0.5 0.5]; dims = 3), [0.0 -Inf; -Inf 0.0], [1, 1])
        @test γ == [1.0 0.0; 0.0 1.0]
    end

    fd = fixture_data()
    wd, z = fd.wd, fd.z
    N = length(z)

    @testset "the weights of a FitContext" begin
        W = fill(0.5, N, 2)
        ctx = B.FitContext(wd; name = :RR, z, K = 2, weights = W)
        @test B.weights(ctx) == W && B._soft(ctx) && B.hard_regimes(ctx) == z
        @test !B._soft(B.FitContext(wd; name = :RR, z, K = 2))
        for (bad, err) in ((fill(0.5, N, 3), DimensionMismatch), (fill(0.5, N - 1, 2), DimensionMismatch),
                           ([fill(1.5, N) fill(-0.5, N)], ArgumentError), (fill(0.4, N, 2), ArgumentError),
                           ([fill(NaN, N) fill(0.5, N)], ArgumentError), (fill(0.5, N), ArgumentError))
            @test_throws err B.FitContext(wd; name = :RR, z, K = 2, weights = bad)
        end
    end

    tail = Seasonal(EGPD; season = 1)
    te = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.3), solver = NelderMead(), maxiters = 150,
        additional_loss = CurveTarget(:κ))
    margins = Spliced(Uniform(0.1, 1.0), tail; at = 1.0)

    @testset "one-hot weights give the fit on the path" begin
        RR = Matrix{Float64}(wd[:RR])
        F = 2:N
        rb = Rain(amount = margins, dependence = nothing)
        for we in (MaximumLikelihood(), B.LogitLeastSquares())
            est = B._resolve_estimator(rb, (occurrence = OccurrenceFit(from = :data), amount = (tail = te, weight = we)), "RR")
            hard = B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS(), estimator = est)
            soft = B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS(), estimator = est,
                weights = Matrix{Float64}(B._onehot(z, 2)))
            sh, llh, nh, dh, _ = B._fit_amounts(margins, est.amount, hard, RR, F)
            ss, lls, ns, ds, _ = B._fit_amounts(margins, est.amount, soft, RR, F)
            @test isapprox(ss.weight, sh.weight; rtol = 1e-6) && isapprox(ss.tailcoef, sh.tailcoef; rtol = 1e-6)
            @test lls ≈ llh rtol = 1e-8
            @test ns == nh && ds == dh && ss.fallback == sh.fallback
        end
    end

    gen = ProductGenerator(Regimes(K = 2); RR = Rain(amount = margins, dependence = nothing))
    short = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.3), solver = NelderMead(), maxiters = 60)
    alg = TwoStage(regimes = BaumWelch(starts = 1), decode = B.Posterior(), RR = (amount = (tail = short,),))

    @testset "the algorithms it refuses" begin
        @test TwoStage(decode = B.Posterior()).decode === B.Posterior()
        @test_throws ArgumentError TwoStage(decode = :posterior)
        refused = (ProductGenerator(Regimes(K = 2); RR = Rain(amount = margins)),
                   ProductGenerator(Regimes(K = 2); RR = Rain(dependence = nothing)),
                   ProductGenerator(Regimes(K = 2); RR = Rain(occurrence = Occurrence(season = Monthly()),
                       amount = margins, dependence = nothing)),
                   ProductGenerator(Regimes(K = 2); RR = Rain(amount = Spliced(Uniform(0.1, 1.0), tail; at = 1.0,
                       pool = B.NearestSites()), dependence = nothing)),
                   ProductGenerator(NoRegimes(); RR = Rain(amount = margins, dependence = nothing)),
                   ProductGenerator(Regimes(K = 2); RR = Rain(amount = margins, dependence = nothing),
                       TX = Variable(Normal)))
        for g in refused
            a = g.blocks.RR.amount isa Spliced ? TwoStage(decode = B.Posterior(), RR = (amount = (tail = te,),)) :
                TwoStage(decode = B.Posterior())
            err = try SWGC.resolve_algorithm(g, a, wd) catch e e end
            @test err isa ArgumentError && occursin("Posterior()", err.msg)
        end
        @test_throws ArgumentError SWGC.resolve_algorithm(gen, TwoStage(decode = B.Posterior(),
            RR = (occurrence = OccurrenceFit(from = :data), amount = (tail = te,))), wd)
        @test SWGC.resolve_algorithm(gen, alg, wd).decode === B.Posterior()
    end

    @testset "a fit with posterior weights" begin
        g = SWGC.fit(gen, wd, alg; seed = 2, solver = LBFGS())
        hard = SWGC.fit(gen, wd, TwoStage(regimes = BaumWelch(starts = 1), RR = (amount = (tail = short,),)); seed = 2,
            solver = LBFGS())
        # the same regimes and occurrence; the amounts differ, and every cell has a fit
        @test SWGC.decode(g).regime == SWGC.decode(hard).regime
        sp, sh = g[:RR].amounts, hard[:RR].amounts
        @test sp.tailcoef != sh.tailcoef && all(isfinite, sp.tailcoef) && all(isfinite, sp.weight)
        @test SWGC.fitalgorithm(g).decode === B.Posterior()
        terms = SWGC.loglikelihood(g; by = :components)
        @test terms.RR isa Real
        @test SWGC._term(g, :RR).objective === :complete
        @test_throws ArgumentError SWGC.bic(g)
        # it simulates, and is saved and loaded with its algorithm
        sims = SWGC.simulate(g, Date(2001, 1, 1):Day(1):Date(2001, 3, 31); nsim = 2, seed = 1)
        @test all(>=(0), sims[:RR])
        path = tempname() * ".swg.json"
        SWGC.save_generator(path, g)
        g2 = SWGC.load_generator(path)
        @test SWGC.fitalgorithm(g2).decode === B.Posterior() && g2[:RR].amounts.tailcoef == sp.tailcoef
    end
end
