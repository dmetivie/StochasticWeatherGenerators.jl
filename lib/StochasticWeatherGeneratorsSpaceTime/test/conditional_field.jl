@testset "conditional_field" begin
    cp = codepaper_field()
    (; Y, z, n2t, h, pdry, truth) = cp
    D, N = size(Y)
    kws(p::Pair) = NamedTuple{(p.first,)}((p.second,))

    @testset "PairwiseCensored" begin
        e = PairwiseCensored()
        @test e.maxdist === 2 // 3 && e.maxlag == 10 && e.σ² == 1.0 && e.threshold_clamp == 6.0 && e.maxiters == 100
        @test e.nchunks == 16 && e.solver === nothing && e.adtype === nothing && e.given === nothing && e.reltol === 1e-12
        @test PairwiseCensored(reltol = nothing).reltol === nothing && PairwiseCensored(reltol = 1).reltol === 1.0
        @test PairwiseCensored(reltol = 1f-6).reltol === Float64(1f-6)
        # the codepaper's solver, or the error that asks for OptimizationOptimJL
        s = ST.default_covariance_solver()
        @test s isa LBFGS && s.linesearch! isa LineSearches.BackTracking
        err = try ST._default_covariance_solver(nothing) catch ex ex end
        @test err isa ArgumentError && occursin("OptimizationOptimJL", err.msg)
        @test e.start === e.lower === e.upper === nothing
        @test ST._gneiting_settings(e) == ([280.0, 2 / 3, 1.0, 0.5, 0.1, 0.5], [200.0, 0.1, 0.0, 0.0, 0.0, 0.1],
            [1000.0, 10.0, 1.0, 1.0, 10.0, 10.0])
        # the defaults are copies
        ST._gneiting_settings(e)[1][1] = 1.0
        @test ST.COV_START[1] == 280.0 && ST._gneiting_settings(PairwiseCensored())[1][1] == 280.0
        # a fraction of the largest distance: exact for a rational, a product for a float
        @test PairwiseCensored(maxdist = 1).maxdist === 1 // 1 && PairwiseCensored(maxdist = 0.5).maxdist === 0.5
        @test ST._maxdist(PairwiseCensored(), h) === 2maximum(h) / 3
        @test ST._maxdist(PairwiseCensored(maxdist = 0.5), h) === 0.5 * maximum(h)
        @test PairwiseCensored(maxlag = 0).maxlag == 0 && PairwiseCensored(solver = LBFGS()).solver isa LBFGS
        for kw in (:maxdist => 0, :maxdist => -1 // 2, :maxdist => NaN, :maxdist => Inf, :maxdist => true, :maxdist => "2/3",
            :maxlag => -1, :maxlag => 1.5, :maxlag => true, :start => [1.0, 2.0], :start => fill(NaN, 6),
            :lower => [300.0, 0.1, 0.0, 0.0, 0.0, 0.1], :upper => [270.0, 10.0, 1.0, 1.0, 10.0, 10.0], :lower => fill(Inf, 6),
            :σ² => 0, :σ² => -1.0, :threshold_clamp => 0, :maxiters => 0, :nchunks => 0, :given => :regime,
            :reltol => 0, :reltol => -1e-12, :reltol => NaN, :reltol => Inf, :reltol => true, :reltol => "1e-12")
            @test_throws ArgumentError PairwiseCensored(; kws(kw)...)
        end
        # start on a bound is allowed (the codepaper's has α = 1 on its upper bound)
        @test PairwiseCensored(start = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1]).start[1] == 200.0
    end

    @testset "the samplers" begin
        @test GibbsSampler().sweeps == 3 && GibbsSampler(sweeps = 1).sweeps == 1 && GibbsSampler(2) === GibbsSampler(sweeps = 2)
        @test GibbsSampler(sweeps = Int32(4)).sweeps === 4
        for bad in (0, -1, 2.5, true, "3", nothing)
            @test_throws ArgumentError GibbsSampler(sweeps = bad)
            @test_throws ArgumentError GibbsSampler(bad)
        end
    end

    @testset "ConditionalField" begin
        c = ConditionalField()
        @test c.structure === GneitingMatern && c.lag == 10 && Blocks.default_estimator(c) == PairwiseCensored() && c.threshold === :pdry
        @test c.ties === :none && c.resolution == 0.1 && c.clamp == 1e-6 && c.distances === nothing
        @test c.sampler === ForwardSampler() && ConditionalField(truth).sampler === ForwardSampler()
        @test ConditionalField(sampler = GibbsSampler()).sampler === GibbsSampler(sweeps = 3)
        @test ConditionalField(truth; sampler = GibbsSampler(sweeps = 1)).sampler === GibbsSampler(1)
        @test ConditionalField(lag = 0).lag == 0 && ConditionalField(ties = :jitter).ties === :jitter
        # a given structure is not fitted
        f = ConditionalField(truth)
        @test f.structure === truth && Blocks.default_estimator(f) === nothing
        @test ConditionalField(truth; distances = h).distances == h && ConditionalField(distances = h).distances == h
        @test ConditionalField(distances = Float32.(h)).distances isa Matrix{Float64}
        for kw in (:lag => -1, :lag => 2.5, :ties => :rank, :threshold => :pwet, :resolution => 0, :resolution => NaN,
            :clamp => 0, :clamp => 0.5, :clamp => -1e-6, :distances => [1.0 2.0],
            :distances => [0.0 1.0; 2.0 0.0], :distances => [1.0 0.0; 0.0 0.0], :distances => [0.0 NaN; NaN 0.0],
            :distances => [0.0 -1.0; -1.0 0.0], :distances => "far", :sampler => :gibbs, :sampler => GibbsSampler,
            :sampler => nothing, :sampler => 3)
            @test_throws ArgumentError ConditionalField(; kws(kw)...)
        end
        @test_throws ArgumentError ConditionalField(Float64)
        @test_throws ArgumentError ConditionalField("matern")
        # its estimator in the tree of the Rain: PairwiseCensored for the GneitingMatern type, none for an instance
        rain(c) = Rain(amount = Mixture(Exponential, 2), dependence = c)
        @test Blocks._resolve_estimator(rain(c), nothing, "RR").dependence == PairwiseCensored()
        @test Blocks._resolve_estimator(rain(f), nothing, "RR").dependence === nothing
        e = PairwiseCensored(maxiters = 5)
        @test Blocks._resolve_estimator(rain(c), (dependence = e,), "RR").dependence === e
        @test Blocks._resolve_estimator(rain(c), e, "RR").dependence === e
        for (field, est) in ((f, PairwiseCensored()), (c, LBFGS()), (c, (maxiters = 5,)), (c, PairwiseRank()),
            (c, PairwiseCensored(σ² = 2.0)))
            @test_throws ArgumentError Blocks._resolve_estimator(rain(field), (dependence = est,), "RR")
        end
        # GneitingMatern(σ², c, a, α, β, δ, ν)
        for (name, bad) in (:c => ST.GneitingMatern(1.0, -1.0, 0.8, 0.9, 0.7, 0.5, 0.6), :a => ST.GneitingMatern(1.0, 100.0, 0.0, 0.9, 0.7, 0.5, 0.6),
            :α => ST.GneitingMatern(1.0, 100.0, 0.8, 1.2, 0.7, 0.5, 0.6), :β => ST.GneitingMatern(1.0, 100.0, 0.8, 0.9, -0.1, 0.5, 0.6),
            :δ => ST.GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, -1.0, 0.6), :ν => ST.GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.0),
            :σ² => ST.GneitingMatern(0.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6), :nan => ST.GneitingMatern(1.0, NaN, 0.8, 0.9, 0.7, 0.5, 0.6))
            @test_throws ArgumentError ConditionalField(bad)
        end
    end

    @testset "equality, hashing and printing" begin
        a = ConditionalField(GneitingMatern; ties = :jitter, lag = 4)
        b = ConditionalField(GneitingMatern; ties = :jitter, lag = 4)
        @test a == b && hash(a) == hash(b) && a != ConditionalField() && a != ConditionalField(ties = :jitter)
        @test PairwiseCensored(maxdist = 1 // 2) != PairwiseCensored() && PairwiseCensored() == PairwiseCensored()
        @test hash(PairwiseCensored(maxdist = 1 // 2)) != hash(PairwiseCensored())
        @test ConditionalField(truth) == ConditionalField(ST.GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6))
        @test ConditionalField(truth; distances = h) == ConditionalField(truth; distances = copy(h)) && ConditionalField(truth; distances = h) != ConditionalField(truth)
        @test PairwiseCensored(solver = NelderMead()) != PairwiseCensored(solver = LBFGS())
        # the printed form is runnable and lists the keywords that differ from the defaults
        @test sprint(show, ConditionalField()) == "ConditionalField(GneitingMatern)"
        @test sprint(show, a) == "ConditionalField(GneitingMatern; lag = 4, ties = :jitter)"
        @test sprint(show, PairwiseCensored()) == "PairwiseCensored()"
        @test sprint(show, PairwiseCensored(maxdist = 0.5, maxiters = 5, solver = LBFGS())) ==
              "PairwiseCensored(maxdist = 0.5, maxiters = 5, solver = LBFGS())"
        @test sprint(show, PairwiseCensored(solver = LBFGS(m = 3))) == "PairwiseCensored(solver = #= LBFGS(…) =# nothing)"
        @test sprint(show, PairwiseCensored(reltol = nothing)) == "PairwiseCensored(reltol = nothing)"
        @test sprint(show, PairwiseCensored(reltol = 1e-8, maxiters = 5)) == "PairwiseCensored(maxiters = 5, reltol = 1.0e-8)"
        @test PairwiseCensored(reltol = nothing) != PairwiseCensored() && hash(PairwiseCensored(reltol = nothing)) != hash(PairwiseCensored())
        @test sprint(show, ConditionalField(lag = 3, resolution = 0.5, clamp = 1e-3)) ==
              "ConditionalField(GneitingMatern; lag = 3, resolution = 0.5, clamp = 0.001)"
        # the sampler, printed when it is not the forward one
        g = ConditionalField(sampler = GibbsSampler())
        @test g == ConditionalField(sampler = GibbsSampler(3)) && hash(g) == hash(ConditionalField(sampler = GibbsSampler(3)))
        @test g != ConditionalField() && g != ConditionalField(sampler = GibbsSampler(sweeps = 4))
        @test hash(g) != hash(ConditionalField(sampler = GibbsSampler(sweeps = 4)))
        @test sprint(show, g) == "ConditionalField(GneitingMatern; sampler = GibbsSampler())"
        @test sprint(show, ConditionalField(truth; lag = 2, sampler = GibbsSampler(sweeps = 5))) ==
              "ConditionalField(GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6); lag = 2, sampler = GibbsSampler(sweeps = 5))"
        @test sprint(show, ConditionalField(sampler = ForwardSampler())) == "ConditionalField(GneitingMatern)"
        @test sprint(show, ForwardSampler()) == "ForwardSampler()" && sprint(show, GibbsSampler()) == "GibbsSampler()"
        for x in (ConditionalField(), a, ConditionalField(lag = 3, resolution = 0.5, clamp = 1e-3, ties = :jitter),
            ConditionalField(truth), ConditionalField(truth; distances = h, lag = 2), g, ForwardSampler(), GibbsSampler(sweeps = 7),
            ConditionalField(truth; sampler = GibbsSampler(sweeps = 1), ties = :jitter),
            ConditionalField(distances = h, threshold = :pdry), PairwiseCensored(maxdist = 0.4, maxlag = 5,
                start = [300.0, 1.0, 0.7, 0.4, 0.3, 0.8], lower = [100.0, 0.1, 0.0, 0.0, 0.0, 0.1],
                upper = [900.0, 5.0, 1.0, 1.0, 5.0, 5.0], threshold_clamp = 5.0, maxiters = 7, nchunks = 4, solver = NelderMead()),
            PairwiseCensored(maxdist = 3 // 5, σ² = 2.0),
            PairwiseCensored(reltol = nothing), PairwiseCensored(reltol = 1e-8))
            @test eval(Meta.parse(repr(x))) == x
        end
        # a structure prints with every digit, and with five in the REPL
        m = ST.GneitingMatern(1.0, 305.2437896, 0.60973, 0.999423, 0.7558612, 0.592841, 0.44823)
        @test eval(Meta.parse(repr(m))) === m
        @test sprint(show, MIME("text/plain"), m) == "GneitingMatern(1.0, 305.24, 0.60973, 0.99942, 0.75586, 0.59284, 0.44823)"
    end

    @testset "the protocol of the amount dependence" begin
        c, f = ConditionalField(), ConditionalField(truth)
        @test Blocks.amount_dependence(c) && Blocks.needs_pdry(c) && Blocks.memory(c) == 10 && Blocks.memory(ConditionalField(lag = 3)) == 3
        @test Blocks.dependence_objective(c) === :composite && Blocks.dependence_objective(f) === :conditional
        @test Blocks.dependence_capabilities(c) == (sequential_only = true, approximate_conditional = true)
        margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD); at = 1.0)
        r = Rain(amount = margins, dependence = c)
        @test Blocks.likelihood_objective(r) === :composite && Blocks.likelihood_objective(Rain(amount = margins, dependence = f)) === :conditional
        @test SWGC.capabilities(r) == (sequential_only = true, approximate_conditional = true)
        @test sprint(show, r) == "Rain(amount = " * sprint(show, margins) * ", dependence = ConditionalField(GneitingMatern))"
        # the checks that run when the generator is resolved
        @test Blocks.check_amount_dependence(c, r, cp.wd) === nothing
        @test Blocks.check_amount_dependence(c, r, nothing) === nothing
        @test Blocks.check_amount_dependence(ConditionalField(ties = :jitter), r, cp.wd) === nothing
        r0 = Rain(amount = nothing, dependence = c)
        err = try Blocks.check_amount_dependence(c, r0, cp.wd) catch e e end
        @test err isa ArgumentError && occursin("no amount", err.msg)
        rm = Rain(amount = Mixture(Exponential, 2), dependence = ConditionalField(ties = :jitter))
        err = try Blocks.check_amount_dependence(rm.dependence, rm, cp.wd) catch e e end
        @test err isa ArgumentError && occursin("Spliced", err.msg) && occursin("Mixture", err.msg)
        @test Blocks.check_amount_dependence(ConditionalField(), Rain(amount = Mixture(Exponential, 2), dependence = c), cp.wd) === nothing
        # coordinates or distances, in the order of the stations
        nocoords = SWGC.WeatherData((RR = cp.R,), cp.dates; stations = 1:D)
        err = try Blocks.check_amount_dependence(c, r, nocoords) catch e e end
        @test err isa ArgumentError && occursin("LAT", err.msg) && occursin("LON", err.msg) && occursin("distances", err.msg)
        @test Blocks.check_amount_dependence(ConditionalField(distances = h), r, nocoords) === nothing
        err = try Blocks.check_amount_dependence(ConditionalField(distances = h[1:4, 1:4]), r, cp.wd) catch e e end
        @test err isa ArgumentError && occursin("4×4", err.msg) && occursin("6 stations", err.msg)
        # a field resolves on the engine, with a K that it does not need
        res = Blocks._resolve_product(ProductGenerator(Regimes(K = 2); RR = r), cp.wd)
        @test res.blocks.RR.dependence == c
        @test_throws ArgumentError Blocks._resolve_product(ProductGenerator(Regimes(K = 2); RR = r0), cp.wd)
        @test_throws ArgumentError Blocks._resolve_product(ProductGenerator(Regimes(K = 2); RR = r), nocoords)
        # the covariance of a structure for the Gaussian machinery
        C = zeros(D, D)
        @test Blocks.cov!(C, truth, nothing, h; lag = 2) === C && C == ST.covariance(truth, h, 2)
        @test Blocks.cov!(C, truth, nothing, h) == ST.covariance(truth, h, 0)
        θ = ST.ConditionalFieldParams(truth, h, 10)
        @test Blocks.dependence_correlation(θ; lag = 3) == ST.covariance(truth, h, 3) && Blocks.dependence_correlation(θ) == ST.covariance(truth, h, 0)
    end

    @testset "the fitted field" begin
        θ = ST.ConditionalFieldParams(truth, h, 10)
        @test θ.structure === truth && θ.distances == h && θ.lag == 10 && length(θ.regressions) == 11 && isnan(θ.loglik)
        @test θ.converged && θ.iterations == 0 && θ.npairs == (0, 0) && θ.start == [100.0, 0.8, 0.9, 0.7, 0.5, 0.6]
        @test θ.regressions == ST._regressions(truth, h, 10)
        θ2 = ST.ConditionalFieldParams(truth, h, 10; loglik = 12.5, converged = false, iterations = 7, npairs = (9, 24), start = fill(1.0, 6))
        @test θ2.loglik == 12.5 && !θ2.converged && θ2.iterations == 7 && θ2.npairs == (9, 24) && θ2 != θ
        @test θ == ST.ConditionalFieldParams(truth, copy(h), 10) && hash(θ) == hash(ST.ConditionalFieldParams(truth, copy(h), 10))
        text = sprint(show, MIME("text/plain"), θ2)
        @test occursin("100.0 km", text) && occursin("0.8 days", text) && occursin("9 pairs at lag 0", text) && occursin("24 at the other lags", text)
        @test occursin("lag 10", text) && occursin("ν = 0.6", text)
    end

    @testset "levels of the amounts" begin
        L, M = 40, 1
        w = 1:L
        θ = ST.ConditionalFieldParams(truth, h, 10)
        O = hcat(cp.Ypast, Y[:, w]) |> Matrix{Bool}
        sim(rng, noise; pd = pdry[:, w]) = Blocks.simulate_amount_levels!(rng, fill(NaN, D, L), ConditionalField(truth), θ,
            Blocks.AmountSimData(O, M, pd, z[w], n2t[w], noise))
        level(x, p) = (cdf(Normal(), x) - p) / (1 - p)
        # an injected field replaces the draws and consumes nothing
        X = randn(Xoshiro(4), D, L)
        rng = Xoshiro(1)
        U = sim(rng, X)
        @test rand(rng) == rand(Xoshiro(1))
        @test all(U[s, n] == level(X[s, n], pdry[s, n]) for s in 1:D, n in 1:L if Y[s, n])
        @test all(isnan, U[.!Y[:, w]]) && all(isfinite, U[Y[:, w]])
        # a generator as the noise is drawn from, in place of the stream of the block
        Xs = ST.simulate_latent_field(Xoshiro(8), truth, h, Y[:, w], pdry[:, w]; lag = 10)
        r1, r2 = Xoshiro(1), Xoshiro(8)
        U1 = sim(r1, r2)
        @test isequal(U1, sim(Xoshiro(3), Xs)) && rand(r1) == rand(Xoshiro(1))
        # the stream of the block, when no noise is given
        @test isequal(sim(Xoshiro(8), nothing), U1)
        @test !isequal(sim(Xoshiro(9), nothing), U1)
        # the Gibbs sampler of the spec, from the stream of the block or the generator given; an injected field is kept
        simg(rng, noise) = Blocks.simulate_amount_levels!(rng, fill(NaN, D, L), ConditionalField(truth; sampler = GibbsSampler(sweeps = 2)),
            θ, Blocks.AmountSimData(O, M, pdry[:, w], z[w], n2t[w], noise))
        Xg = ST.simulate_latent_field_gibbs(Xoshiro(8), truth, h, Y[:, w], pdry[:, w]; lag = 10, sweeps = 2)
        Ug = simg(Xoshiro(8), nothing)
        @test all(Ug[s, n] == level(Xg[s, n], pdry[s, n]) for s in 1:D, n in 1:L if Y[s, n]) && all(isnan, Ug[.!Y[:, w]])
        @test isequal(simg(Xoshiro(1), Xoshiro(8)), Ug) && !isequal(Ug, U1)
        @test isequal(simg(Xoshiro(1), X), U)
        # the levels are those of rain_amounts: the quantile at the level is the amount
        laws = fill(Gamma(2.0, 3.0), 2, D, 366)
        Rs = ST.rain_amounts(Xs, Y[:, w], z[w], n2t[w], pdry[:, w], laws)
        @test all(quantile(laws[z[n], s, n2t[n]], U1[s, n]) == Rs[s, n] for s in 1:D, n in 1:L if Y[s, n])
        # a wet site with a dry probability of 1: the level is above the clamped threshold, in (0, 1)
        pd = copy(pdry[:, w])
        Yw = copy(O)
        Yw[2, M+3] = true; pd[2, 3] = 1.0
        Xb = ST.simulate_latent_field(Xoshiro(2), truth, h, Yw[:, M+1:end], pd; lag = 10)
        @test Xb[2, 3] ≥ 6
        Ub = Blocks.simulate_amount_levels!(Xoshiro(1), fill(NaN, D, L), ConditionalField(truth), θ,
            Blocks.AmountSimData(Yw, M, pd, z[w], n2t[w], Xb))
        @test 0 ≤ Ub[2, 3] ≤ 1
        # the shapes
        @test_throws DimensionMismatch sim(Xoshiro(1), randn(D, L + 1))
        @test_throws ArgumentError Blocks.simulate_amount_levels!(Xoshiro(1), fill(NaN, D, L), ConditionalField(truth), θ,
            Blocks.AmountSimData(O, M, nothing, z[w], n2t[w], nothing))
        @test_throws ArgumentError sim(Xoshiro(1), nothing; pd = pdry[1:4, w])
    end

    @testset "one step of the sampler is the loop" begin
        L, lag = 25, 4
        θ = ST.ConditionalFieldParams(truth, h, lag)
        Yw, pw = Y[:, 1:L], pdry[:, 1:L]
        X = ST.simulate_latent_field(Xoshiro(5), truth, h, Yw, pw; lag)
        lower, upper = ST._truncation_bounds(Yw, pw)
        rng = Xoshiro(5)
        X2 = zeros(D, L)
        for n in 1:L
            m = min(n - 1, lag)
            Blocks.draw!(rng, view(X2, :, n), θ; past = X2[:, n-1:-1:n-m], lower = lower[:, n], upper = upper[:, n])
        end
        @test X2 == X
        # more past than the lag is cut; no bounds means no truncation
        x = zeros(D)
        Blocks.draw!(Xoshiro(1), x, θ; past = X[:, 12:-1:1])
        y = zeros(D)
        Blocks.draw!(Xoshiro(1), y, θ; past = X[:, 12:-1:9], regime = 3, t = 200)
        @test x == y && all(isfinite, x)
        # no past is the stationary law
        @test Blocks.draw!(Xoshiro(1), zeros(D), θ) == Blocks.draw!(Xoshiro(1), zeros(D), θ; past = zeros(D, 0))
    end

    @testset "a Rain block with the field: fit and simulation" begin
        margins = field_margins()
        est = PairwiseCensored(solver = LBFGS(), maxiters = 3, start = [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5])
        field = ConditionalField(GneitingMatern; ties = :jitter, distances = h)
        b = Rain(amount = margins, dependence = field)
        ctx(b; rng = Xoshiro(7)) = Blocks.FitContext(cp.wd; name = :RR, z, K = 2, past = cp.past, solver = LBFGS(), rng,
            estimator = rain_estimator(b; amount = field_margins_estimator(maxiters = 60),
                dependence = b.dependence.structure isa Type ? est : nothing))
        θ = Blocks.fit_block(b, ctx(b))
        @test θ.dependence isa ST.ConditionalFieldParams && θ.amounts isa Blocks.SplicedParams
        # the dry probabilities of the occurrence, the jittered amounts and the rebuilt field, by hand
        O = hcat(cp.Ypast, Y) |> Matrix{Bool}
        pd = Blocks.dry_probability(θ.occurrence.P, O, 1, z, n2t)
        @test all(0 .≤ pd .≤ 1) && size(pd) == (D, N)
        laws = permutedims(θ.amounts.laws, (1, 3, 2))
        Rj = Blocks.spread_small_amounts(Xoshiro(7), cp.R; a = 0.1, b = 1.0)
        X = ST.latent_field(Rj, Y, z, n2t, pd, laws)
        m = ST.fit_covariance(X, quantile.(Normal(), pd), h, est.start; lower = est.lower, upper = est.upper, maxiters = 3, solver = LBFGS())
        @test θ.dependence.structure == m && θ.dependence.distances == h && θ.dependence.lag == 10
        @test θ.dependence.npairs == (9, 24) && θ.dependence.start == est.start && θ.dependence.loglik isa Float64 && isfinite(θ.dependence.loglik)
        @test θ.dependence.iterations > 0
        # without the jitter the rounded amounts are used as they are, and the rng is not read
        bn = Rain(amount = margins, dependence = ConditionalField(GneitingMatern; distances = h))
        θn = Blocks.fit_block(bn, ctx(bn; rng = Xoshiro(8)))
        Xn = ST.latent_field(cp.R, Y, z, n2t, pd, laws)
        @test θn.dependence.structure == ST.fit_covariance(Xn, quantile.(Normal(), pd), h, est.start; lower = est.lower,
            upper = est.upper, maxiters = 3, solver = LBFGS()) && θn.dependence.structure != θ.dependence.structure
        # the log-likelihood of the block covers the margins and the occurrence only
        @test SWGC.loglikelihood(b, θ) == θ.occurrence.loglik + θ.amount_loglik && Blocks.nparams(b, θ) == θ.occurrence.dof + θ.amount_dof

        @testset "a given structure" begin
            bf = Rain(amount = margins, dependence = ConditionalField(truth; ties = :jitter, distances = h))
            θf = Blocks.fit_block(bf, ctx(bf))
            @test θf.dependence.structure === truth && θf.dependence.converged && θf.dependence.iterations == 0 && θf.dependence.npairs == (9, 24)
            c = clamp.(quantile.(Normal(), pd), -6, 6)
            @test θf.dependence.loglik == ST.pairwise_loglikelihood(truth, X, c, h)
            @test θf.amounts.tailcoef == θ.amounts.tailcoef
        end

        @testset "simulation" begin
            w = 1:60
            dts = cp.dates[w]
            sim(noise) = Blocks.simulate_block_noise(b, θ; dates = dts, z = z[w], past = cp.past, noise, name = :RR, K = 2)
            Ow = hcat(cp.Ypast, Y[:, w]) |> Matrix{Bool}
            pw = Blocks.dry_probability(θ.occurrence.P, Ow, 1, z[w], n2t[w])
            # an injected field, and the occurrence as noise
            Xg = ST.simulate_latent_field(Xoshiro(11), θ.dependence.structure, h, Y[:, w], pw; lag = 10)
            out = sim((occurrence = Y[:, w], amount = Xg))
            @test out.derived[:occurrence] == Y[:, w] && out.derived[:pdry] == pw
            Rw = out.values.RR
            for s in 1:D, n in w
                @test Rw[s, n] == (Y[s, n] ? Blocks._quantile(θ.amounts.laws[z[n], n2t[n], s], (cdf(Normal(), Xg[s, n]) - pw[s, n]) / (1 - pw[s, n])) : 0.0)
            end
            @test count(>(0), Rw) == count(Y[:, w]) && all(isfinite, Rw)
            # a generator as the amount noise is the sampler on that stream
            out2 = sim((occurrence = Y[:, w], amount = Xoshiro(11)))
            @test out2.values.RR == Rw
            # the stream of the block draws occurrence then field
            o3 = Blocks.simulate_block_noise(b, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2)
            @test o3.values.RR == Blocks.simulate_block_noise(b, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2).values.RR
            @test all(isfinite, o3.values.RR) && size(o3.derived[:pdry]) == (D, 60) && all(0 .≤ o3.derived[:pdry] .≤ 1)
            @test all(o3.values.RR[.!o3.derived[:occurrence]] .== 0) && all(o3.values.RR[o3.derived[:occurrence]] .> 0)
            # the Gibbs sampler: the fitted field is the same, the spec chooses how it is drawn
            bg = Rain(amount = margins, dependence = ConditionalField(GneitingMatern; ties = :jitter, distances = h,
                sampler = GibbsSampler(sweeps = 1)))
            outg = Blocks.simulate_block_noise(bg, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2,
                noise = (occurrence = Y[:, w], amount = Xoshiro(11)))
            Xgg = ST.simulate_latent_field_gibbs(Xoshiro(11), θ.dependence.structure, h, Y[:, w], pw; lag = 10, sweeps = 1)
            @test outg.values.RR == sim((occurrence = Y[:, w], amount = Xgg)).values.RR && outg.values.RR != Rw
            @test all(outg.values.RR[.!Y[:, w]] .== 0) && all(outg.values.RR[Y[:, w]] .> 0)
            og = Blocks.simulate_block_noise(bg, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2)
            @test og.values.RR == Blocks.simulate_block_noise(bg, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2).values.RR
            @test og.derived[:occurrence] == o3.derived[:occurrence] && og.values.RR != o3.values.RR
            # the regressions on both sides are built once per fitted field: a warm cache, and threads filling a cold one
            # together, draw the field of the function that builds its own
            @test Blocks.simulate_block_noise(bg, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2,
                noise = (occurrence = Y[:, w], amount = Xoshiro(11))).values.RR == outg.values.RR
            cold = ST.ConditionalFieldParams(θ.dependence.structure, h, 10)
            Xs = fetch.([Threads.@spawn ST._draw_field(Xoshiro(11), GibbsSampler(sweeps = 1), cold, Y[:, w], pw) for _ in 1:4])
            @test all(==(Xgg), Xs) && length(cold.two_sided.C) == 21
            # a regression depends on the days on each side, not on the lag: a cache of lag 10 serves lag 3, and one of
            # lag 3 cannot serve lag 10
            gibbs(lag, cache) = ST.simulate_latent_field_gibbs(Xoshiro(2), θ.dependence.structure, h, Y[:, w], pw; lag,
                sweeps = 1, two_sided = cache)
            @test gibbs(3, cold.two_sided) == gibbs(3, nothing)
            c3 = ST._TwoSidedCache(Matrix{Float64}[])
            gibbs(3, c3)
            @test_throws "the cache holds the lag covariances up to 6, not 10" gibbs(10, c3)
        end
    end
end
