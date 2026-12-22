@testset "edge cases" begin
    truth = ST.GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6)
    # the start of the codepaper has α on its upper bound, which the solver moves with a warning
    fitcov(X, threshold, h; maxiters = 20, kw...) = ST.fit_covariance(X, threshold, h, [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5];
        lower = ST.COV_LOWER, upper = ST.COV_UPPER, maxiters, solver = LBFGS(), return_info = true, kw...)
    # the field of `D` sites on a line, `N` days, wet with probability `p`: occurrences, dry probabilities, latent field
    function small_field(D, N; seed = 1, p = 0.4, lag = 3)
        rng = Xoshiro(seed)
        h = line_distances(D)
        pd = fill(1 - p, D, N)
        Y = rand(rng, D, N) .< p
        X = ST.simulate_latent_field(rng, truth, h, Y, pd; lag)
        return (; h, Y, pdry = pd, X, Xobs = ifelse.(Y, X, NaN), threshold = quantile.(Normal(), pd))
    end

    @testset "pdry of 0 or 1" begin
        f = small_field(3, 60)
        pd, Y = copy(f.pdry), copy(f.Y)
        pd[1, 1:5] .= 0.0; Y[1, 1:5] .= true          # surely wet, wet
        pd[2, 6:10] .= 1.0; Y[2, 6:10] .= false       # surely dry, dry
        Xs = ST.simulate_latent_field(Xoshiro(2), truth, f.h, Y, pd; lag = 3)
        @test all(isfinite, Xs)
        Xobs = ifelse.(Y, Xs, NaN)
        th = quantile.(Normal(), pd)
        @test any(isinf, th)
        fit, info = fitcov(Xobs, th, f.h)
        @test isfinite(info.loglik) && all(isfinite, [fit.c, fit.a, fit.α, fit.β, fit.δ, fit.ν])
        # the threshold clamp is the keyword `threshold_clamp`
        _, info2 = fitcov(Xobs, th, f.h; threshold_clamp = 5.0)
        @test isfinite(info2.loglik)
    end

    @testset "bounds of the sampler" begin
        pd = [0.3 0.9 0.5 0.0; 0.7 0.1 1.0 1.0]
        Y = Bool[1 0 1 1; 0 1 1 0]
        lower, upper = ST._truncation_bounds(Y, pd)
        th = quantile.(Normal(), pd)
        # where the occurrence agrees with pdry, the bounds are the codepaper's
        ok = .!((Y .& (pd .== 1)) .| (.!Y .& (pd .== 0)))
        @test lower[ok] == ifelse.(Y, th, -Inf)[ok] && upper[ok] == ifelse.(Y, Inf, th)[ok]
        # a wet site with pdry = 1 and a dry site with pdry = 0 get the threshold ±6
        @test (lower[1, 4], upper[1, 4]) == (-Inf, Inf)               # wet, pdry = 0
        @test (lower[2, 3], upper[2, 3]) == (6.0, Inf)                # wet, pdry = 1
        @test (lower[2, 4], upper[2, 4]) == (-Inf, Inf)               # dry, pdry = 1
        @test all(lower .< upper)
        Y2, pd2 = Bool[0 1], [0.0 1.0]                                # dry, pdry = 0 and wet, pdry = 1
        lower2, upper2 = ST._truncation_bounds(Y2, pd2)
        @test (lower2[1], upper2[1]) == (-Inf, -6.0) && (lower2[2], upper2[2]) == (6.0, Inf)
    end

    @testset "inconsistent occurrence and dry probability in the simulator" begin
        f = small_field(3, 40)
        pd, Y = copy(f.pdry), copy(f.Y)
        pd[3, 11:15] .= 1.0; Y[3, 11:15] .= true      # wet although never dry
        pd[1, 16:20] .= 0.0; Y[1, 16:20] .= false     # dry although never wet
        th = quantile.(Normal(), pd)
        for X in (ST.simulate_latent_field(Xoshiro(4), truth, f.h, Y, pd; lag = 3),
            ST.simulate_latent_field_gibbs(Xoshiro(4), truth, f.h, Y, pd; lag = 3, sweeps = 2))
            @test all(isfinite, X)
            @test all(X[3, 11:15] .≥ 6) && all(X[1, 16:20] .≤ -6)
            # the other sites keep their bounds
            @test all(X[Y .& (pd .< 1)] .≥ th[Y .& (pd .< 1)]) && all(X[.!Y .& (pd .> 0)] .≤ th[.!Y .& (pd .> 0)])
        end
    end

    @testset "a site never wet, all-dry days" begin
        f = small_field(3, 50)
        Y = copy(f.Y)
        Y[1, :] .= false
        Y[:, 20:24] .= false
        X = ST.simulate_latent_field(Xoshiro(5), truth, f.h, Y, f.pdry; lag = 3)
        @test all(X[.!Y] .≤ f.threshold[.!Y])
        Xobs = ifelse.(Y, X, NaN)
        @test all(isnan, Xobs[:, 20:24]) && all(isnan, Xobs[1, :])
        fit, info = fitcov(Xobs, f.threshold, f.h)
        @test isfinite(info.loglik)
        # no wet site at all: no term, no pair
        Xdry = fill(NaN, 3, 30)
        @test ST.pairwise_loglikelihood(truth, Xdry, f.threshold[:, 1:30], f.h) == 0.0
        pairs_u0, pairs_u = ST._near_pairs(f.h, 2maximum(f.h) / 3)
        a0, au = ST._active_pair_indices(Xdry, pairs_u0, pairs_u, 10)
        @test all(isempty, a0) && all(v -> all(isempty, v), au)
        fit0, info0 = fitcov(Xdry, f.threshold[:, 1:30], f.h)
        @test info0.loglik == 0.0 && ST.COV_LOWER[1] ≤ fit0.c ≤ ST.COV_UPPER[1]
        # the amounts of dry sites are 0
        R = ST.rain_amounts(X, Y, ones(Int, 50), fill(1, 50), f.pdry, fill(Gamma(2.0, 1.0), 1, 3, 1))
        @test all(R[.!Y] .== 0) && all(R[Y] .> 0)
    end

    @testset "lag larger than the days so far" begin
        f = small_field(3, 5; lag = 10)
        X = ST.simulate_latent_field(Xoshiro(6), truth, f.h, f.Y, f.pdry; lag = 10)
        @test size(X) == (3, 5) && all(isfinite, X)
        # lags beyond the 4 that exist add nothing
        ℓ10 = ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h; maxlag = 10)
        @test ℓ10 === ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h; maxlag = 4)
        fit, info = fitcov(f.Xobs, f.threshold, f.h)
        @test isfinite(info.loglik)
        # one day
        f1 = small_field(3, 1)
        @test size(ST.simulate_latent_field(Xoshiro(1), truth, f1.h, f1.Y, f1.pdry; lag = 10)) == (3, 1)
        @test isfinite(ST.pairwise_loglikelihood(truth, f1.Xobs, f1.threshold, f1.h))
        @test isfinite(fitcov(f1.Xobs, f1.threshold, f1.h)[2].loglik)
        # no day
        @test ST.pairwise_loglikelihood(truth, zeros(3, 0), zeros(3, 0), f1.h) == 0.0
        @test size(ST.simulate_latent_field(Xoshiro(1), truth, f1.h, falses(3, 0), zeros(3, 0))) == (3, 0)
        # the Gibbs sweeps on 0, 1, 2 and 5 days, with fewer neighbours than the lag, and without lag
        inbounds(X, g) = all(X[g.Y] .≥ g.threshold[g.Y]) && all(X[.!g.Y] .≤ g.threshold[.!g.Y])
        for (n, lag) in ((0, 10), (1, 10), (2, 10), (5, 10), (5, 0), (5, 2))
            g = small_field(3, n)
            X = ST.simulate_latent_field_gibbs(Xoshiro(2), truth, g.h, g.Y, g.pdry; lag, sweeps = 2)
            @test size(X) == (3, n) && all(isfinite, X) && inbounds(X, g)
        end
    end

    @testset "one site" begin
        h = zeros(1, 1)
        Y = rand(Xoshiro(2), 1, 40) .< 0.5
        pd = fill(0.5, 1, 40)
        X = ST.simulate_latent_field(Xoshiro(7), truth, h, Y, pd; lag = 5)
        @test size(X) == (1, 40) && all(X[Y] .≥ 0) && all(X[.!Y] .≤ 0)
        Xg = ST.simulate_latent_field_gibbs(Xoshiro(7), truth, h, Y, pd; lag = 5, sweeps = 2)
        @test size(Xg) == (1, 40) && all(Xg[Y] .≥ 0) && all(Xg[.!Y] .≤ 0)
        Xobs = ifelse.(Y, X, NaN)
        th = quantile.(Normal(), pd)
        pairs_u0, pairs_u = ST._near_pairs(h, 0.0)
        @test isempty(pairs_u0) && pairs_u == [(1, 1, 0.0)]
        @test isfinite(ST.pairwise_loglikelihood(truth, Xobs, th, h))
        fit, info = fitcov(Xobs, th, h)
        @test isfinite(info.loglik)
    end

    @testset "the sampler is a function of its rng" begin
        f = small_field(3, 30)
        run(rng; kw...) = ST.simulate_latent_field(rng, truth, f.h, f.Y, f.pdry; lag = 3, kw...)
        @test run(Xoshiro(1)) == run(Xoshiro(1))
        @test run(Xoshiro(1)) != run(Xoshiro(2))
        Random.seed!(8)
        a = ST.simulate_latent_field(truth, f.h, f.Y, f.pdry; lag = 3)
        Random.seed!(8)
        @test a == ST.simulate_latent_field(Random.default_rng(), truth, f.h, f.Y, f.pdry; lag = 3)
        # a day depends on its past only through the regression: the unconditional field has the model covariance
        D, N = 3, 2000
        h = line_distances(D)
        C0, C1 = ST.covariance(truth, h, 0), ST.covariance(truth, h, 1)
        # and so do the Gibbs sweeps, which redraw a day given its neighbours on both sides
        for X in (ST.simulate_latent_field(Xoshiro(9), truth, h, trues(D, N), zeros(D, N); lag = 3),
            ST.simulate_latent_field_gibbs(Xoshiro(9), truth, h, trues(D, N), zeros(D, N); lag = 3, sweeps = 2))
            @test maximum(abs.(X * X' / N - C0)) < 0.1
            @test maximum(abs.(X[:, 2:end] * X[:, 1:end-1]' / (N - 1) - C1)) < 0.1
        end
    end

    @testset "chunks" begin
        f = small_field(3, 30)
        @test_throws ArgumentError ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h; nchunks = 0)
        ℓ = ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h)
        for nchunks in (1, 2, 30, 31, 1000)
            @test ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h; nchunks) ≈ ℓ rtol = 1e-12
        end
    end

    @testset "sizes" begin
        f = small_field(3, 20)
        h4 = line_distances(4)
        @test_throws ArgumentError ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold[:, 1:19], f.h)
        @test_throws ArgumentError ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, h4)
        @test_throws ArgumentError ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h[:, 1:2])
        @test_throws ArgumentError fitcov(f.Xobs, f.threshold, h4)
        @test_throws ArgumentError ST.fit_covariance(f.Xobs, f.threshold, f.h, ST.COV_START[1:5];
            lower = ST.COV_LOWER, upper = ST.COV_UPPER, maxiters = 5, solver = LBFGS())
        @test_throws ArgumentError ST.simulate_latent_field(truth, h4, f.Y, f.pdry)
        @test_throws ArgumentError ST.simulate_latent_field(truth, f.h, f.Y, f.pdry[:, 1:19])
        @test_throws ArgumentError ST.simulate_latent_field(truth, f.h, f.Y, f.pdry; lag = 3,
            regressions = ST._regressions(truth, f.h, 2))
        @test_throws ArgumentError ST.simulate_latent_field_gibbs(truth, h4, f.Y, f.pdry)
        @test_throws ArgumentError ST.simulate_latent_field_gibbs(truth, f.h, f.Y, f.pdry[:, 1:19])
        @test_throws ArgumentError ST.simulate_latent_field_gibbs(truth, f.h, f.Y, f.pdry; lag = 3,
            regressions = ST._regressions(truth, f.h, 2))
        for sweeps in (-1, 1.5, true)
            @test_throws ArgumentError ST.simulate_latent_field_gibbs(truth, f.h, f.Y, f.pdry; sweeps)
        end
        # the solver has no default
        @test_throws UndefKeywordError ST.fit_covariance(f.Xobs, f.threshold, f.h, ST.COV_START;
            lower = ST.COV_LOWER, upper = ST.COV_UPPER, maxiters = 5)
    end

    @testset "parameters at the edges of their space" begin
        f = small_field(3, 30)
        message(g) = try g(); "" catch e e isa ArgumentError ? e.msg : rethrow() end
        # α < 1/2: ψ(0) = 1 + 0^(2α) has a derivative of 0, not NaN
        ℓ(v) = ST.pairwise_loglikelihood(ST.GneitingMatern(1.0, v...), f.Xobs, f.threshold, f.h; maxlag = 2)
        for α in (0.1, 0.49, 0.5, 0.9)
            v = [100.0, 0.8, α, 0.7, 0.5, 0.6]
            ε = 1e-6 .* v
            fd = [(ℓ(v .+ ε[k] .* (1:6 .== k)) - ℓ(v .- ε[k] .* (1:6 .== k))) / 2ε[k] for k in 1:6]
            @test isapprox(ForwardDiff.gradient(ℓ, v), fd; rtol = 1e-5)
        end
        # w at 0 and 1, a partial correlation of 1: √0 has a derivative of 0 under AD, as when a fit holds them fixed
        θ = merge(ST.default_start(MultivariateGneitingMatern, 2), (w_1 = 0.0, w_2 = 1.0, π¹_1_2 = 1.0))
        Z = randn(Xoshiro(2), 6, 20)
        mv(a) = ST.pairwise_loglikelihood(MultivariateGneitingMatern(merge(map(x -> x * one(a), θ), (a₁ = a,))), Z,
            fill(-Inf, 6, 20), f.h; maxlag = 1)
        @test mv(θ.a₁) isa Float64
        @test ForwardDiff.derivative(mv, θ.a₁) ≈ (mv(θ.a₁ * (1 + 1e-6)) - mv(θ.a₁ * (1 - 1e-6))) / (2e-6 * θ.a₁) rtol = 1e-5
        # an infinite threshold: a dry site that cannot be dry
        c = copy(f.threshold)
        c[1, 1] = -Inf
        @test occursin("finite", message(() -> ST.pairwise_loglikelihood(truth, f.Xobs, c, f.h)))
        # two sites at one place, α = 0, a variance other than 1: the field is singular or not standard
        h0 = copy(f.h)
        h0[1, 2] = h0[2, 1] = 0.0
        @test occursin("sites 1 and 2", message(() -> ConditionalField(truth; distances = h0)))
        @test_throws ArgumentError ConditionalField(ST.GneitingMatern(1.0, 100.0, 0.8, 0.0, 0.7, 0.5, 0.6))
        @test occursin("unit variance", message(() -> ConditionalField(ST.GneitingMatern(2.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6))))
        @test occursin("unit variance", message(() -> Blocks.check_estimator(ConditionalField(), PairwiseCensored(σ² = 2.0))))
        # equal specs that differ by the sign of a zero have equal hashes
        a = PairwiseCensored(lower = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1])
        b = PairwiseCensored(lower = [200.0, 0.1, -0.0, 0.0, 0.0, 0.1])
        @test a == b && hash(a) == hash(b)
    end

    @testset "fit_latent_covariance" begin
        cp = codepaper_field()
        laws = Blocks.rain_distributions(fixmargins(readfix("margins.json")["margins"]), 366; a = 0.1, b = 1.0)
        days = 1:60
        fit = ST.fit_latent_covariance(cp.R[:, days], cp.Y[:, days], cp.z[days], cp.n2t[days], cp.pdry[:, days], laws, cp.h;
            solver = LBFGS(), maxiters = 5)
        X = ST.latent_field(cp.R[:, days], cp.Y[:, days], cp.z[days], cp.n2t[days], cp.pdry[:, days], laws)
        @test fit == ST.fit_covariance(X, quantile.(Normal(), cp.pdry[:, days]), cp.h, ST.COV_START;
            lower = ST.COV_LOWER, upper = ST.COV_UPPER, maxiters = 5, solver = LBFGS())
        # `reltol` reaches the covariance fit
        @test ST.fit_latent_covariance(cp.R[:, days], cp.Y[:, days], cp.z[days], cp.n2t[days], cp.pdry[:, days], laws, cp.h;
            solver = LBFGS(), maxiters = 5, reltol = nothing) == ST.fit_covariance(X, quantile.(Normal(), cp.pdry[:, days]), cp.h,
            ST.COV_START; lower = ST.COV_LOWER, upper = ST.COV_UPPER, maxiters = 5, solver = LBFGS(), reltol = nothing)
    end

    @testset "the tolerance of the covariance fit" begin
        f = small_field(4, 300; seed = 5)
        s = ST.default_covariance_solver()
        tight_fit, tight = fitcov(f.Xobs, f.threshold, f.h; maxiters = 60, solver = s)
        loose_fit, loose = fitcov(f.Xobs, f.threshold, f.h; maxiters = 60, solver = s, reltol = 1e-2)
        @test all(isfinite, (tight.loglik, loose.loglik))
        # the tolerance reaches the solver: the bounded LBFGS (Fminbox) stops elsewhere, with no order on the iterations
        @test loose.loglik != tight.loglik && loose_fit != tight_fit
        @test fitcov(f.Xobs, f.threshold, f.h; maxiters = 60, solver = s, reltol = 1e-2) == (loose_fit, loose)
        for m in (tight_fit, loose_fit)
            @test all(ST.COV_LOWER .≤ [m.c, m.a, m.α, m.β, m.δ, m.ν] .≤ ST.COV_UPPER)
        end
    end

    # ---------------------------------------------------------------- the fit of a ConditionalField on hand-made data
    # `D` sites 0.3° apart, `N` days, wet with probability `p` (amounts of at least 0.1), all in regime 1 with Gamma margins
    function protocol_data(D, N; seed = 1, p = 0.4, days = 1:N, wetmask = identity)
        rng = Xoshiro(seed)
        Y = wetmask(rand(rng, D, N) .< p)
        R = ifelse.(Y, 0.1 .+ rand(rng, Gamma(2.0, 3.0), D, N), 0.0)
        pdry = fill(NaN, D, N)
        pdry[:, days] .= 1 - p
        dts = Date(2001, 1, 1) .+ Day.(0:N-1)
        wd = SWGC.WeatherData((RR = R,), dts; stations = collect(1:D), coords = (LAT = 47.0 .+ 0.3 .* (1:D), LON = fill(2.0, D)))
        ctx = Blocks.FitContext(wd; name = :RR, z = ones(Int, N), K = 1, solver = LBFGS(), rng = Xoshiro(3))
        return (; wd, ctx, Y, R, pdry, days, n2t = ctx.n2t)
    end
    amount_data(d; pdry = d.pdry, R = d.R, Y = d.Y, days = d.days, n2t = d.n2t) = Blocks.AmountFitData(R, BitMatrix(Y), days, pdry,
        ones(Int, size(R, 2)), n2t, 1, 366, nothing, nothing, (laws = fill(Gamma(2.0, 3.0), 1, 366, size(R, 1)), expmix = nothing, mixtures = nothing))
    quick = ConditionalField(GneitingMatern)
    quick_est = PairwiseCensored(solver = LBFGS(), maxiters = 4, start = [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5])
    fitfield(d; kw...) = Blocks.fit_amount_dependence(quick, quick_est, d.ctx, amount_data(d; kw...))

    @testset "the field on a few days, one site, a site never wet" begin
        for (D, N) in ((4, 5), (4, 1), (1, 30), (1, 5))
            θ = fitfield(protocol_data(D, N))
            @test θ isa ST.ConditionalFieldParams && isfinite(θ.loglik) && size(θ.distances) == (D, D)
            @test θ.lag == 10 && length(θ.regressions) == 11
        end
        # a field of one site has lagged pairs of the site with itself only
        @test fitfield(protocol_data(1, 30)).npairs == (0, 1)
        # a site that is never wet, and days without a wet site
        d = protocol_data(4, 40; wetmask = Y -> (Y[1, :] .= false; Y[:, 10:14] .= false; Y))
        θ = fitfield(d)
        @test isfinite(θ.loglik) && all(isfinite, [θ.structure.c, θ.structure.a, θ.structure.ν])
        # nothing wet at all: no term, so no change from the start
        θ0 = fitfield(protocol_data(4, 20; wetmask = Y -> falses(size(Y))))
        @test θ0.loglik == 0.0 && θ0.npairs[1] > 0 && θ0.structure.c == 280.0
    end

    @testset "a window of days within the data" begin
        d = protocol_data(4, 60; days = 11:50)
        cut = protocol_data(4, 60)
        @test fitfield(d).npairs == fitfield(cut).npairs
        # the days outside the window do not enter, as when they are cut out
        θ = fitfield(d)
        dcut = amount_data(d; R = d.R[:, 11:50], Y = d.Y[:, 11:50], pdry = d.pdry[:, 11:50], days = 1:40, n2t = d.n2t[11:50])
        @test θ.structure == Blocks.fit_amount_dependence(quick, quick_est, d.ctx, dcut).structure
    end

    @testset "dry probabilities of 0 and 1" begin
        d = protocol_data(4, 40; wetmask = Y -> (Y[2, 6:10] .= true; Y))
        pd = copy(d.pdry)
        pd[1, 1:5] .= 0.0
        pd[2, 6:10] .= 1.0
        # 5 wet site-days have no room above their threshold: the dry probability is lowered in the latent field
        θ = @test_logs (:warn, r"5 wet site-days have a dry probability") match_mode = :any fitfield(d; pdry = pd)
        @test isfinite(θ.loglik) && all(isfinite, [θ.structure.c, θ.structure.a, θ.structure.α, θ.structure.ν])
        # the rebuild of a wet site with a dry probability within 1e-12 of 1
        U = fill(0.5, 2, 3)
        wet = Bool[1 0 1; 1 1 0]
        pdry = [0.3 0.9 1.0; 1 - 1e-13 0.2 0.5]
        X, pd2 = @test_logs (:warn, r"2 wet site-days") ST._latent_values(U, wet, pdry, 1e-6)
        @test pd2[1, 3] == 1 - 1e-10 && pd2[2, 1] == 1 - 1e-10 && pd2[1, 2] == 0.9 && pdry[1, 3] == 1.0
        @test X[wet] == [quantile(Normal(), pd2[i] + (1 - pd2[i]) * 0.5) for i in findall(wet)] && all(isnan, X[.!wet])
        # elsewhere it is the arithmetic of `latent_field`
        pdry3 = [0.3 0.9 0.4; 0.5 0.2 0.5]
        X3, pd3 = @test_nowarn ST._latent_values(U, wet, pdry3, 1e-6)
        @test pd3 == pdry3 && isequal(X3, ST.latent_field(fill(0.5, 2, 3), wet, ones(Int, 3), ones(Int, 3), pdry3, fill(Uniform(0, 1), 1, 2, 1)))
    end

    # ---------------------------------------------------------------- the field through the engine
    @testset "the field through the engine" begin
        cp = codepaper_field()
        D, N = size(cp.Y)
        start = [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5]
        quick(; kw...) = ConditionalField(GneitingMatern; kw...)
        quick_alg = TwoStage(RR = (dependence = PairwiseCensored(solver = LBFGS(), maxiters = 5, start = start),))
        rain(field; occurrence = Occurrence(), amount = Mixture(Exponential, 2)) =
            ProductGenerator(NoRegimes(); RR = Rain(; occurrence, amount, dependence = field))

        @testset "Monthly occurrence and one regime" begin
            g = SWGC.fit(rain(quick(); occurrence = Occurrence(season = Monthly())), cp.wd, quick_alg; seed = 1)
            θ = SWGC.params(g).blocks.RR.θ
            @test θ.occurrence isa Blocks.MonthlyOccurrenceParams && θ.dependence isa ST.ConditionalFieldParams && isfinite(θ.dependence.loglik)
            sims = SWGC.simulate(g, 2005; nsim = 2, seed = 2)
            R = sims[:RR]
            @test size(R) == (D, 365, 2) && all(isfinite, R) && all(R .≥ 0) && any(>(0), R)
            # the dry probabilities come from the monthly tables
            @test SWGC.simulate(g, 2005; nsim = 2, seed = 2)[:RR] == R
        end

        @testset "one site" begin
            wd1 = SWGC.WeatherData((RR = cp.R[1:1, :],), cp.dates; stations = [1], coords = (LAT = [47.0], LON = [2.0]))
            g = SWGC.fit(rain(quick()), wd1, quick_alg; seed = 1)
            θ = SWGC.params(g).blocks.RR.θ
            @test θ.dependence.distances == zeros(1, 1) && θ.dependence.npairs == (0, 1) && isfinite(θ.dependence.loglik)
            R = SWGC.simulate(g, 2005; nsim = 2, seed = 2)[:RR]
            @test size(R) == (1, 365, 2) && all(isfinite, R) && any(>(0), R)
        end

        @testset "a calendar without leap days" begin
            n = 729                                    # 2001-01-02 to 2002-12-31
            wd = SWGC.WeatherData((RR = cp.R[:, 1:n],), cp.dates[1:n]; stations = collect(1:D),
                coords = (LAT = Float64.(cp.meta["sites"]["LAT"]), LON = Float64.(cp.meta["sites"]["LON"])),
                calendar = SWGC.NoLeap365())
            g = SWGC.fit(rain(quick()), wd, quick_alg; seed = 1)
            θ = SWGC.params(g).blocks.RR.θ
            @test isfinite(θ.dependence.loglik) && θ.dependence.npairs == (9, 24)
            R = SWGC.simulate(g, 2005; nsim = 2, seed = 2)[:RR]
            @test size(R) == (D, 365, 2) && all(isfinite, R)
        end

        @testset "a site never wet in a regime" begin
            T = 366
            tr = cp.meta["truth"]
            hmm = SPSM.SmoothARPeriodicHMMSpatial(Float64.(tr["a"]), fixarray(tr["thetaA"]), fixarray(tr["thetaB"]),
                fixarray(tr["thetaR"]), T, cp.h; QMC_m = 30)
            R = copy(cp.R)
            R[1, cp.z .== 2] .= 0.0
            wd = SWGC.WeatherData((RR = R,), cp.dates; stations = collect(1:D), coords = (LAT = Float64.(cp.meta["sites"]["LAT"]),
                LON = Float64.(cp.meta["sites"]["LON"])))
            alg = ProductGenerator(Regimes(hmm, (cp.dates, cp.z); stations = 1:D);
                RR = Rain(amount = field_margins(), dependence = quick(ties = :jitter)))
            est = TwoStage(RR = (amount = field_margins_estimator(maxiters = 40), dependence = quick_alg.blocks.RR.dependence))
            g = @test_logs (:warn, r"regime 2 has 0 wet day") match_mode = :any SWGC.fit(alg, wd, est; seed = 1, solver = LBFGS())
            θ = SWGC.params(g).blocks.RR.θ
            @test (2, 1) in θ.amounts.fallback && isfinite(θ.dependence.loglik) && θ.dependence.npairs == (9, 24)
            @test θ.amounts.laws[2, 100, 1] == θ.amounts.laws[1, 100, 1]
        end
    end

    # ---------------------------------------------------------------- threads
    @testset "threads: one and several give the same bits" begin
        # one child with another number of threads, for the codepaper field and the multivariate one (pairwise.jl)
        script = """
        using StochasticWeatherGeneratorsSpaceTime, Random, Distributions, Dates, CSV, JSON
        using OptimizationOptimJL: LBFGS
        import ForwardDiff
        import StochasticWeatherGeneratorsCore as SWGC
        import StochasticWeatherGeneratorsBlocks as Blocks
        import StochasticWeatherGeneratorsSpaceTime as ST
        include($(repr(joinpath(@__DIR__, "helpers.jl"))))
        $MV_THREADS_PROBE
        println(join(threads_probe(), ";"))
        print(mv_threads_probe())
        """
        n = Threads.nthreads() == 1 ? 2 : 1
        child = readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $n -e $script`)
        @test child == join(threads_probe(), ";") * "\n" * mv_threads_probe()
    end
end
