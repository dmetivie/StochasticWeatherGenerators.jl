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
        X = ST.simulate_latent_field(Xoshiro(4), truth, f.h, Y, pd; lag = 3)
        @test all(isfinite, X)
        @test all(X[3, 11:15] .≥ 6) && all(X[1, 16:20] .≤ -6)
        # the other sites keep their bounds
        th = quantile.(Normal(), pd)
        @test all(X[Y .& (pd .< 1)] .≥ th[Y .& (pd .< 1)]) && all(X[.!Y .& (pd .> 0)] .≤ th[.!Y .& (pd .> 0)])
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
    end

    @testset "one site" begin
        h = zeros(1, 1)
        Y = rand(Xoshiro(2), 1, 40) .< 0.5
        pd = fill(0.5, 1, 40)
        X = ST.simulate_latent_field(Xoshiro(7), truth, h, Y, pd; lag = 5)
        @test size(X) == (1, 40) && all(X[Y] .≥ 0) && all(X[.!Y] .≤ 0)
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
        X = ST.simulate_latent_field(Xoshiro(9), truth, h, trues(D, N), zeros(D, N); lag = 3)
        C0, C1 = ST.covariance(truth, h, 0), ST.covariance(truth, h, 1)
        @test maximum(abs.(X * X' / N - C0)) < 0.1
        @test maximum(abs.(X[:, 2:end] * X[:, 1:end-1]' / (N - 1) - C1)) < 0.1
    end

    @testset "chunks" begin
        f = small_field(3, 30)
        @test_throws ArgumentError ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h; nchunks = 0)
        ℓ = ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h)
        for nchunks in (1, 2, 30, 31, 1000)
            @test ST.pairwise_loglikelihood(truth, f.Xobs, f.threshold, f.h; nchunks) ≈ ℓ rtol = 1e-12
        end
        # a fit with another chunking ends at the same optimum
        a = fitcov(f.Xobs, f.threshold, f.h; nchunks = 1)[2].loglik
        b = fitcov(f.Xobs, f.threshold, f.h; nchunks = 16)[2].loglik
        @test a ≈ b rtol = 1e-4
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
        # the solver has no default
        @test_throws UndefKeywordError ST.fit_covariance(f.Xobs, f.threshold, f.h, ST.COV_START;
            lower = ST.COV_LOWER, upper = ST.COV_UPPER, maxiters = 5)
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
    end
end
