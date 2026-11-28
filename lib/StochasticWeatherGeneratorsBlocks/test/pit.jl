# The probability integral transform of the amounts and the spreading of rounded amounts.

# the code of the paper, written out: amounts in (0, b], rounded to `step`, replaced by their rank after a jitter
function paper_spread(R; a, b, step = 0.1)
    spread = copy(R)
    for s in axes(R, 1)
        small = findall(r -> 0 < r <= b, view(R, s, :))
        jittered = R[s, small] .+ step .* (rand(length(small)) .- 0.5)
        spread[s, small] = a .+ (b - a) .* invperm(sortperm(jittered)) ./ length(small)
    end
    return spread
end

@testset "pit" begin
    @testset "spread_small_amounts" begin
        rng0 = Random.Xoshiro(8)
        R = round.(rand(rng0, 3, 400) .* 3; digits = 1)
        R[rand(rng0, 3, 400) .< 0.4] .= 0.0
        # the same stream gives the same result as the paper code on the global generator (J1)
        Random.seed!(7)
        ref = paper_spread(R; a = 0.1, b = 1.0)
        Random.seed!(7)
        rng = copy(Random.default_rng())
        out = B.spread_small_amounts(rng, R; a = 0.1, b = 1.0)
        @test out == ref
        Random.seed!(7)
        @test B.spread_small_amounts(R; a = 0.1, b = 1.0) == ref
        # the amounts above b and the dry days are untouched, the others are spread over (a, b] by rank
        @test out[R .> 1.0] == R[R .> 1.0] && out[R .== 0.0] == R[R .== 0.0]
        for s in 1:3
            small = findall(r -> 0 < r <= 1.0, R[s, :])
            @test length(unique(out[s, small])) == length(small)                 # the ties are broken
            @test all(0.1 .< out[s, small] .<= 1.0 + 1e-12)
            # the order of the amounts is kept, up to the jitter inside a rounding step
            @test issorted(R[s, small][sortperm(out[s, small])]; lt = (x, y) -> x < y - 0.1 - 1e-9) &&
                  maximum(abs, R[s, small][sortperm(out[s, small])] .- sort(R[s, small])) <= 0.1 + 1e-9
        end
        # the stations consume the stream in order
        r1 = Random.Xoshiro(3)
        a1 = B.spread_small_amounts(r1, R; a = 0.1, b = 1.0)
        r2 = Random.Xoshiro(3)
        a2 = B.spread_small_amounts(r2, R; a = 0.1, b = 1.0)
        @test a1 == a2 && rand(r1) == rand(r2)
        # nothing to spread: no draw and the same matrix
        big = fill(2.0, 2, 5)
        r3 = Random.Xoshiro(4)
        @test B.spread_small_amounts(r3, big; a = 0.1, b = 1.0) == big && rand(r3) == rand(Random.Xoshiro(4))
        # a single small amount goes to the top of (a, b]
        one_small = [0.5 2.0 3.0]
        @test B.spread_small_amounts(Random.Xoshiro(1), one_small; a = 0.1, b = 1.0)[1] == 1.0
    end

    @testset "pit of the amounts" begin
        K, T, D, N = 2, 366, 3, 3000
        tail = EGPD(1.2, 3.0, 0.2)
        laws = [B.SplicedDistribution(0.25 + 0.2 * (k - 1), Uniform(0.1, 1.0), tail, 1.0) for k in 1:K, t in 1:T, s in 1:D]
        rng = Random.Xoshiro(1)
        z, n2t = rand(rng, 1:K, N), rand(rng, 1:T, N)
        R = [rand(rng) < 0.4 ? 0.0 : max(round(rand(rng, laws[z[n], n2t[n], s]); digits = 1), 0.1) for s in 1:D, n in 1:N]
        spec = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)
        caches = (laws = laws, expmix = nothing, mixtures = nothing)
        d = B.AmountFitData(R, BitMatrix(R .> 0), 3:N, fill(NaN, D, N), z, n2t, K, T, spec, nothing, caches)
        U = B.pit(d)
        @test size(U) == (D, N)
        # NaN where dry or outside the days of the fit, the cdf of the law of the day elsewhere
        @test all(isnan, U[:, 1:2]) && all(isnan(U[s, n]) == (R[s, n] == 0) for s in 1:D, n in 3:N)
        @test all(U[s, n] == cdf(laws[z[n], n2t[n], s], R[s, n]) for s in 1:D, n in 3:N if R[s, n] > 0)
        @test all(0 .<= filter(!isnan, U) .<= 1)
        # rounded amounts tie, and the jitter breaks the ties and makes the levels uniform again
        small = [(s, n) for s in 1:D, n in 3:N if 0 < R[s, n] <= 1.0]
        @test length(unique(U[s, n] for (s, n) in small)) < length(small) ÷ 2
        Uj = B.pit(d; ties = :jitter, rng = Random.Xoshiro(7))
        # within a station and a regime the spread amounts have distinct levels
        @test all(length(unique(Uj[s, n] for (s, n) in small if s == i && z[n] == k)) == count(((s, n),) -> s == i && z[n] == k, small)
                  for i in 1:D, k in 1:K)
        @test isequal(isnan.(Uj), isnan.(U)) && isequal(Uj[:, 3:N][R[:, 3:N] .> 1.0], U[:, 3:N][R[:, 3:N] .> 1.0])
        wetU = filter(!isnan, vec(Uj))
        @test isapprox(mean(wetU), 0.5; atol = 0.03) && isapprox(var(wetU), 1 / 12; atol = 0.01)
        @test isequal(B.pit(d; ties = :jitter, rng = Random.Xoshiro(7)), Uj)
        @test !isequal(B.pit(d; ties = :jitter, rng = Random.Xoshiro(8)), Uj)
        # the jitter is the one of spread_small_amounts on the days of the fit, with the generator of the call
        Rj = copy(R)
        Rj[:, 3:N] = B.spread_small_amounts(Random.Xoshiro(7), R[:, 3:N]; a = 0.1, b = 1.0, step = 0.1)
        @test all(Uj[s, n] == cdf(laws[z[n], n2t[n], s], Rj[s, n]) for s in 1:D, n in 3:N if R[s, n] > 0)
        Uc = B.pit(d; ties = :jitter, rng = Random.Xoshiro(7), resolution = 0.5)
        @test !isequal(Uc, Uj)
        Random.seed!(3)
        a1 = B.pit(d; ties = :jitter)
        Random.seed!(3)
        @test isequal(B.pit(d; ties = :jitter), a1)
        # only the two kinds of ties exist
        @test_throws ArgumentError B.pit(d; ties = :rank)
        # a Mixture has no body to spread
        mixes = [MixtureModel([Exponential(2.0), Exponential(8.0)], [0.6, 0.4]) for k in 1:K, t in 1:T, s in 1:D]
        dm = B.AmountFitData(R, BitMatrix(R .> 0), 3:N, fill(NaN, D, N), z, n2t, K, T, Mixture(Exponential, 2), nothing,
            (laws = nothing, expmix = nothing, mixtures = mixes))
        Um = B.pit(dm)
        @test all(Um[s, n] == cdf(mixes[1, 1, 1], R[s, n]) for s in 1:D, n in 3:N if R[s, n] > 0)
        err = try B.pit(dm; ties = :jitter) catch e e end
        @test err isa ArgumentError && occursin("not available", err.msg) && occursin("Mixture", err.msg)
        # exponential mixtures are kept as weights and scales
        w = zeros(2, T, K, D)
        sc = zeros(2, T, K, D)
        w[1, :, :, :] .= 0.6
        w[2, :, :, :] .= 0.4
        sc[1, :, :, :] .= 2.0
        sc[2, :, :, :] .= 8.0
        de = B.AmountFitData(R, BitMatrix(R .> 0), 3:N, fill(NaN, D, N), z, n2t, K, T, Mixture(Exponential, 2), nothing,
            (laws = nothing, expmix = (w, sc), mixtures = nothing))
        @test isequal(isnan.(B.pit(de)), isnan.(Um)) && filter(!isnan, B.pit(de)) ≈ filter(!isnan, Um)
    end

    @testset "pit of a fitted generator" begin
        fd = fixture_data()
        wd, z = fd.wd, fd.z
        N = length(z)
        RR = Matrix{Float64}(wd[:RR])
        t = [SWGC.period_index(SWGC.Leap366(), d) for d in dates(wd)]
        hmm = SPSM.SmoothARPeriodicHMM(2, 3, 366; memory = 1, season = (A = 1, B = 1))
        frozen = Regimes(hmm, (DATE = collect(dates(wd)), z = z); stations = ["1", "2", "3"])
        margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 0, init = (κ = 1.0, σ = 5.0, ξ = 0.8),
            solver = NelderMead(), maxiters = 60); at = 1.0)
        mixture = Mixture(Exponential, 2; em = (maxiter = 30, tol = 1e-3, robust = true))
        for amount in (margins, mixture)
            g = SWGC.fit(wd, ProductGenerator(frozen; RR = Rain(occurrence = Occurrence(from = :data), amount = amount));
                seed = 1, solver = LBFGS(), verbose = false)
            fb = g[:RR]
            dts, U = B.pit(g, :RR)
            @test dts == collect(dates(wd)) && size(U) == (3, N)
            @test all(isnan(U[s, n]) == (RR[s, n] == 0) for s in 1:3, n in 1:N)
            for n in 1:61:N, s in 1:3
                RR[s, n] > 0 && @test U[s, n] == cdf(B.marginal(fb, s, z[n], t[n]), RR[s, n])
            end
            @test all(0 .<= filter(!isnan, U) .<= 1)
            # data that is given has its regimes decoded: the first day has none
            d = SWGC.decode(g, wd)
            dts2, U2 = B.pit(g, :RR, wd)
            @test dts2 == dts && all(isnan, U2[:, 1])
            for n in 2:61:N, s in 1:3
                RR[s, n] > 0 && @test U2[s, n] == cdf(B.marginal(fb, s, d.regime[n-1], t[n]), RR[s, n])
            end
        end
        # without regimes, with the stations of the data in another order, with ties broken
        g1 = SWGC.fit(wd, ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(from = :data), amount = margins));
            seed = 1, solver = LBFGS(), verbose = false)
        _, U1 = B.pit(g1, :RR)
        @test all(isnan(U1[s, n]) == (RR[s, n] == 0) for s in 1:3, n in 1:N)
        rev = WeatherData((RR = RR[end:-1:1, :],), dates(wd); stations = reverse(stations(wd)))
        @test isequal(B.pit(g1, :RR, rev).U, U1)
        @test_throws ArgumentError B.pit(g1, :RR, WeatherData((RR = RR[1:2, :],), dates(wd); stations = stations(wd)[1:2]))
        Ujit = B.pit(g1, :RR; ties = :jitter, rng = Random.Xoshiro(1)).U
        small = [(s, n) for s in 1:3, n in 1:N if 0 < RR[s, n] <= 1.0]
        @test length(unique(Ujit[s, n] for (s, n) in small)) > length(unique(U1[s, n] for (s, n) in small))
        # a block without amounts has no probability integral transform
        go = SWGC.fit(wd, ProductGenerator(NoRegimes(); RR = Rain(amount = nothing, copula = nothing)); seed = 1, solver = LBFGS(),
            verbose = false)
        err = try B.pit(go, :RO) catch e e end
        @test err isa ArgumentError && occursin("amounts", err.msg)
        @test_throws ArgumentError B.pit(g1, :TX)
        @test_throws ArgumentError B.pit(g1, :RR; ties = :rank)
        # the reserved forms stay reserved
        @test_throws ArgumentError B.pit()
        @test_throws ArgumentError B.pit(3)
    end
end
