# The Empirical margin: plotting positions with ties, the logistic tails, the floor, the atom of a censored variable,
# the pooling of dry sites, and degenerate cells.

# the tables of the values v at one site, with one label and one season level
function one_table(v; lower = -Inf)
    dts = collect(Date(2001):Day(1):Date(2001)+Day(length(v) - 1))
    return MST.empirical_tables(reshape(Float64.(v), 1, :), MST.labels(nothing, dts), ones(Int, 366), 1; lower)
end
cells(T, c) = (T.x[MST._cellrange(T, c)], T.F[MST._cellrange(T, c)])

@testset "Empirical" begin
    @testset "plotting positions with ties" begin
        x, F, a, b = MST._table([5.0, 2, 1, 3, 2])
        @test x == [1, 2, 3, 5] && F ≈ [0.1, 0.4, 0.7, 0.9]
        x, F, a, b = MST._table([3.0, 3.0])
        @test x == [3.0] && F == [0.5] && isnan(a) && isnan(b)
        x, F, a, b = MST._table(Float64[])
        @test isempty(x) && isnan(a)
        # each value of the data goes to the level of its ties and back to itself
        v = round.(rand(Xoshiro(1), Gamma(0.7, 4), 400); digits = 1)
        T = one_table(v)
        x, F = cells(T, 1)
        @test all(MST._cell_quantile(T, 1, MST._cell_cdf(T, 1, y)) ≈ y for y in v)
        @test [MST._cell_cdf(T, 1, y) for y in x] == F
        @test [MST._cell_quantile(T, 1, u) for u in F] == x
    end

    @testset "the logistic fit" begin
        for (x, w) in (([0.0, 1.0], [1, 1]), ([1.0, 2.0], [4, 1]), (sort(randn(Xoshiro(2), 50)), ones(50)),
                ([0.1, 0.2, 0.3, 5.0, 40.0], [30, 10, 5, 2, 1]))
            q = [(sum(w[1:j-1]) + (w[j] + 1) / 2 - 0.5) / sum(w) for j in eachindex(x)]
            a, b = MST._logistic_fit(x, w, q)
            p = @. 1 / (1 + exp(-(a + b * x)))
            @test b > 0
            @test abs(sum(w .* (q .- p))) < 1e-8 && abs(sum(w .* (q .- p) .* x)) < 1e-8 * max(1, maximum(abs, x))
        end
        a, b = MST._logistic_fit([0.0, 1.0], [1, 1], [0.25, 0.75])            # two points: the curve goes through both
        @test a ≈ log(1 / 3) && a + b ≈ log(3)
    end

    @testset "continuous monotone logistic tails" begin
        v = randn(Xoshiro(3), 300) .* 2 .+ 1
        T = one_table(v)
        @test T.floor[1] == -Inf
        x, F = cells(T, 1)
        a, b = T.a[1], T.b[1]
        n = length(x)
        cdf1(y) = MST._cell_cdf(T, 1, y)
        # continuous at the ends of the data
        @test cdf1(prevfloat(x[1])) ≈ F[1] && cdf1(nextfloat(x[n])) ≈ F[n]
        # nondecreasing, strictly in the tails, with limits 0 and 1
        ys = range(x[1] - 20, x[n] + 20; length = 5001)
        c = cdf1.(ys)
        @test issorted(c) && all(<(F[1]), cdf1.(ys[ys .< x[1]])) && all(>(F[n]), cdf1.(ys[ys .> x[n]]))
        @test cdf1(-1e6) < 1e-100 && cdf1(1e6) == 1
        # beyond the data, the tails are the logistic ones, conditionally on being beyond
        L(y) = 1 / (1 + exp(-(a + b * y)))
        for y in (x[n] + 0.1, x[n] + 3, x[n] + 10)
            @test (1 - cdf1(y)) / (1 - F[n]) ≈ (1 - L(y)) / (1 - L(x[n]))
        end
        for y in (x[1] - 0.1, x[1] - 3, x[1] - 10)
            @test cdf1(y) / F[1] ≈ L(y) / L(x[1])
        end
        # the quantile is the inverse of the cdf, in the tails too
        us = [1e-12; 1e-6; range(0.001, 0.999; length = 999); 1 - 1e-6; 1 - 1e-12]
        q = [MST._cell_quantile(T, 1, u) for u in us]
        @test issorted(q) && all(isfinite, q)
        @test all(isapprox(cdf1(q[i]), us[i]; rtol = 1e-8) for i in eachindex(us))
        @test all(isapprox(MST._cell_quantile(T, 1, cdf1(y)), y; atol = 1e-8) for y in range(x[1] - 5, x[n] + 5; length = 501))
    end

    @testset "the floor of nonnegative data" begin
        v = rand(Xoshiro(4), Gamma(0.8, 5), 300)
        T = one_table(v)
        x, F = cells(T, 1)
        @test T.floor[1] == 0
        cdf1(y) = MST._cell_cdf(T, 1, y)
        @test cdf1(0.0) == 0 && cdf1(-1.0) == 0 && cdf1(x[1] / 2) < F[1] && cdf1(prevfloat(x[1])) ≈ F[1]
        @test issorted(cdf1.(range(0, x[1]; length = 1000)))
        @test all(y -> 0 <= y <= x[1], (MST._cell_quantile(T, 1, u) for u in (floatmin(), 1e-300, 1e-12, F[1] / 2)))
        @test cdf1(MST._cell_quantile(T, 1, F[1] / 2)) ≈ F[1] / 2
        # with a negative value there is no floor
        @test one_table([v; -0.5]).floor[1] == -Inf
        # without ZeroInflated, zeros are values: an atom at the bottom of the table, and the inverse below it is 0
        w = [zeros(100); v[1:100]]
        T = one_table(w)
        x, F = cells(T, 1)
        @test x[1] == 0 && F[1] ≈ 0.25 && T.floor[1] == 0
        @test MST._cell_quantile(T, 1, 0.1) == 0 && MST._cell_quantile(T, 1, 0.3) > 0
    end

    @testset "the atom of a censored variable" begin
        rng = Xoshiro(5)
        dts = days_of(2001:2010)
        N = length(dts)
        y = [rand(rng) < 0.3 ? 0.0 : rand(rng, Gamma(0.7, 6)) for _ in 1:N]
        lab = MST.labels(nothing, dts)
        m = MST.fit_margin(ZeroInflated(Empirical()), reshape(y, 1, :), lab; season = 0)
        p0 = count(==(0), y) / N
        @test all(==(p0), m.p0) && all(≈(quantile(Normal(), p0)), m.threshold) && m.lower == 0
        T = m.body
        x, F = cells(T, 1)
        @test x == sort(filter(>(0), y)) && T.floor[1] == 0
        # values at or below lower have no latent value; above, Φ(latent) = p₀ + (1 - p₀) F(y), beyond the data too
        @test isnan(MST._latent(m, 0.0, 1, 10, 1)) && isnan(MST._latent(m, -1.0, 1, 10, 1))
        for v in (x[1] / 2, x[1], x[50], x[end], x[end] + 1, x[end] + 5)
            @test cdf(Normal(), MST._latent(m, v, 1, 10, 1)) ≈ p0 + (1 - p0) * MST._cell_cdf(T, 1, v)
        end
        @test 1 - cdf(Normal(), MST._latent(m, x[end] + 5, 1, 10, 1)) ≈ (1 - p0) * (1 - MST._cell_cdf(T, 1, x[end] + 5))
        # simulated from Gaussian latent values: P(Y = 0) = p₀ and P(Y > y) = (1 - p₀)(1 - F(y)) beyond the data
        M = 400_000
        Z = randn(Xoshiro(6), 1, M)
        Ys = MST.from_latent((P = m,), Z, ones(Int, M), fill(10, M)).P
        @test all(>=(0), Ys)
        @test abs(count(==(0), Ys) / M - p0) < 5 * sqrt(p0 * (1 - p0) / M)
        for v in (x[end], x[end] + 10)
            p = (1 - p0) * (1 - MST._cell_cdf(T, 1, v))
            @test abs(count(>(v), Ys) / M - p) < 5 * sqrt(p / M) + 1e-5
        end
        # the inverse at the threshold is lower; NaN is lower
        @test MST._value(m, m.threshold[1, 1, 1], 1, 1, 1) == 0 && MST._value(m, NaN, 1, 1, 1) == 0
        @test MST._value(m, m.threshold[1, 1, 1] + 1e-3, 1, 1, 1) > 0
    end

    @testset "pooling of dry sites" begin
        rng = Xoshiro(7)
        dts = days_of(2001:2001)
        N = length(dts)
        lab = MST.labels(nothing, dts)
        wet(p) = [rand(rng) < p ? rand(rng, Gamma(0.7, 6)) : 0.0 for _ in 1:N]
        X = permutedims(hcat(wet(0.08), wet(0.5), wet(0.5), wet(0.5)))
        npos(s) = count(>(0), X[s, :])
        @test npos(1) < 50 && 1 - npos(1) / N >= 0.8
        dist = [0 3 2 1; 3 0 1 2; 2 1 0 3; 1 2 3 0.0]
        m = MST.fit_margin(ZeroInflated(Empirical()), X, lab; season = 0, distances = dist)
        T = m.body
        @test T.npooled == [2, 1, 1, 1]
        @test cells(T, 1)[1] == sort([filter(>(0), X[1, :]); filter(>(0), X[4, :])])  # the nearest site is 4
        @test cells(T, 2)[1] == sort(filter(>(0), X[2, :]))
        # p₀ stays the site's own
        @test m.p0[1, 1, 1] ≈ 1 - npos(1) / N
        # sites are added until there are 50 values above lower
        X3 = permutedims(hcat(wet(0.03), wet(0.03), wet(0.03), wet(0.6)))
        @test sum(count(>(0), X3[s, :]) for s in 1:3) < 50
        T3 = MST.fit_margin(ZeroInflated(Empirical()), X3, lab; season = 0, distances = [abs(i - j) * 1.0 for i in 1:4, j in 1:4]).body
        @test T3.npooled[1] == 4 && length(cells(T3, 1)[1]) >= 50
        # no pooling with 50 values above lower, or fewer than 80 % at or below it
        rng = Xoshiro(8)
        long = days_of(2001:2004)
        Xl = permutedims(hcat([rand(rng) < 0.15 ? 1.0 + rand(rng) : 0.0 for _ in long], ones(length(long))))
        @test count(>(0), Xl[1, :]) >= 50
        @test MST.fit_margin(ZeroInflated(Empirical()), Xl, MST.labels(nothing, long); season = 0,
            distances = [0 1; 1 0.0]).body.npooled == [1, 1]
        Xs = [zeros(1, 7) ones(1, 13) .+ (1:13)'; ones(1, 20)]
        short = dts[1:20]
        @test MST.fit_margin(ZeroInflated(Empirical()), Xs, MST.labels(nothing, short); season = 0,
            distances = [0 1; 1 0.0]).body.npooled == [1, 1]
        # pooling needs the distances; one site never pools
        @test occursin("distances", message(() -> MST.fit_margin(ZeroInflated(Empirical()), X, lab; season = 0)))
        @test MST.fit_margin(ZeroInflated(Empirical()), X[1:1, :], lab; season = 0).body.npooled == [1]
        # the default is R's rule; `pool = nothing` keeps each cell's own values, and needs no distances
        @test MST.fit_margin(ZeroInflated(Empirical(); pool = NearestSites(min_values = 50, dry_fraction = 0.8)), X,
            lab; season = 0, distances = dist).body.x == T.x
        mn = MST.fit_margin(ZeroInflated(Empirical(); pool = nothing), X, lab; season = 0)
        @test mn.body.npooled == [1, 1, 1, 1] && cells(mn.body, 1)[1] == sort(filter(>(0), X[1, :]))
        @test all(cells(mn.body, c) == cells(T, c) for c in 2:4) && mn.p0 == m.p0
        own = MST.fit_margin(ZeroInflated(Empirical()), X[1:1, :], lab; season = 0).body
        @test (mn.body.a[1], mn.body.b[1]) == (own.a[1], own.b[1])
        # maxdist stops before 50 values: the sites at 1 and 2 are read, not the one at 3
        d4 = [abs(i - j) * 1.0 for i in 1:4, j in 1:4]
        T2 = MST.fit_margin(ZeroInflated(Empirical(); pool = NearestSites(maxdist = 2)), X3, lab; season = 0,
            distances = d4).body
        @test T2.npooled[1] == 3 && cells(T2, 1)[1] == sort(filter(>(0), vec(X3[1:3, :])))
        @test length(cells(T2, 1)[1]) < 50
        # min_values, and dry_fraction exactly at the fraction of the cell (7 of 20 days at lower)
        @test MST.fit_margin(ZeroInflated(Empirical(); pool = NearestSites(min_values = 1)), X3, lab; season = 0,
            distances = d4).body.npooled == [1, 1, 1, 1]
        fs(f) = MST.fit_margin(ZeroInflated(Empirical(); pool = NearestSites(dry_fraction = f)), Xs,
            MST.labels(nothing, short); season = 0, distances = [0 1; 1 0.0]).body
        @test fs(0.35).npooled == [2, 1] && fs(0.36).npooled == [1, 1]
        @test cells(fs(0.35), 1)[1] == sort(unique([Xs[1, 8:20]; Xs[2, :]]))
    end

    @testset "degenerate cells" begin
        dts = days_of(2001:2002)
        N = length(dts)
        lab = MST.labels(nothing, dts)
        Z = reshape([-3.0, -0.5, 0.0, 0.7, 2.5], 1, :)
        inverse(m, Z) = MST.from_latent((V = m,), Z, ones(Int, size(Z, 2)), fill(100, size(Z, 2))).V
        # constant data: the latent value is 0, the inverse the constant
        m = MST.fit_margin(Empirical(), fill(3.0, 1, N), lab; season = 0)
        @test MST._latent(m, 3.0, 1, 5, 1) ≈ 0 atol = 1e-12
        @test all(==(3.0), inverse(m, Z))
        # censored without any value at lower: no atom
        y = rand(Xoshiro(9), Gamma(2, 1), N)
        m = MST.fit_margin(ZeroInflated(Empirical()), reshape(y, 1, :), lab; season = 0)
        @test all(==(0), m.p0) && all(==(-Inf), m.threshold)
        Zy, _ = MST.latent_field((V = m,), (V = reshape(y, 1, :),), lab)
        @test all(isfinite, Zy) && MST.from_latent((V = m,), Zy, lab.z, lab.n2t).V ≈ reshape(y, 1, :)
        # cells with 0, 1 or 2 values above lower (per season level, one site so no pooling)
        y = zeros(N)
        y[[d for d in eachindex(dts) if month(dts[d]) == 4][1]] = 2.0             # one value in spring
        y[[d for d in eachindex(dts) if month(dts[d]) in (7, 8)][[3, 40]]] .= [1.0, 4.0]  # two in summer
        m = MST.fit_margin(ZeroInflated(Empirical()), reshape(y, 1, :), lab; season = FOUR)
        T = m.body
        @test [length(cells(T, c)[1]) for c in 1:4] == [0, 1, 2, 0]
        winter, spring, summer = 15, 100, 200
        @test m.p0[1, winter, 1] == 1 && isinf(m.threshold[1, winter, 1])
        @test all(==(0), inverse(m, Z))                                   # spring: p₀ = 183/184, threshold 2.55
        Zs = Z .+ 10                                                   # far above the thresholds
        out(t) = MST.from_latent((V = m,), Zs, ones(Int, 5), fill(t, 5)).V
        @test all(==(0), out(winter)) && all(==(2.0), out(spring))
        @test issorted(vec(out(summer))) && all(y -> 0 < y < Inf, out(summer))
        @test MST._latent(m, 2.0, 1, spring, 1) ≈ quantile(Normal(), m.p0[1, spring, 1] + (1 - m.p0[1, spring, 1]) / 2)
        @test all(isnan, (MST._latent(m, 0.0, 1, t, 1) for t in (winter, spring, summer)))
    end

    @testset "a level without days takes the label's year" begin
        dts = days_of(2001:2003)
        z = [month(d) in 6:8 ? 1 : rand(Xoshiro(dayofyear(d)), 1:2) for d in dts]
        lab = MST.labels((dts, z), dts)
        y = randn(Xoshiro(10), length(dts)) .+ z
        T = MST.fit_margin(Empirical(), reshape(y, 1, :), lab; season = FOUR).body
        c = MST._cell(T, 3, 2, 1)                                     # summer, label 2
        @test cells(T, c)[1] == sort(y[z .== 2])
        @test cells(T, MST._cell(T, 3, 1, 1))[1] == sort(y[(z .== 1) .& (month.(dts) .∈ Ref(6:8))])
        # the censored atom likewise
        w = [z[n] == 2 && isodd(n) ? 0.0 : 1.0 + rand(Xoshiro(n)) for n in eachindex(dts)]
        m = MST.fit_margin(ZeroInflated(Empirical()), reshape(w, 1, :), lab; season = FOUR)
        @test m.p0[2, 200, 1] ≈ count(==(0), w[z .== 2]) / count(==(2), z)
        @test m.p0[1, 200, 1] == 0
        # a smooth season has no levels
        @test occursin("Empirical(standardize = d)", message(() ->
            MST.fit_margin(Empirical(), reshape(y, 1, :), lab; season = 1)))
    end
end
