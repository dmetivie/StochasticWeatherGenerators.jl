# The Parametric margin, the atom of a censored variable, the standardization, and the latent field with its inverse.

# the Kolmogorov-Smirnov distance of u to the uniform law
function ks_uniform(u)
    v = sort(vec(u))
    n = length(v)
    return maximum(max(abs(v[i] - i / n), abs(v[i] - (i - 1) / n)) for i in 1:n)
end

# the bytes allocated by `from_latent!` on the columns `days`
alloc_days(Y, ms, Z, z, t, days) = @allocated MST.from_latent!(Y, ms, Z, z, t, days)

period_indices(dts) = [SWGC.period_index(SWGC.Leap366(), d) for d in dts]

@testset "margins" begin
    @testset "Parametric: the PIT is uniform" begin
        dts = days_of(1981:2010)
        N, t = length(dts), period_indices(dts)
        z = rand(Xoshiro(11), 1:2, N)
        lab = MST.labels((dts, z), dts)
        α = [0.8, 1.5]
        θ(k, t, s) = k * s * exp(0.4cos(2π * t / 366))
        rng = Xoshiro(12)
        Y = [rand(rng, Gamma(α[z[n]], θ(z[n], t[n], s))) for s in 1:2, n in 1:N]
        m = MST.fit_margin(Parametric(Gamma; season = 1), Y, lab; season = FOUR, solver = LBFGS())
        @test m.body isa MST.ParametricCurves && size(m.body.dists) == (2, 366, 2) && m.body.shift == 0
        @test all(==(0), m.p0) && all(==(-Inf), m.threshold) && m.lower == -Inf && m.scale === nothing
        u = [cdf(m.body.dists[z[n], t[n], s], Y[s, n]) for s in 1:2, n in 1:N]
        for s in 1:2, k in 1:2
            v = u[s, z .== k]
            @test ks_uniform(v) < 1.95 / sqrt(length(v))
        end
        for s in 1:2, k in 1:2, τ in (1, 90, 183, 270)
            @test mean(m.body.dists[k, τ, s]) ≈ α[k] * θ(k, τ, s) rtol = 0.1
        end
        Z, _ = MST.latent_field((Y = m,), (Y = Y,), lab)
        @test cdf.(Normal(), Z) ≈ clamp.(u, 1e-6, 1 - 1e-6)
        Yr = MST.from_latent((Y = m,), Z, z, t).Y
        @test count(isapprox.(Yr, Y; rtol = 1e-8)) >= length(Y) - 2
    end

    @testset "Parametric with monthly levels: the MLE of each month" begin
        dts = days_of(1991:2000)
        N, t = length(dts), period_indices(dts)
        rng = Xoshiro(13)
        Y = [10 + 8cos(2π * t[n] / 366) + (1 + s) * randn(rng) for s in 1:2, n in 1:N]
        m = MST.fit_margin(Parametric(Normal), Y, MST.labels(nothing, dts); season = Monthly(), solver = LBFGS())
        for s in 1:2, mo in (1, 2, 7, 12)
            y = Y[s, month.(dts) .== mo]
            d = m.body.dists[1, t[findfirst(d -> month(d) == mo, dts)], s]
            @test d.μ ≈ mean(y) atol = 1e-3
            @test d.σ ≈ sqrt(mean((y .- mean(y)) .^ 2)) atol = 1e-3
        end
        @test m.body.dists[1, 60, 1] == m.body.dists[1, 32, 1]                     # 29 February is in February
    end

    @testset "Parametric: pooling of dry cells" begin
        dts = days_of(2001:2010)
        N = length(dts)
        z = seasonal_chain(Xoshiro(30), dts, _ -> [0.7 0.3; 0.4 0.6])
        lab = MST.labels((dts, z), dts)
        t = lab.n2t
        two = findall(==(2), z)
        rng = Xoshiro(31)
        X = [rand(rng) < 0.5 ? rand(rng, Gamma(0.8, 5)) : 0.0 for s in 1:3, n in 1:N]
        X[1, two] .= 0
        X[1, two[[10, 400, 900]]] .= [0.3, 0.4, 20.0]                     # label 2 has 3 wet days at site 1
        dist = [0 1 2; 1 0 1; 2 1 0.0]
        b = Blocks.season_basis(1)
        # the seasonal Gamma of the values y at the period indices τ, alone
        alone(y, τ) = MST._model(SPSM.fit_mle(MST._with_starts(SPSM.SmoothDistribution(Gamma, 366; season = b), Gamma, y,
            ones(Int, length(y)), 1), y; n2t = τ, solver = LBFGS()))
        spec = ZeroInflated(Parametric(Gamma))
        m = MST.fit_margin(spec, X, lab; season = 1, distances = dist, solver = LBFGS())
        P = m.body
        @test size(P.npooled) == (1, 2, 3) && P.level == ones(Int, 366)
        @test P.npooled[1, :, :] == [1 1 1; 2 1 1]
        @test repr(P) == "ParametricCurves{Gamma}(2 labels, 3 sites, 1 pooled cell)"
        # the cell fits its 3 values and those of the nearest site on the days of label 2, each at its period index
        own, near = two[X[1, two] .> 0], two[X[2, two] .> 0]
        pooled = alone([X[1, own]; X[2, near]], t[[own; near]])
        @test all(P.dists[2, τ, 1] == pooled(τ) for τ in 1:366)
        # the other cells are fitted on their own values, bit for bit
        own1 = findall((z .== 1) .& (X[1, :] .> 0))
        mine = alone(X[1, own1], t[own1])
        @test all(P.dists[1, τ, 1] == mine(τ) for τ in 1:366)
        # (sites 2 and 3 never pool: their cells are the fit without pooling, below)
        # p₀ stays the site's own
        @test m.p0[:, :, 1:1] == MST._atom(X[1:1, :], lab, 0.0, 1; solver = LBFGS())
        # alone, the 3 values cannot be fitted: the error names the label, the site and the number of values
        msg = message(() -> MST.fit_margin(spec, X[1:1, :], lab; season = 1, solver = LBFGS()))
        @test occursin("label 2 at site 1 fails, on its 3 values", msg) && occursin("smaller season", msg)
        # a cell without wet days: p₀ = 1, and its law is fitted on the nearest site's values
        X0 = copy(X)
        X0[1, two] .= 0
        spec0 = ZeroInflated(Parametric(Gamma; season = 1); season = 0)
        m0 = MST.fit_margin(spec0, X0, lab; season = FOUR, distances = dist, solver = LBFGS())
        @test m0.body.npooled[1, :, 1] == [1, 2] && all(==(1), m0.p0[2, :, 1]) && all(==(Inf), m0.threshold[2, :, 1])
        @test all(m0.body.dists[2, τ, 1] == alone(X0[2, near], t[near])(τ) for τ in 1:366)
        Z, _ = MST.latent_field((RR = m0,), (RR = X0,), lab)
        @test all(isnan, Z[1, two]) && all(==(0), MST.from_latent((RR = m0,), fill(8.0, 3, N), z, t).RR[1, two])
        # alone, the cell keeps the start of the site's values, with a warning
        m1 = @test_logs (:warn, r"no weight") MST.fit_margin(spec0, X0[1:1, :], lab; season = FOUR, solver = LBFGS())
        @test m1.body.npooled == ones(Int, 1, 2, 1) && all(d -> isfinite(Distributions.shape(d)), m1.body.dists)
        # with an indicator season, a cell is a (level, label) and pools on the days of its level, as an Empirical table
        summer = [n for n in two if Blocks.season_of_index(FOUR, t[n]) == 3]
        XS = [rand(rng) < 0.5 ? rand(rng, Gamma(0.8, 5)) : 0.0 for s in 1:3, n in 1:N]
        XS[1, summer] .= 0
        XS[1, summer[[3, 30, 60]]] .= [1.0, 3.0, 8.0]
        mS = MST.fit_margin(ZeroInflated(Parametric(Gamma)), XS, lab; season = FOUR, distances = dist, solver = LBFGS())
        T = MST.fit_margin(ZeroInflated(Empirical()), XS, lab; season = FOUR, distances = dist).body
        @test mS.body.level == T.level && size(mS.body.npooled) == (4, 2, 3)
        @test [mS.body.npooled[l, k, s] for l in 1:4, k in 1:2, s in 1:3] == [T.npooled[MST._cell(T, l, k, s)] for l in 1:4, k in 1:2, s in 1:3]
        @test findall(>(1), mS.body.npooled) == [CartesianIndex(3, 2, 1)]
        v = [filter(>(0), XS[1, summer]); filter(>(0), XS[2, summer])]
        g, d = Distributions.fit_mle(Gamma, v), mS.body.dists[2, 200, 1]
        @test Distributions.shape(d) ≈ Distributions.shape(g) rtol = 1e-3
        @test Distributions.scale(d) ≈ Distributions.scale(g) rtol = 1e-3
        # the cells of a NamedTuple season: the common refinement of its indicators, the year when one is smooth
        b4, bm = Blocks.season_basis(FOUR), Blocks.season_basis(Monthly())
        @test MST._pool_levels((α = SPSM.ConstantBasis(), θ = b4)) == MST._levels(b4)
        @test MST._pool_levels((α = bm, θ = b4)) == MST._levels(bm)
        @test MST._pool_levels((α = b, θ = b4)) == (ones(Int, 366), 1)
        # saved and loaded; a file written before the pooling has one level and no site pooled
        @test SWGC.from_plain(SWGC.to_plain(P)).npooled == P.npooled
        tree = SWGC.to_plain(P)
        delete!(tree["fields"], "npooled")
        delete!(tree["fields"], "level")
        old = SWGC.from_plain(tree)
        @test old.npooled == ones(Int, 1, 2, 3) && old.level == ones(Int, 366) && old.dists == P.dists
        # pooling needs the distances
        @test occursin("distances", message(() -> MST.fit_margin(spec, X, lab; season = 1, solver = LBFGS())))
        # `pool = nothing` fits each cell on its own values: the cell of 3 values fails as alone, the others are the same
        nopool = ZeroInflated(Parametric(Gamma); pool = nothing)
        msg = message(() -> MST.fit_margin(nopool, X, lab; season = 1, solver = LBFGS()))
        @test occursin("label 2 at site 1 fails, on its 3 values", msg)
        mn = MST.fit_margin(nopool, X[2:3, :], lab; season = 1, solver = LBFGS())
        @test mn.body.dists == P.dists[:, :, 2:3] && all(==(1), mn.body.npooled)
        # no site within maxdist: the cell keeps its own values
        far(d) = ZeroInflated(Parametric(Gamma); pool = NearestSites(maxdist = d))
        @test message(() -> MST.fit_margin(far(0.5), X, lab; season = 1, distances = dist, solver = LBFGS())) == msg
        @test MST.fit_margin(far(1), X, lab; season = 1, distances = dist, solver = LBFGS()).body.dists == P.dists
        # with pooling, a strong shrinkage pulls the pooled cell to the fit of the site's own values over all labels
        coefs(m, k) = SPSM.column(m.family.spec, m.ps, k)
        wet1 = findall(>(0), X[1, :])
        θ1 = coefs(alone(X[1, wet1], t[wet1]), 1)
        shrunk(λ, X) = MST.fit_margin(ZeroInflated(Parametric(Gamma)), X, lab; season = 1, distances = dist,
            solver = LBFGS(), shrinkage = λ).body
        S = shrunk(1e7, X)
        @test S.npooled == P.npooled && norm(coefs(S.models[1], 2) - θ1) < 1e-3 < norm(coefs(P.models[1], 2) - θ1)
        # a site with fewer than two values of its own shrinks toward the fit of the values it pools, with a warning: a
        # strong shrinkage gives its two labels the same law
        X1 = copy(X)
        X1[1, :] .= 0
        X1[1, two[10]] = 2.0
        S1 = @test_logs (:warn, r"site 1 has 1 value above 0.0; the target of its shrinkage") match_mode=:any shrunk(1e7, X1)
        P1 = shrunk(0.0, X1)
        labelgap(m) = norm(coefs(m, 1) - coefs(m, 2))
        @test labelgap(S1.models[1]) < 1e-3 < labelgap(P1.models[1])
    end

    @testset "Parametric: shrinkage toward the site" begin
        dts = days_of(2001:2004)
        N, t = length(dts), period_indices(dts)
        z = rand(Xoshiro(40), 1:2, N)
        lab = MST.labels((dts, z), dts)
        rng = Xoshiro(41)
        Y = [(z[n] == 1 ? 5.0 : 12.0) + 3cos(2π * t[n] / 366) + s * randn(rng) for s in 1:2, n in 1:N]
        fit(p, λ = 0.0) = MST.fit_margin(p, Y, lab; season = 1, solver = LBFGS(), shrinkage = λ).body
        coefs(P, s, k) = SPSM.column(P.models[s].family.spec, P.models[s].ps, k)
        # the reference of a site is its fit over all labels
        site = MST.fit_margin(Parametric(Normal), Y, MST.labels(nothing, dts); season = 1, solver = LBFGS()).body
        θ0 = [coefs(site, s, 1) for s in 1:2]
        @test all(MST._site_coefficients(Normal, Blocks.season_basis(1), Y[s, :], t, s, LBFGS()) ≈ θ0[s] for s in 1:2)
        λs = (0.0, 10.0, 1e3, 1e7)
        fits = Dict(λ => fit(Parametric(Normal), λ) for λ in λs)
        # no shrinkage is the fit without it, bit for bit
        @test fits[0.0].dists == MST.fit_margin(Parametric(Normal), Y, lab; season = 1, solver = LBFGS()).body.dists
        # the labels move toward their site as the shrinkage grows, and reach it
        gap(P, s) = maximum(norm(coefs(P, s, k) - θ0[s]) for k in 1:2)
        gaps = [gap(fits[λ], s) for λ in λs, s in 1:2]
        @test all(issorted(gaps[:, s]; rev = true) for s in 1:2)
        @test minimum(gaps[1, :]) > 3 && maximum(gaps[end, :]) < 1e-3
        # the labels keep their own laws under a mild shrinkage
        P = fit(Parametric(Normal), 1.0)
        @test mean(P.dists[1, 100, 1]) < 7 < 10 < mean(P.dists[2, 100, 1])
        # MSTFit(shrinkage) reaches the margin it names, and only that one
        two = MSTWeatherGen(variables = (A = Parametric(Normal; season = 1), B = Parametric(Normal; season = 1)))
        fm = MST.fit_margins(two, (A = Y, B = Y), lab; solver = LBFGS(), shrinkage = (B = Shrink(1e7),))
        @test fm.A.body.dists == fits[0.0].dists && fm.B.body.dists == fits[1e7].dists
    end

    @testset "the atom p₀" begin
        dts = days_of(1981:2010)
        N, t = length(dts), period_indices(dts)
        z = seasonal_chain(Xoshiro(14), dts, _ -> [0.7 0.3; 0.4 0.6])
        lab = MST.labels((dts, z), dts)
        # closed form per label and season level
        p(k, t) = 1 / (1 + exp(0.5k - 0.8cos(2π * t / 366)))
        rng = Xoshiro(15)
        Y = [rand(rng) < p(z[n], t[n]) ? 0.0 : rand(rng, Gamma(0.8, 5)) for s in 1:2, n in 1:N]
        m = MST.fit_margin(ZeroInflated(Parametric(Gamma)), Y, lab; season = FOUR, solver = LBFGS())
        lev = [Blocks.season_of_index(FOUR, τ) for τ in t]
        for s in 1:2, k in 1:2, τ in (10, 100, 200, 300)
            sel = (z .== k) .& (lev .== Blocks.season_of_index(FOUR, τ))
            @test m.p0[k, τ, s] == count(==(0), Y[s, sel]) / count(sel)
            @test m.threshold[k, τ, s] == quantile(Normal(), m.p0[k, τ, s])
        end
        # a seasonal Bernoulli
        m = MST.fit_margin(ZeroInflated(Parametric(Gamma); season = 1), Y, lab; season = 0, solver = LBFGS())
        @test maximum(abs(m.p0[k, τ, s] - p(k, τ)) for k in 1:2, τ in 1:366, s in 1:2) < 0.04
        @test m.p0[1, 1, 1] ≈ m.p0[1, 366, 1] atol = 0.01
        # a lower above 0: the values at or below it are the atom, the body is the law of y - lower
        rng = Xoshiro(16)
        y = [rand(rng) < 0.3 ? 0.2 : 0.5 + rand(rng, Gamma(1.2, 3)) for _ in 1:N]
        m = MST.fit_margin(ZeroInflated(Parametric(Gamma); lower = 0.5), reshape(y, 1, :), lab; season = 0, solver = LBFGS())
        @test m.lower == 0.5 && m.body.shift == 0.5
        @test all(m.p0[k, 1, 1] == count(==(0.2), y[z .== k]) / count(==(k), z) for k in 1:2)
        d = m.body.dists[1, 1, 1]
        @test Distributions.shape(d) ≈ 1.2 rtol = 0.1
        @test Distributions.scale(d) ≈ 3 rtol = 0.1
        @test isnan(MST._latent(m, 0.2, 1, 1, 1)) && isnan(MST._latent(m, 0.5, 1, 1, 1))
        @test MST._value(m, -5.0, 1, 1, 1) == 0.5 && MST._value(m, 2.0, 1, 1, 1) > 0.5
        Z, _ = MST.latent_field((y = m,), (y = reshape(y, 1, :),), lab)
        yr = vec(MST.from_latent((y = m,), Z, z, t).y)
        @test all(==(0.5), yr[y .== 0.2]) && yr[y .> 0.5] ≈ y[y .> 0.5]
    end

    @testset "standardization" begin
        dts = days_of(1971:2010)
        N, t = length(dts), period_indices(dts)
        μ(t, s) = 10s + 5cos(2π * t / 366)
        σ(t, s) = exp(0.3s + 0.3sin(2π * t / 366))
        rng = Xoshiro(17)
        Y = [μ(t[n], s) + σ(t[n], s) * randn(rng) for s in 1:2, n in 1:N]
        S = MST.fit_standardization(Y, t, 1; solver = LBFGS())
        @test size(S.μ) == (366, 2) && size(S.σ) == (366, 2) && length(S.models) == 2
        @test maximum(abs(S.μ[τ, s] - μ(τ, s)) for τ in 1:366, s in 1:2) < 0.15
        @test maximum(abs(S.σ[τ, s] / σ(τ, s) - 1) for τ in 1:366, s in 1:2) < 0.05
        # an Empirical margin on the standardized values
        lab = MST.labels(nothing, dts)
        m = MST.fit_margin(Empirical(standardize = 1), Y, lab; season = 0, solver = LBFGS())
        @test m.scale isa MST.Standardization
        @test m.scale.μ ≈ S.μ rtol = 1e-4
        x = m.body.x[MST._cellrange(m.body, MST._cell(m.body, 1, 1, 1))]
        @test abs(mean(x)) < 0.05 && abs(std(x) - 1) < 0.05
        Z, _ = MST.latent_field((Y = m,), (Y = Y,), lab)
        @test MST.from_latent((Y = m,), Z, lab.z, t).Y ≈ Y
        @test MST._value(m, 0.0, 1, 100, 2) ≈ μ(100, 2) atol = 0.3                 # the median of a Normal
    end

    @testset "the latent field and its inverse" begin
        dts = days_of(2001:2010)
        N, D = length(dts), 3
        z = seasonal_chain(Xoshiro(20), dts, _ -> [0.7 0.3; 0.4 0.6])
        lab = MST.labels((dts, z), dts)
        t = lab.n2t
        rng = Xoshiro(21)
        TX = [10 + 3z[n] + 2randn(rng) for s in 1:D, n in 1:N]
        RR = [rand(rng) < 0.4 ? 0.0 : rand(rng, Gamma(0.8, 5)) for s in 1:D, n in 1:N]
        Y = (TX = TX, RR = RR)
        model = MSTWeatherGen(regimes = (dts, z), variables = (TX = Parametric(Normal), RR = ZeroInflated(Empirical())))
        ms = MST.fit_margins(model, Y, lab; solver = LBFGS())
        @test keys(ms) == (:TX, :RR) && all(m -> m isa MST.FittedMargin, ms)
        Z, T = MST.latent_field(ms, Y, lab)
        @test size(Z) == size(T) == (2D, N)
        @test isnan.(Z[D+1:2D, :]) == (RR .== 0) && all(isfinite, Z[1:D, :])
        @test all(==(-Inf), T[1:D, :]) && all(T[D+s, n] == ms.RR.threshold[z[n], t[n], s] for s in 1:D, n in 1:N)
        @test all(Z[s, n] == MST._latent(ms.TX, TX[s, n], z[n], t[n], s) for s in 1:D, n in 1:50:N)
        @test isequal(MST.latent_field(ms, (RR = RR, TX = TX, other = TX), lab)[1], Z)
        Yr = MST.from_latent(ms, Z, z, t)
        @test keys(Yr) == (:TX, :RR) && Yr.TX ≈ TX && Yr.RR ≈ RR && Yr.RR[RR .== 0] == RR[RR .== 0]
        # into given matrices: a NamedTuple in another order, a tuple, some days only
        Yb = (RR = fill(-999.0, D, N), TX = fill(-999.0, D, N))
        @test MST.from_latent!(Yb, ms, Z, z, t, 5:9) === Yb
        @test Yb.TX[:, 5:9] ≈ TX[:, 5:9] && Yb.RR[:, 5:9] ≈ RR[:, 5:9]
        @test all(==(-999), Yb.TX[:, [1:4; 10:N]]) && all(==(-999), Yb.RR[:, [1:4; 10:N]])
        Yt = (zeros(D, N), zeros(D, N))
        MST.from_latent!(Yt, ms, Z, z, t)
        @test Yt[1] ≈ TX && Yt[2] ≈ RR
        # a Gaussian field gives the atom, and nothing allocates per day
        G = randn(Xoshiro(22), 2D, N)
        Yg = MST.from_latent(ms, G, z, t)
        @test all(>=(0), Yg.RR) && abs(count(==(0), Yg.RR) / length(RR) - count(==(0), RR) / length(RR)) < 0.02
        for Ya in (Yb, Yt, Yr)
            alloc_days(Ya, ms, G, z, t, 1:N)
            @test alloc_days(Ya, ms, G, z, t, 1:N) == 0
        end
        # sizes and names
        @test_throws DimensionMismatch MST.from_latent(ms, Z[1:5, :], z, t)
        @test_throws DimensionMismatch MST.from_latent(ms, Z, z[2:end], t)
        @test_throws DimensionMismatch MST.from_latent(ms, Z, z, t[2:end])
        @test_throws BoundsError MST.from_latent!(Yb, ms, Z, z, t, 0:3)
        @test_throws BoundsError MST.from_latent!(Yb, ms, Z, z, t, N:N+1)
        @test_throws DimensionMismatch MST.latent_field(ms, (TX = TX[1:2, :], RR = RR), lab)
        @test occursin("RR", message(() -> MST.latent_field(ms, (TX = TX,), lab)))
        @test_throws DimensionMismatch MST.fit_margin(Parametric(Normal), TX[:, 2:end], lab; season = 0)
        bad = copy(TX)
        bad[2, 3] = NaN
        @test occursin("finite", message(() -> MST.fit_margin(Parametric(Normal), bad, lab; season = 0)))
    end

    @testset "margins of WeatherData" begin
        dts = days_of(2001:2004)
        N, D = length(dts), 3
        rng = Xoshiro(23)
        TX = [5 + 2s + randn(rng) for s in 1:D, n in 1:N]
        RR = [rand(rng) < (s == 1 ? 0.02 : 0.5) ? rand(rng, Gamma(0.8, 5)) : 0.0 for s in 1:D, n in 1:N]
        model = MSTWeatherGen(season = 0, variables = (TX = Parametric(Normal), RR = ZeroInflated(Empirical())))
        data = SWGC.WeatherData((TX = TX, RR = RR), dts; coords = line_coords(D))
        lab = MST.labels(model, data)
        @test lab.K == 1 && lab.dates == dts
        ms = MST.fit_margins(model, data, lab; solver = LBFGS())
        # the dry first site pools its nearest site, by the coordinates of the data
        @test ms.RR.body.npooled == [2, 1, 1]
        @test ms.RR.body.x[MST._cellrange(ms.RR.body, 1)] == sort([filter(>(0), RR[1, :]); filter(>(0), RR[2, :])])
        same = MST.fit_margins(model, (TX = TX, RR = RR), lab; distances = SWGC.distances(data), solver = LBFGS())
        @test same.RR.body.x == ms.RR.body.x && same.TX.body.dists == ms.TX.body.dists
        @test isequal(MST.latent_field(ms, data, lab), MST.latent_field(ms, (TX = TX, RR = RR), lab))
        # errors name what is missing
        nocoords = SWGC.WeatherData((TX = TX, RR = RR), dts)
        @test occursin("LAT and LON", message(() -> MST.fit_margins(model, nocoords, lab; solver = LBFGS())))
        other = MSTWeatherGen(season = 0, variables = (TX = Parametric(Normal), PR = ZeroInflated(Empirical())))
        @test occursin("no variable PR", message(() -> MST.fit_margins(other, data, lab)))
        TXm = convert(Matrix{Union{Missing,Float64}}, TX)
        TXm[1, 1] = missing
        withmissing = SWGC.WeatherData((TX = TXm, RR = RR), dts; coords = line_coords(D))
        @test occursin("missing values", message(() -> MST.fit_margins(model, withmissing, lab)))
    end
end
