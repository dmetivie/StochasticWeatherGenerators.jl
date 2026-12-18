@testset "seasonal_field" begin
    cp = codepaper_field()
    (; Y, z, n2t, h, pdry, truth) = cp
    D, N = size(Y)
    lower, upper = ST.COV_LOWER, ST.COV_UPPER
    kws(p::Pair) = NamedTuple{(p.first,)}((p.second,))
    θtruth = [truth.c, truth.a, truth.α, truth.β, truth.δ, truth.ν]
    # a field of the given coefficients per group
    params(season, by, β; lag = 10, kw...) = ST.SeasonalFieldParams(season, by, lower, upper, β, h, lag; stationary = truth, kw...)
    constant(season, G) = (spec = ST._field_spec(season, lower, upper); repeat(ST._constant_coefficients(spec, θtruth, lower, upper), 1, G))

    @testset "the spec" begin
        c = ConditionalField()
        @test c.season == 0 && c.by === :pooled && c.switch === :carryover && !ST._varying(c)
        @test ST._varying(ConditionalField(season = 1)) && ST._varying(ConditionalField(by = :regime))
        @test ConditionalField(season = Int32(2)).season === 2
        @test ConditionalField(by = :regime, switch = :transport).switch === :transport
        for kw in (:season => -1, :season => 1.5, :season => true, :season => nothing, :by => :month, :by => "regime",
            :switch => :jump, :switch => :transport)   # transport needs by = :regime
            @test_throws ArgumentError ConditionalField(; kws(kw)...)
        end
        @test_throws ArgumentError ConditionalField(season = 1, by = :pooled, switch = :transport)
        # a given structure is stationary
        @test_throws ArgumentError ConditionalField(truth; season = 1)
        @test_throws ArgumentError ConditionalField(truth; by = :regime)
        # equality, printing and the round trip of the printed form
        a = ConditionalField(season = 2, by = :regime, switch = :transport)
        @test a == ConditionalField(season = 2, by = :regime, switch = :transport) && hash(a) == hash(ConditionalField(season = 2,
            by = :regime, switch = :transport))
        @test a != ConditionalField(season = 2, by = :regime) && a != ConditionalField(season = 1, by = :regime, switch = :transport)
        @test sprint(show, a) == "ConditionalField(GneitingMatern; season = 2, by = :regime, switch = :transport)"
        @test sprint(show, ConditionalField(season = 1)) == "ConditionalField(GneitingMatern; season = 1)"
        for x in (a, ConditionalField(by = :regime), ConditionalField(season = 3, sampler = GibbsSampler(2), lag = 4))
            @test eval(Meta.parse(repr(x))) == x
            @test SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x)))) == x
        end
        # a file written before season, by and switch reads as a stationary field
        plain = JSON.parse(JSON.json(SWGC.to_plain(ConditionalField(lag = 3))))
        foreach(k -> delete!(plain["fields"], k), ("season", "by", "switch"))
        @test SWGC.from_plain(plain) == ConditionalField(lag = 3)
    end

    @testset "the fitted field: structures and read-outs" begin
        spec = ST._field_spec(1, lower, upper)
        @test SPSM.ncoef(spec) == 18 && SPSM.ncoef(ST._field_spec(0, lower, upper)) == 6
        β = constant(1, 2)
        β[2, 1] = 0.8      # c of regime 1 moves with the season
        β[3 * 3 + 3, 2] = -0.5   # β of regime 2 too
        θ = params(1, :regime, β; days = [3, 4])
        @test size(θ.structures) == (2, 366) && θ.days == [3, 4] && all(isnan, θ.loglik) && θ.npairs == (0, 0)
        # the curves are those of the basis and the links, inside the bounds
        B = SPSM.design_matrix(Blocks.season_basis(1), 1:366)
        for g in 1:2, (j, n) in enumerate(ST._GM_NAMES)
            curve = [getfield(θ.structures[g, t], n) for t in 1:366]
            @test curve ≈ SPSM.apply_link.(Ref(spec.links[j]), B * β[SPSM.blockrange(spec, j), g])
            @test all(lower[j] .<= curve .<= upper[j])
        end
        @test extrema(t -> θ.structures[1, t].c, 1:366)[2] > extrema(t -> θ.structures[1, t].c, 1:366)[1] + 1
        @test all(t -> θ.structures[2, t].c == θ.structures[2, 1].c, 1:366)
        # the constant coefficients give the truth, moved inside its bounds by 1e-3 of their width
        @test ST.structure(θ, 2, 100).a ≈ truth.a && ST.structure(θ, 1, 100).α ≈ truth.α
        @test ST.structure(θ, 2, 100).c ≈ lower[1] + 1e-3 * (upper[1] - lower[1])   # c = 100 is below its bound
        @test ST.parameters_at(θ, 1, 17) == (c = θ.structures[1, 17].c, a = θ.structures[1, 17].a, α = θ.structures[1, 17].α,
            β = θ.structures[1, 17].β, δ = θ.structures[1, 17].δ, ν = θ.structures[1, 17].ν)
        for (k, t) in ((0, 1), (3, 1), (1, 0), (1, 367))
            @test_throws ArgumentError ST.structure(θ, k, t)
        end
        # a pooled field serves every regime
        θp = params(1, :pooled, β[:, 1:1])
        @test ST.structure(θp, 7, 5) === θp.structures[1, 5]
        # the correlation of the read-outs
        @test Blocks.dependence_correlation(θ; regime = 2, month = 4, lag = 1) == ST.covariance(θ.structures[2, 106], h, 1)
        @test Blocks.dependence_correlation(θp; month = 1) == ST.covariance(θp.structures[1, 15], h, 0)
        @test_throws ArgumentError Blocks.dependence_correlation(θ; month = 4)
        @test_throws ArgumentError Blocks.dependence_correlation(θ; regime = 1)
        @test_throws ArgumentError Blocks.dependence_correlation(θ; regime = 1, month = 13)
        θr = params(0, :regime, constant(0, 2))
        @test Blocks.dependence_correlation(θr; regime = 2) == ST.covariance(θr.structures[2, 1], h, 0)
        # the shapes
        @test_throws DimensionMismatch params(1, :regime, β[1:6, :])
        @test_throws DimensionMismatch params(1, :regime, β; loglik = [1.0])
        # equality, hashing, printing and saving
        @test θ == params(1, :regime, copy(β); days = [3, 4]) && hash(θ) == hash(params(1, :regime, copy(β); days = [3, 4]))
        @test θ != params(1, :regime, β; days = [3, 5]) && θ != θp
        @test sprint(show, θ) == "SeasonalFieldParams(season = 1, by = :regime, groups = 2, lag = 10)"
        text = sprint(show, MIME("text/plain"), θ)
        @test occursin("per regime (2)", text) && occursin("seasonal of degree 1", text) && occursin("regime 2", text)
        @test occursin("4 days", text) && occursin("…", text)
        @test occursin("constant over the year", sprint(show, MIME("text/plain"), θr))
        back = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(θ))))
        @test back isa ST.SeasonalFieldParams && back == θ && back.structures == θ.structures
    end

    @testset "a constant field draws as the stationary one" begin
        L, lag = 50, 4
        w = 1:L
        for (by, G) in ((:pooled, 1), (:regime, 2))
            θ = params(0, by, constant(0, G); lag)
            m = θ.structures[1, 1]
            @test all(==(m), θ.structures)
            X = ST.simulate_seasonal_field(Xoshiro(3), θ, Y[:, w], pdry[:, w], z[w], n2t[w])
            @test X == ST.simulate_latent_field(Xoshiro(3), m, h, Y[:, w], pdry[:, w]; lag)
            Xg = ST.simulate_seasonal_field_gibbs(Xoshiro(3), θ, Y[:, w], pdry[:, w], z[w], n2t[w]; sweeps = 2)
            @test Xg == ST.simulate_latent_field_gibbs(Xoshiro(3), m, h, Y[:, w], pdry[:, w]; lag, sweeps = 2)
        end
        # lag 0: independent days
        θ0 = params(0, :pooled, constant(0, 1); lag = 0)
        @test ST.simulate_seasonal_field(Xoshiro(3), θ0, Y[:, w], pdry[:, w], z[w], n2t[w]) ==
              ST.simulate_latent_field(Xoshiro(3), θ0.structures[1, 1], h, Y[:, w], pdry[:, w]; lag = 0)
        # one step of the sampler is the loop
        θ = params(0, :regime, constant(0, 2); lag)
        lo, up = ST._truncation_bounds(Y[:, w], pdry[:, w])
        X = ST.simulate_seasonal_field(Xoshiro(5), θ, Y[:, w], pdry[:, w], z[w], n2t[w])
        rng = Xoshiro(5)
        X2 = zeros(D, L)
        for n in w
            m = min(n - 1, lag)
            Blocks.draw!(rng, view(X2, :, n), θ, X2[:, n-1:-1:n-m]; regime = z[n], t = n2t[n], lower = lo[:, n], upper = up[:, n])
        end
        @test X2 == X
    end

    @testset "a varying field: the occurrence, the regimes and the transport" begin
        L = 120
        w = 1:L
        β = constant(1, 2)
        β[2, 1] = 1.0
        β[SPSM.blockrange(ST._field_spec(1, lower, upper), 2)[1], 2] = ST._unlink(SPSM.IntervalLink(lower[2], upper[2]), 3.0)
        θ = params(1, :regime, β; lag = 5)
        @test θ.structures[1, 1] != θ.structures[2, 1] && θ.structures[1, 1] != θ.structures[1, 180]
        for switch in (:carryover, :transport)
            X = ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[w], n2t[w]; switch)
            thr = quantile.(Normal(), pdry[:, w])
            @test all(isfinite, X) && all((X .>= thr) .== Y[:, w])
            @test X == ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[w], n2t[w]; switch)
            Xg = ST.simulate_seasonal_field_gibbs(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[w], n2t[w]; sweeps = 1, switch)
            @test all((Xg .>= thr) .== Y[:, w]) && Xg != X
        end
        @test any(n -> z[n] != z[n-1], 6:L)   # the regime changes, so the transport moves the state
        @test ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[w], n2t[w]; switch = :transport) !=
              ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[w], n2t[w])
        # one regime throughout: the transport does nothing
        z1 = ones(Int, L)
        @test ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z1, n2t[w]; switch = :transport) ==
              ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z1, n2t[w])
        # the transport map takes the law of the last days of one regime to that of the other
        t1 = ST._TRANSPORT_DAYS[1]
        Γo = ST._stacked_covariance(θ.structures[1, t1], h, 5)
        Γn = ST._stacked_covariance(θ.structures[2, t1], h, 5)
        A = ST._transport_map(Γo, Γn)
        @test A ≈ A' && A * Γo * A ≈ Γn && isposdef(Symmetric(A))
        @test ST._transport_map(Γo, Γo) ≈ I
        @test ST._map(θ, 1, 1, 2, 3) == A && ST._map(θ, 1, 1, 2, 3) === ST._map(θ, 1, 10, 2, 5)   # cached at the nodes
        # the nearest node on the cyclic calendar
        @test length(ST._TRANSPORT_DAYS) == ST.TRANSPORT_NODES && ST._node(1) == 1 && ST._node(366) == ST.TRANSPORT_NODES
        @test ST._node(ST._TRANSPORT_DAYS[7]) == 7 && issorted(ST._TRANSPORT_DAYS)
        # the shapes and the keywords
        @test_throws ArgumentError ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[w], n2t[w]; switch = :jump)
        @test_throws ArgumentError ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, 1:L-1], z[w], n2t[w])
        @test_throws ArgumentError ST.simulate_seasonal_field(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[1:L-1], n2t[w])
        @test_throws ArgumentError ST.simulate_seasonal_field(Xoshiro(1), θ, Y[1:4, w], pdry[1:4, w], z[w], n2t[w])
        @test_throws ArgumentError ST.simulate_seasonal_field_gibbs(Xoshiro(1), θ, Y[:, w], pdry[:, w], z[w], n2t[w]; sweeps = -1)
        # threads filling the cold caches together draw the field of one thread
        cold() = params(1, :regime, β; lag = 5)
        ref = ST.simulate_seasonal_field_gibbs(Xoshiro(2), cold(), Y[:, w], pdry[:, w], z[w], n2t[w]; sweeps = 1,
            switch = :transport)
        θc = cold()
        Xs = fetch.([Threads.@spawn ST.simulate_seasonal_field_gibbs(Xoshiro(2), θc, Y[:, w], pdry[:, w], z[w], n2t[w];
            sweeps = 1, switch = :transport) for _ in 1:4])
        @test all(==(ref), Xs)
    end

    @testset "the likelihood splits by the later day" begin
        X = fixarray(readfix("latent.json")["X_jit"])
        thr = quantile.(Normal(), pdry)
        F = ST._FieldData(X, thr, h; maxdist = 2maximum(h) / 3, maxlag = 10, threshold_clamp = 6.0, nchunks = 16,
            bivariate_cdf = :tsay_ke)
        spec = ST._field_spec(1, lower, upper)
        β0 = ST._constant_coefficients(spec, θtruth, lower, upper)
        m0 = ST._structures_at(spec, [Matrix{Float64}(SPSM.design_matrix(b, [1])) for b in spec.bases], β0)[1]
        ℓ = ST.pairwise_loglikelihood(m0, X, clamp.(thr, -6, 6), h)
        part(later) = ST._field_loglikelihood(ST._FieldProblem(spec, n2t, later), F, β0)
        @test part(trues(N)) ≈ ℓ rtol = 1e-12
        @test part(BitVector(z .== 1)) + part(BitVector(z .== 2)) ≈ ℓ rtol = 1e-12
        @test part(falses(N)) == 0
        # its gradient
        g = ForwardDiff.gradient(x -> ST._field_loglikelihood(ST._FieldProblem(spec, n2t, BitVector(z .== 1)), F, x), β0)
        @test all(isfinite, g) && any(!iszero, g)
    end

    @testset "fit and simulation of a Rain block" begin
        margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 1, init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(),
            maxiters = 60, additional_loss = CurveTarget(:κ)); at = 1.0, weight = SeasonalProbability(season = 1))
        est = PairwiseCensored(solver = LBFGS(), maxiters = 3, start = [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5])
        ctx() = Blocks.FitContext(cp.wd; name = :RR, z, K = 2, past = cp.past, solver = LBFGS(), rng = Xoshiro(7))
        rain(; kw...) = Rain(occurrence = Occurrence(from = :data), amount = margins,
            copula = ConditionalField(GneitingMatern; ties = :jitter, distances = h, estimator = est, kw...))
        θs = Blocks.fit_block(rain(), ctx())
        θ = Blocks.fit_block(rain(season = 1, by = :regime, switch = :transport), ctx())
        f = θ.copula
        @test f isa ST.SeasonalFieldParams && f.season == 1 && f.by === :regime && size(f.β) == (18, 2)
        # the stationary fit starts it; the margins and the occurrence are the same
        @test f.stationary == θs.copula.structure && f.npairs == θs.copula.npairs == (9, 24) && f.lag == 10
        @test θ.amounts.tailcoef == θs.amounts.tailcoef && θ.occurrence.P == θs.occurrence.P
        @test f.days == [count(==(1), z), count(==(2), z)] && all(f.iterations .> 0) && all(isfinite, f.loglik)
        # each regime does not lower the likelihood of its start
        O = hcat(cp.Ypast, Y) |> Matrix{Bool}
        pd = Blocks.dry_probability(θ.occurrence.P, O, 1, z, n2t)
        laws = permutedims(θ.amounts.laws, (1, 3, 2))
        X = ST.latent_field(Blocks.spread_small_amounts(Xoshiro(7), cp.R; a = 0.1, b = 1.0), Y, z, n2t, pd, laws)
        F = ST._FieldData(X, quantile.(Normal(), pd), h; maxdist = 2maximum(h) / 3, maxlag = 10, threshold_clamp = 6.0,
            nchunks = 16, bivariate_cdf = :tsay_ke)
        spec = ST._field_spec(1, lower, upper)
        m = f.stationary
        β0 = ST._constant_coefficients(spec, [m.c, m.a, m.α, m.β, m.δ, m.ν], lower, upper)
        for g in 1:2
            P = ST._FieldProblem(spec, n2t, BitVector(z .== g))
            @test f.loglik[g] ≈ ST._field_loglikelihood(P, F, f.β[:, g]) rtol = 1e-10
            @test f.loglik[g] >= ST._field_loglikelihood(P, F, β0)
        end
        # pooled over the regimes, constant per regime
        fp = Blocks.fit_block(rain(season = 1), ctx()).copula
        @test size(fp.β) == (18, 1) && fp.days == [N] && fp.by === :pooled
        fr = Blocks.fit_block(rain(by = :regime), ctx()).copula
        @test size(fr.β) == (6, 2) && all(g -> all(==(fr.structures[g, 1]), fr.structures[g, :]), 1:2)
        # a regime without days takes the pooled fit
        f3 = ST._fit_seasonal_field(ConditionalField(season = 1, by = :regime), F, z, n2t, 3, m, lower, upper, h, (9, 24);
            solver = LBFGS(), adtype = ST.ADTypes.AutoForwardDiff(), maxiters = 3, reltol = 1e-12)
        @test size(f3.β) == (18, 3) && f3.days[3] == 0 && f3.loglik[3] == 0 && f3.β[:, 3] == fp.β[:, 1]
        @test f3.β[:, 1:2] == f.β

        @testset "simulation" begin
            w = 1:60
            dts = cp.dates[w]
            sim(b, noise) = Blocks.simulate_block_noise(b, θ; dates = dts, z = z[w], past = cp.past, noise, name = :RR, K = 2)
            Ow = hcat(cp.Ypast, Y[:, w]) |> Matrix{Bool}
            pw = Blocks.dry_probability(θ.occurrence.P, Ow, 1, z[w], n2t[w])
            b = rain(season = 1, by = :regime, switch = :transport)
            out = sim(b, (occurrence = Y[:, w], amount = Xoshiro(11)))
            Xt = ST.simulate_seasonal_field(Xoshiro(11), f, Y[:, w], pw, z[w], n2t[w]; switch = :transport)
            @test out.values.RR == sim(b, (occurrence = Y[:, w], amount = Xt)).values.RR
            @test all(out.values.RR[.!Y[:, w]] .== 0) && all(out.values.RR[Y[:, w]] .> 0)
            # the spec chooses the switch and the sampler
            bc = rain(season = 1, by = :regime)
            Xc = ST.simulate_seasonal_field(Xoshiro(11), f, Y[:, w], pw, z[w], n2t[w])
            @test sim(bc, (occurrence = Y[:, w], amount = Xoshiro(11))).values.RR == sim(bc, (occurrence = Y[:, w], amount = Xc)).values.RR
            bg = rain(season = 1, by = :regime, switch = :transport, sampler = GibbsSampler(sweeps = 1))
            Xg = ST.simulate_seasonal_field_gibbs(Xoshiro(11), f, Y[:, w], pw, z[w], n2t[w]; sweeps = 1, switch = :transport)
            @test sim(bg, (occurrence = Y[:, w], amount = Xoshiro(11))).values.RR == sim(bg, (occurrence = Y[:, w], amount = Xg)).values.RR
            o = Blocks.simulate_block_noise(b, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2)
            @test o.values.RR == Blocks.simulate_block_noise(b, θ; dates = dts, z = z[w], past = cp.past, name = :RR, K = 2).values.RR
        end
    end
end
