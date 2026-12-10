# The covariance of the latent field per label: the links onto the bounds, the stepwise fit, and the equivalence of the
# per-cell fits of an indicator season with the joint fit of its IndicatorBasis.

# the D×N latent field of a VAR(1) with the structure m at the distances h, censored below c in the variable 1
function var1_field(rng, m, h, N; c = -0.3)
    regs = ST._regressions(ST.lag_covariances(m, h, 1))
    d = 2 * size(h, 1)
    L0, L1 = (cholesky(Symmetric(regs[i][2])).L for i in 1:2)
    Z = zeros(d, N)
    Z[:, 1] = L0 * randn(rng, d)
    for n in 2:N
        Z[:, n] = regs[2][1] * Z[:, n-1] + L1 * randn(rng, d)
    end
    D = size(h, 1)
    T = vcat(fill(c, D, N), fill(-Inf, D, N))
    Zc = copy(Z)
    for i in 1:D, n in 1:N
        Z[i, n] <= c && (Zc[i, n] = NaN)
    end
    return Zc, T
end

@testset "covariance" begin
    @testset "links: θ(t) stays within the bounds" begin
        e = PairwiseCensored(lower = (c = 5.0, a₁ = 0.5, w = 0.1, π¹ = -0.5, A_2 = 0.2),
            upper = (c = 80.0, ν = 2.5, w = 0.9, π¹ = 0.5, A_2 = 0.2, α₁ = 0.6))
        lower, upper, _ = MST.covariance_settings(e, 2)
        for season in (2, FOUR, (c = 3, ν = Monthly(), w = 1))
            spec = MST.covariance_spec(season, lower, upper)
            for scale in (1.0, 30.0)
                β = scale .* randn(Xoshiro(1), SPSM.ncoef(spec), 2)
                c = MST.CovarianceFit(season, lower, upper, β, zeros(2), (0, 0), Any[nothing, nothing])
                for k in 1:2, t in 1:366
                    θ = MST.parameters_at(c, k, t)
                    @test all(lower[n] <= θ[n] <= upper[n] for n in keys(θ))
                end
                @test all(MST.parameters_at(c, k, t).A_2 == 0.2 for k in 1:2, t in (1, 200))
                @test MST.structure(c, 2, 100) isa MultivariateGneitingMatern
            end
        end
        c = MST.CovarianceFit(0, lower, upper, zeros(SPSM.ncoef(MST.covariance_spec(0, lower, upper)), 1), [0.0], (0, 0),
            Any[nothing])
        @test_throws "label must be in 1:1" MST.parameters_at(c, 2, 1)
        @test_throws "period index must be in 1:366" MST.parameters_at(c, 1, 367)
        @test_throws DimensionMismatch MST.CovarianceFit(FOUR, lower, upper, zeros(3, 1), [0.0], (0, 0), Any[nothing])
        # the starts are inside the bounds, R's where they are, c from the data
        θ0 = MST._start_values(lower, upper, (;), 40.0)
        @test θ0.c_1 == 40.0 && θ0.ν_1 == 1.0 && θ0.a₁ == 1.0 && θ0.A_2 == 0.2 && θ0.α₁ == 0.1
        @test all(lower[n] <= θ0[n] <= upper[n] for n in keys(θ0))
        @test MST._start_values(lower, upper, (;), 1.0).c_1 == 42.5
        @test MST._start_values(lower, upper, (;), 100.0).c_1 == 42.5
    end

    D = 5
    co = line_coords(D)
    xy = collect(zip(co.LON, co.LAT))
    h = SWGC.distances(SWGC.WeatherData((TX = zeros(D, 2),), [Date(2000), Date(2000, 1, 2)]; coords = co))
    θm = merge(ST.default_start(MultivariateGneitingMatern, 2),
        (a₁ = 2.0, α₁ = 0.5, d₁ = 2.0, ε₁ = 0.5, g₁ = 2.0, λ₁ = 0.5, β = 0.5, δ = 0.5, μ = 0.5, c_1 = 20.0,
         c_2 = 30.0, w_1 = 0.2, w_2 = 0.3, π¹_1_2 = 0.5, π²_1_2 = 0.4))
    m = MultivariateGneitingMatern(θm)
    dts = days_of(2000:2001)
    N = length(dts)
    Z, T = var1_field(Xoshiro(2), m, h, N)
    # label 2 never in June to August
    t = [SWGC.period_index(SWGC.Leap366(), d) for d in dts]
    z = [153 <= t[n] <= 244 ? 1 : 1 + (n % 3 == 0) for n in 1:N]
    lab = MST.labels((dts, z), dts)
    e = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = 4)

    @testset "an indicator season: per-cell fits are the joint fit" begin
        c = MST.fit_covariance(Z, T, lab, h; season = FOUR, estimator = e, coords = xy, rng = Xoshiro(3))
        @test size(c.β) == (SPSM.ncoef(c.spec), 2) && all(isfinite, c.loglik) && c.npairs[1] > 0
        @test [cell.level for cell in c.history[2].cells] == [1, 2, 0, 4]
        @test length(c.history[1].cells) == 4
        # the joint likelihood of the IndicatorBasis coefficients is the sum of the per-cell likelihoods
        lev = [Blocks.season_of_index(FOUR, τ) for τ in 1:366]
        items = ST.item_pairs(e.pairs, h, 2; coords = xy, rng = Xoshiro(3))
        # Genz's Φ₂ by default, and Tsay and Ke's when the estimator names it
        et = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = 4,
            bivariate_cdf = :tsay_ke)
        for k in 1:2
            models = [MST.structure(c, k, findfirst(==(l), lev)) for l in 1:4]
            keep(n₁, n₂) = z[n₁] == k && z[n₂] == k
            ℓ(cdf2) = ST.pairwise_loglikelihood(models, Z, clamp.(T, -6, 6), h; pairs = items, maxlag = 1, keep,
                group = lev[t], given = :none, bivariate_cdf = cdf2)
            @test ℓ(:genz) ≈ c.loglik[k] rtol = 1e-10
            @test !isapprox(ℓ(:tsay_ke), c.loglik[k]; rtol = 1e-9)
            # the likelihood of a fit takes the Φ₂ of its estimator
            P = MST._Problem(MST.covariance_spec(0, c.lower, c.upper), MST._Field(Z, T, items..., 6.0),
                MST._Keep(z .== k, z .== k), t)
            β = c.β[[SPSM.blockrange(c.spec, j)[1] for j in eachindex(c.spec.links)], k]
            @test MST._loglikelihood(P, β, 1, MST._solver_settings(et)) ≈ ST.pairwise_loglikelihood(models[1], Z,
                clamp.(T, -6, 6), h; pairs = items, maxlag = 1, keep, given = :none, bivariate_cdf = :tsay_ke) rtol = 1e-12
        end
        # a level without days of the label takes the fit of all its days, that of a constant season
        c0 = MST.fit_covariance(Z, T, lab, h; season = 0, estimator = e, coords = xy, rng = Xoshiro(3))
        θJJA, θ0 = MST.parameters_at(c, 2, 200), MST.parameters_at(c0, 2, 200)
        @test all(θJJA[n] ≈ θ0[n] for n in keys(θ0))
        @test MST.parameters_at(c, 2, 1) != θ0
    end

    @testset "steps stopped early warn; only numerical errors score -Inf" begin
        e1 = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = 1)
        c1 = @test_logs (:warn, r"steps stopped before converging") match_mode = :any MST.fit_covariance(Z, T, lab, h;
            season = 0, estimator = e1, coords = xy, rng = Xoshiro(3))
        n, total = MST._unconverged(c1)
        @test 0 < n <= total
        @test occursin("$n of $total steps not converged", repr(c1))
        @test MST._guarded(x -> throw(DomainError(x[1])), [0.0]) == -Inf
        @test MST._guarded(x -> throw(OverflowError("far step")), [0.0]) == -Inf
        @test MST._guarded(x -> NaN, [0.0]) == -Inf
        @test_throws ArgumentError MST._guarded(x -> throw(ArgumentError("a bug")), [0.0])
    end

    @testset "the schedule: R's steps by default, or one joint step" begin
        @test MST.DEFAULT_SCHEDULE === :stepwise && MST._solver_settings(e).schedule === :stepwise
        @test MST._solver_settings(PairwiseCensored(schedule = :joint)).schedule === :joint
        @test_throws "schedule must be nothing, :stepwise or :joint" PairwiseCensored(schedule = :both)
        @test MSTWeatherGen(variables = (TX = Empirical(),), estimator = PairwiseCensored(schedule = :joint)).estimator ==
              PairwiseCensored(schedule = :joint)
        est(; kw...) = PairwiseCensored(; pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = 4,
            kw...)
        fit0(estimator; labels = lab) = MST.fit_covariance(Z, T, labels, h; season = 0, estimator, coords = xy,
            rng = Xoshiro(3))
        steps(c, k) = c.history[k].cells[1].steps
        cs, cj = fit0(e), fit0(est(schedule = :joint))
        @test all([s.step for s in steps(cs, k)] == [:matern_1, :matern_2, :spatial_lag0, :temporal, :spatial, :temporal,
            :spatial] for k in 1:2)
        # :joint starts where :stepwise does, then fits all the free coefficients in one step on all the lags
        for k in 1:2
            @test [s.step for s in steps(cj, k)] == [:matern_1, :matern_2, :spatial_lag0, :joint]
            @test [s.loglik for s in steps(cj, k)[1:3]] == [s.loglik for s in steps(cs, k)[1:3]]
            @test cj.loglik[k] == steps(cj, k)[4].loglik && steps(cj, k)[4].iterations <= 4
        end
        @test cj.β != cs.β
        # a tiny problem that both schedules solve: the joint step reaches at least the likelihood of the stepwise ones,
        # and leaves the fixed parameters at their values
        free = (:a₁, :c_1, :ν_1)
        fixed = NamedTuple(n => θm[n] for n in keys(θm) if !(n in free))
        lab1 = MST.labels(nothing, dts)
        small(schedule) = fit0(est(; schedule, maxiters = 1000, lower = fixed, upper = fixed); labels = lab1)
        ss, sj = small(:stepwise), small(:joint)
        @test all(s.converged for s in steps(ss, 1)) && all(s.converged for s in steps(sj, 1))
        @test sj.loglik[1] >= ss.loglik[1]
        θj = MST.parameters_at(sj, 1, 100)
        @test all(θj[n] == fixed[n] for n in keys(fixed))
    end

    @testset "a smooth season: one fit per label" begin
        lab1 = MST.labels(nothing, dts)
        e1 = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = 3,
            lower = (w = 0.0,), upper = (w = 0.0, c = 200.0))
        c = MST.fit_covariance(Z, T, lab1, h; season = (c = 1,), estimator = e1, coords = xy, rng = Xoshiro(3))
        θs = [MST.parameters_at(c, 1, τ) for τ in 1:366]
        @test all(θ.w_1 == 0 && θ.w_2 == 0 && 0 < θ.c_1 < 200 for θ in θs)
        @test θs[1].c_1 != θs[180].c_1 && θs[1].ν_1 == θs[180].ν_1
        @test [s.step for s in c.history[1].steps] == [:matern_1, :matern_2, :spatial_lag0, :temporal, :spatial, :temporal, :spatial]
        # one structure per period index of the label's days
        items = ST.item_pairs(e1.pairs, h, 2; coords = xy, rng = Xoshiro(3))
        P = MST._Problem(c.spec, MST._Field(Z, T, items..., 6.0), MST._Keep(z .== 2, z .== 2), t)
        @test P.ts == sort!(unique(t[z .== 2])) && !any(in(153:244), P.ts)
        @test all(P.ts[P.group[n]] == t[n] for n in 1:N if z[n] == 2)
        # a NamedTuple of indicator seasons: one structure per level of the label's days
        lev = [Blocks.season_of_index(FOUR, τ) for τ in 1:366]
        P4 = MST._Problem(MST.covariance_spec((c = FOUR,), c.lower, c.upper), P.field, P.keep, t)
        @test length(P4.ts) == 3 && all(lev[P4.ts[P4.group[n]]] == lev[t[n]] for n in 1:N if z[n] == 2)
        # the structures scored in batches, down to one per batch, sum to the likelihood of all at once
        opts = MST._solver_settings(e1)
        β = c.β[:, 1]
        for maxlag in (0, 1)
            whole = MST._items_loglikelihood(MST._structures(P, β), P.field, opts; maxlag, keep = P.keep, group = P.group)
            for batch in (1, 3 * length(items[1]) + 1, typemax(Int))
                @test MST._loglikelihood(P, β, maxlag, opts; batch) ≈ whole rtol = 1e-12
            end
        end
        # a structure beyond the largest ν is -Inf at once, where BesselK would run for ever
        far = copy(β)
        far[SPSM.blockrange(c.spec, SPSM.blockindex(c.spec, :ν_1))[1]] = 30.0
        @test MST._loglikelihood(P, far, 1, opts) == -Inf
    end
end
