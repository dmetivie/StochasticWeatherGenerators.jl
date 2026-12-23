# A Rain block with Spliced amounts: fit, caches, simulation and the engine.

@testset "Rain with Spliced amounts" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    T = 366
    N = length(z)
    tail = Seasonal(EGPD; season = 1)
    te = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 120,
        additional_loss = CurveTarget(:κ))
    margins = Spliced(Uniform(0.1, 1.0), tail; at = 1.0)
    b = Rain(amount = margins)
    # the context of a fit of `rb` whose amounts take the estimator `amount`, the occurrence refitted on the data
    rain_ctx(rb, amount; data = wd, zz = z) = B.FitContext(data; name = :RR, z = zz, K = 2, solver = LBFGS(),
        estimator = B._resolve_estimator(rb, (occurrence = OccurrenceFit(from = :data), amount), "RR"))
    fit_rain(rb, amount; kw...) = B.fit_block(rb, rain_ctx(rb, amount; kw...))
    ctx = rain_ctx(b, (tail = te,))
    θ = B.fit_block(b, ctx)
    fb = B.FittedBlock(b, θ, 0.0, 0, 0)
    RR = Matrix{Float64}(wd[:RR])
    n2t = ctx.n2t
    F = 2:N

    @testset "the fitted parameters" begin
        sp = θ.amounts
        @test sp isa B.SplicedParams && θ.expmix === nothing && θ.mixtures === nothing
        @test size(sp.weight) == (2, 3, 3) && size(sp.tailcoef) == (2, 3, 9) && size(sp.p) == (2, T, 3) &&
              size(sp.laws) == (2, T, 3)
        @test sp.pooled === nothing && isempty(sp.fallback) && size(sp.tails) == (2, 3)
        @test θ.amount_dof == 2 * 3 * (3 + 9)
        @test θ.amount_nobs == count(RR[:, F] .>= 0.1)
        @test θ.dependence isa B.GaussianDependenceParams
        for k in 1:2, s in 1:3
            idx = [n for n in F if z[n] == k && RR[s, n] >= 0.1]
            r, t = RR[s, idx], n2t[idx]
            # the probability of the body by maximum likelihood, from the fit over all the regimes of the station
            all_idx = [n for n in F if RR[s, n] >= 0.1]
            w0 = B._fit_weight(MaximumLikelihood(), RR[s, all_idx], n2t[all_idx], T, 1; at = 1.0)
            @test sp.weight[k, s, :] == B._fit_weight(MaximumLikelihood(), r, t, T, 1; at = 1.0, reference = w0)
            above = r .> 1.0
            c, _ = B._fit_tail(tail, te, r[above] .- 1.0, t[above], B._init_coefficients(tail, te), T; maxiters = 120,
                solver = LBFGS())
            @test sp.tailcoef[k, s, :] == c
            @test vec(SPSM.column(sp.tails[k, s].family.spec, SPSM.coef(sp.tails[k, s]), 1)) == c
        end
        # the laws are the spliced laws of the coefficients, on every period
        X = SPSM.design_matrix(SPSM.TrigBasis(T, 1), 1:T)
        for (k, s, t) in ((1, 1, 1), (2, 2, 100), (1, 3, 366))
            d = sp.laws[k, t, s]
            @test d.p == sp.p[k, t, s]
            @test sp.p[k, t, s] ≈ B.logistic(X[t, :]' * sp.weight[k, s, :]) rtol = 1e-12
            @test d.at == 1.0 && d.body == Uniform(0.1, 1.0)
        end
        @test B._marginal(fb, 2, 1, 50) === sp.laws[1, 50, 2]
        # the log-likelihood of the amounts is the sum over the wet days of the law of their cell
        ll = sum(logpdf(sp.laws[z[n], n2t[n], s], RR[s, n]) for n in F, s in 1:3 if RR[s, n] >= 0.1)
        @test θ.amount_loglik ≈ ll rtol = 1e-12
        @test SWGC.loglikelihood(b, θ) == θ.occurrence.loglik + θ.amount_loglik
        @test B.nparams(b, θ) == θ.occurrence.dof + θ.amount_dof
        @test B.is_penalized(b, ctx.estimator) && !B.is_penalized(b, B.default_estimator(b)) &&
              B.likelihood_objective(b) === :conditional
    end

    @testset "simulation draws the quantile of the law" begin
        dts = Date(2007, 1, 2):Day(1):Date(2007, 12, 31)
        L = length(dts)
        t = [SWGC.period_index(SWGC.Leap366(), d) for d in dts]
        zs = rand(Random.Xoshiro(1), 1:2, L)
        past = (RR = Float64.(wd[:RR][:, end:end]),)
        rng = Random.Xoshiro(2)
        U, X = rand(rng, 3, L), randn(rng, 3, L)
        out = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, noise = (occurrence = U, amount = X), name = :RR)
        O, R = out.derived[:occurrence], out.values.RR
        wet = findall(O)
        @test length(wet) > 100 && all(R[i] >= 0.1 for i in wet) && all(R[i] == 0 for i in findall(.!O))
        for i in wet
            s, n = Tuple(i)
            @test R[i] == B._quantile(θ.amounts.laws[zs[n], t[n], s], cdf(Normal(), X[s, n]))
            @test R[i] ≈ quantile(B._marginal(fb, s, zs[n], t[n]), cdf(Normal(), X[s, n])) rtol = 1e-10
        end
        # some amounts fall in the body and some in the tail
        @test any(R[wet] .<= 1.0) && any(R[wet] .> 1.0)
        # from the stream of the block: no noise given, the copula draws the normals
        o2 = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, name = :RR)
        @test o2.values.RR == B.simulate_block_noise(b, θ; dates = dts, z = zs, past, name = :RR).values.RR
        @test count(>(0), o2.values.RR) > 100 && all(isfinite, o2.values.RR)
    end

    @testset "pooled starts" begin
        pt = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 120,
            pooled_maxiters = 80, additional_loss = CurveTarget(:κ))
        sp = fit_rain(b, (tail = pt,)).amounts
        @test sp.pooled isa Matrix{Float64} && size(sp.pooled) == (3, 9)
        for s in 1:3
            idx = [n for n in F if RR[s, n] >= 0.1]
            r, t = RR[s, idx], n2t[idx]
            above = r .> 1.0
            c, _ = B._fit_tail(tail, pt, r[above] .- 1.0, t[above], B._init_coefficients(tail, pt), T; maxiters = 80,
                solver = LBFGS())
            @test sp.pooled[s, :] == c
            # a cell starts from the pooled fit of its station
            cidx = [n for n in F if z[n] == 1 && RR[s, n] >= 0.1]
            rc, tc = RR[s, cidx], n2t[cidx]
            ab = rc .> 1.0
            c1, _ = B._fit_tail(tail, pt, rc[ab] .- 1.0, tc[ab], c, T; maxiters = 120, solver = LBFGS())
            @test sp.tailcoef[1, s, :] == c1
        end
    end

    @testset "estimators of the probability" begin
        bm = Rain(amount = Spliced(Uniform(0.1, 1.0), tail; at = 1.0, weight = SeasonalProbability(season = 2)), dependence = nothing)
        θm = fit_rain(bm, (tail = te, weight = MaximumLikelihood()))
        @test size(θm.amounts.weight) == (2, 3, 5) && θm.amount_dof == 2 * 3 * (5 + 9)
        idx = [n for n in F if z[n] == 2 && RR[2, n] >= 0.1]
        # Newton's method from another start ends at the same maximum
        @test θm.amounts.weight[2, 2, :] ≈ B._fit_weight(MaximumLikelihood(), RR[2, idx], n2t[idx], T, 2; at = 1.0) rtol = 1e-9
        # least squares, and the estimator of the probability does not change the tail
        θl = fit_rain(bm, (tail = te, weight = LogitLeastSquares()))
        @test θl.amounts.weight[2, 2, :] == B._fit_weight(LogitLeastSquares(), RR[2, idx], n2t[idx], T, 2; at = 1.0)
        @test θl.amounts.tailcoef == θm.amounts.tailcoef && θl.amounts.weight != θm.amounts.weight
    end

    @testset "shrinkage toward the pooled fits" begin
        λ, λξ, λp = 2.0, 5.0, 3.0
        ps = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 120,
            pooled_maxiters = 80, shrinkage = Shrink(λ; extra = (ξ = λξ,)), additional_loss = CurveTarget(:κ))
        bs = Rain(amount = margins, dependence = nothing)
        sp = fit_rain(bs, (tail = ps, weight = MaximumLikelihood(shrinkage = Shrink(λp)))).amounts
        w = [fill(λ, 7); fill(λ + λξ, 2)]
        for s in 1:3
            all_idx = [n for n in F if RR[s, n] >= 0.1]
            w0 = B._fit_weight(MaximumLikelihood(), RR[s, all_idx], n2t[all_idx], T, 1; at = 1.0)
            for k in 1:2
                idx = [n for n in F if z[n] == k && RR[s, n] >= 0.1]
                r, t = RR[s, idx], n2t[idx]
                @test sp.weight[k, s, :] == B._fit_weight(MaximumLikelihood(), r, t, T, 1; at = 1.0, reference = w0, shrinkage = λp)
                ab = r .> 1.0
                c, _ = B._fit_tail(tail, ps, r[ab] .- 1.0, t[ab], sp.pooled[s, :], T; maxiters = 120, solver = LBFGS(),
                    shrink = B._Shrinkage(w, sp.pooled[s, :]))
                @test sp.tailcoef[k, s, :] == c
                # the same as the paper code's `fit_egpd`, with its weights
                u = B.fit_egpd(r[ab] .- 1.0, t[ab], sp.pooled[s, :], T; maxiters = 120, solver = NelderMead(),
                    reference = sp.pooled[s, :], shrinkage = w)
                @test u == c
            end
        end
        # a large weight keeps each regime at the fit of its station
        sb = fit_rain(bs, (tail = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 120,
            pooled_maxiters = 80, shrinkage = Shrink(1e6), additional_loss = CurveTarget(:κ)), weight = MaximumLikelihood(shrinkage = Shrink(1e9)))).amounts
        for s in 1:3, k in 1:2
            @test maximum(abs, sb.tailcoef[k, s, :] .- sb.pooled[s, :]) < 1e-2
            @test sb.weight[k, s, :] ≈ sb.weight[3 - k, s, :] atol = 1e-5
        end
    end

    @testset "a regime without days copies the fit of the station (D10)" begin
        ctx0 = rain_ctx(b, (tail = te,); zz = ones(Int, N))
        θ0 = @test_logs (:warn, r"regime\(s\) 2 have fewer than 2 days") (:warn, r"regime 2 has 0 wet day") match_mode = :any B.fit_block(b, ctx0)
        sp = θ0.amounts
        @test sp.fallback == [(2, 1), (2, 2), (2, 3)]
        # the probability of the station; regime 1, with all the days, is Newton's method started from it
        for s in 1:3
            w = [n for n in F if RR[s, n] >= 0.1]
            @test sp.weight[2, s, :] == B._fit_weight(MaximumLikelihood(), RR[s, w], ctx0.n2t[w], T, 1; at = 1.0)
            @test sp.weight[2, s, :] ≈ sp.weight[1, s, :] atol = 1e-9
            @test sp.tailcoef[2, s, :] == sp.tailcoef[1, s, :]
        end
        @test sp.laws[2, 10, 1].p ≈ sp.laws[1, 10, 1].p atol = 1e-9
        @test sp.laws[2, 10, 1].tail == sp.laws[1, 10, 1].tail
        @test θ0.amount_nobs == count(RR[:, F] .>= 0.1)
        # with pooled starts the cell takes the pooled fit
        θp = @test_logs (:warn, r"regime") match_mode = :any fit_rain(b, (tail = MaximumLikelihood(
            init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 60, pooled_maxiters = 60),); zz = ones(Int, N))
        @test all(θp.amounts.tailcoef[2, s, :] == θp.amounts.pooled[s, :] for s in 1:3)
    end

    @testset "cells with a few excesses, and amounts below the body" begin
        bn = Rain(amount = margins, dependence = nothing)
        # station 1 has no amount above `at` in regime 2, and one in regime 1
        M = copy(RR)
        for n in 1:N
            z[n] == 2 && (M[1, n] = min(M[1, n], 0.9))
        end
        n1 = [n for n in F if z[n] == 1 && M[1, n] > 1.0]
        for n in n1[2:end]
            M[1, n] = min(M[1, n], 0.9)
        end
        wd2 = WeatherData((RR = M,), dates(wd); stations = stations(wd))
        θ2 = fit_rain(bn, (tail = te,); data = wd2)
        init = B._init_coefficients(tail, te)
        @test θ2.amounts.tailcoef[2, 1, :] == init                                          # no excess: the start is kept
        @test θ2.amounts.tailcoef[1, 1, :] != init && all(isfinite, θ2.amounts.tailcoef)   # one excess: fitted
        @test all(isfinite, θ2.amounts.p) && isfinite(θ2.amount_loglik)
        # positive amounts below the body are left out, with one warning
        M3 = copy(RR)
        M3[2, [5, 50, 500]] .= 0.05
        wd3 = WeatherData((RR = M3,), dates(wd); stations = stations(wd))
        θ3 = @test_logs (:warn, r"3 positive amount\(s\) below 0\.1") match_mode = :any fit_rain(bn,
            (tail = te,); data = wd3)
        @test θ3.amount_nobs == count(M3[:, F] .>= 0.1)
        # a station with a single wet day cannot be fitted
        M4 = copy(RR)
        M4[3, :] .= 0.0
        M4[3, 100] = 3.0
        wd4 = WeatherData((RR = M4,), dates(wd); stations = stations(wd))
        err = try fit_rain(bn, (tail = te,); data = wd4) catch e e end
        @test err isa ArgumentError && occursin("too few", err.msg)
    end

    @testset "through the engine" begin
        spec = ProductGenerator(NoRegimes(); RR = Rain(amount = margins))
        alg(amount) = TwoStage(RR = (occurrence = OccurrenceFit(from = :data), amount))
        g = SWGC.fit(spec, wd, alg((tail = te,)); seed = 1, solver = LBFGS(), verbose = false)
        @test SWGC.fitinfo(g).likelihood.RR.penalized && g[:RR].θ.amounts isa B.SplicedParams
        # a fit with an additional loss has no information criterion
        @test_throws ArgumentError SWGC.bic(g)
        days = Date(2007, 1, 1):Day(1):Date(2007, 6, 30)
        sims = SWGC.simulate(g, days; nsim = 3, seed = 4)
        R = sims[:RR]
        @test size(R) == (3, 181, 3) && all(isfinite, R) && all(x -> x == 0 || x >= 0.1, R)
        @test SWGC.simulate(g, days; nsim = 3, seed = 4)[:RR] == R
        # the same fit without the loss has one
        g2 = SWGC.fit(ProductGenerator(NoRegimes(); RR = Rain(amount = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0))), wd,
            alg((tail = MaximumLikelihood(solver = NelderMead(), maxiters = 60),)); seed = 1, solver = LBFGS(), verbose = false)
        @test isfinite(SWGC.bic(g2))
        # a TailGuard flags the cells beyond it, warns, and the flags are saved; without a guard, nothing is flagged
        gspec = ProductGenerator(NoRegimes(); RR = Rain(amount = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)))
        tight(guard) = alg((tail = MaximumLikelihood(solver = NelderMead(), maxiters = 60, guard = guard),))
        g3 = @test_logs (:warn, r"RR: 3 cells") match_mode = :any SWGC.fit(gspec, wd, tight(TailGuard(qmax = 0.5));
            seed = 1, solver = LBFGS(), verbose = false)
        f = SWGC.fitinfo(g3).flags.RR.tail
        @test f.regime == [1, 1, 1] && f.station == string.(stations(wd)) && all(>(0.5), f.q) && all(isfinite, f.ξ)
        @test f.q ≈ [maximum(quantile(g3[:RR].θ.amounts.laws[1, t, s], 1 - 1e-4) for t in 1:366) for s in 1:3]
        # no guard by default, and none given: no flags; the default TailGuard flags the shapes above 0.5 of this short fit
        @test SWGC.fitinfo(g2).flags == (;)
        @test all(>(0.5), SWGC.fitinfo(SWGC.fit(gspec, wd, tight(TailGuard()); seed = 1, solver = LBFGS(), verbose = false)).flags.RR.tail.ξ)
        @test SWGC.fitinfo(SWGC.fit(gspec, wd, tight(nothing); seed = 1, solver = LBFGS(), verbose = false)).flags == (;)
        io = IOBuffer(); SWGC.save_generator(io, g3); seekstart(io)
        @test SWGC.fitinfo(SWGC.load_generator(io)).flags == SWGC.fitinfo(g3).flags
        # ξ alone trips it
        g4 = SWGC.fit(gspec, wd, tight(TailGuard(ξmax = 1e-9, qmax = 1e9)); seed = 1, solver = LBFGS(), verbose = false)
        @test SWGC.fitinfo(g4).flags.RR.tail.ξ == [maximum(B._tail_curve(g4[:RR].θ.amounts, :ξ, s)) for s in 1:3]
        # the curves of a spliced amount are not read out by the mixture parameters
        @test_throws ArgumentError curve(g, :RR, :α; station = 1)
    end
end
