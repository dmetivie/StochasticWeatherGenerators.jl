@testset "rain sampler" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    ctx = B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS())
    b = Rain(occurrence = Occurrence(from = :data))
    θ = B.fit_block(b, ctx)
    fb = B.FittedBlock(b, θ, 0.0, 0, 0)
    dts = Date(2007, 1, 2):Day(1):Date(2008, 12, 31)
    L = length(dts)
    t = [SWGC.period_index(SWGC.Leap366(), d) for d in dts]
    zs = rand(Random.Xoshiro(1), 1:2, L)
    past = (RR = Float64.(wd[:RR][:, end:end]),)

    @testset "given noise: occurrence thresholds and amount quantiles" begin
        rng = Random.Xoshiro(2)
        U, X = rand(rng, 3, L), randn(rng, 3, L)
        out = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, noise = (occurrence = U, amount = X), name = :RR)
        O, RR = out.derived[:occurrence], out.values.RR
        @test size(O) == (3, L) && size(RR) == (3, L) && out.innovations === nothing
        Oprev = past.RR .> 0
        for n in 1:L, s in 1:3
            h = 1 + Int(n == 1 ? Oprev[s, 1] : O[s, n-1])
            @test O[s, n] == (U[s, n] <= θ.occurrence.P[zs[n], s, h, t[n]])
        end
        wet = findall(O)
        @test !isempty(wet) && all(RR[i] > 0 for i in wet) && all(RR[i] == 0 for i in findall(.!O))
        for i in wet[1:10:end]
            s, n = Tuple(i)
            @test isapprox(RR[i], quantile(B.marginal(fb, s, zs[n], t[n]), cdf(Normal(), X[s, n])); rtol = 1e-10)
        end
    end

    @testset "the occurrence sampler draws as SPSM does" begin
        bo = Rain(occurrence = Occurrence(from = :data), amount = nothing, copula = nothing)
        θo = B.fit_block(bo, ctx)
        out = B.simulate_block_noise(bo, θo; dates = dts, z = zs, past, name = :RR)
        rng = SWGC.stream(UInt64(0), 1, "RR")
        Yexp = SPSM.rand(rng, θo.occurrence.model, t; z = zs, past = (; Y = Matrix{Bool}(past.RR .> 0))).Y
        @test out.derived[:occurrence] == Yexp && out.values.RO == Float64.(Yexp)
        @test B.outputs(bo, :RR) == (:RO,) && haskey(out.values, :RO)
    end

    @testset "the amount sampler draws correlated normals" begin
        theta_s = B.fit_block(Rain(occurrence = Occurrence(from = :data), copula = MultisiteGaussian(by = :pooled)), ctx)
        L2 = 40_000
        out = B.simulate_block_noise(Rain(occurrence = Occurrence(from = :data), copula = MultisiteGaussian(by = :pooled)),
            theta_s; dates = Date(2000, 1, 1):Day(1):Date(2000, 1, 1) + Day(L2 - 1), z = ones(Int, L2), K = 2, name = :RR,
            stations = 1:3)
        RR = out.values.RR
        both = findall(@. RR[1, :] > 0 && RR[2, :] > 0)
        ranks(x) = invperm(sortperm(x))
        ρ = cor(ranks(RR[1, both]), ranks(RR[2, both]))
        @test isapprox(2sin(ρ * π / 6), theta_s.copula.used[1][1, 2]; atol = 0.05)
    end

    @testset "lags before the first day" begin
        b2 = Rain(occurrence = Occurrence(memory = 2, from = :data), amount = nothing, copula = nothing)
        θ2 = B.fit_block(b2, ctx)
        three = Date(2007, 1, 2):Day(1):Date(2007, 1, 4)
        zz = [1, 2, 1]
        wet = B.simulate_block_noise(b2, θ2; dates = three, z = zz, noise = (occurrence = zeros(3, 3),), name = :RR)
        @test all(wet.derived[:occurrence])                       # u = 0 is always below the probability
        dry = B.simulate_block_noise(b2, θ2; dates = three, z = zz, noise = (occurrence = ones(3, 3),), name = :RR)
        @test !any(dry.derived[:occurrence])
        # a past of one day leaves one lag to draw, wet with the frequency of the station (D18)
        pasts = (RR = [1.0; 0.0; 1.0;;],)
        u = fill(0.5, 3, 3)
        o = B.simulate_block_noise(b2, θ2; dates = three, z = zz, past = pasts, noise = (occurrence = u,), name = :RR)
        rng = SWGC.stream(UInt64(0), 1, "RR")
        drawn = [rand(rng) < θ2.occurrence.pwet[s] for s in 1:3]
        t1 = SWGC.period_index(SWGC.Leap366(), three[1])
        for s in 1:3
            h = 1 + 2 * Int(pasts.RR[s, 1] > 0) + Int(drawn[s])
            @test o.derived[:occurrence][s, 1] == (0.5 <= θ2.occurrence.P[1, s, h, t1])
        end
        # without a past at all the lags are dry and nothing is drawn
        o0 = B.simulate_block_noise(b2, θ2; dates = three, z = zz, noise = (occurrence = u,), name = :RR)
        for s in 1:3
            @test o0.derived[:occurrence][s, 1] == (0.5 <= θ2.occurrence.P[1, s, 1, t1])
        end
    end

    @testset "heterogeneous mixtures and a single station" begin
        wd1 = WeatherData((RR = Float64.(wd[:RR][1:1, :]),), dates(wd); stations = [7])
        ctx1 = B.FitContext(wd1; name = :RR, z, K = 2, solver = LBFGS())
        b1 = Rain(occurrence = Occurrence(from = :data), amount = Mixture(Exponential, Gamma))
        θ1 = B.fit_block(b1, ctx1)
        @test θ1.expmix === nothing && size(θ1.mixtures) == (2, 366, 1)
        @test θ1.copula.estimated[1] == ones(1, 1)
        fb1 = B.FittedBlock(b1, θ1, 0.0, 0, 0)
        Lh = 300
        dh = Date(2007, 1, 1):Day(1):Date(2007, 1, 1) + Day(Lh - 1)
        th = [SWGC.period_index(SWGC.Leap366(), d) for d in dh]
        zh = rand(Random.Xoshiro(4), 1:2, Lh)
        Xn = randn(Random.Xoshiro(5), 1, Lh)
        out = B.simulate_block_noise(b1, θ1; dates = dh, z = zh, noise = (occurrence = rand(Random.Xoshiro(6), 1, Lh), amount = Xn),
            name = :RR)
        O = out.derived[:occurrence]
        @test count(O) > 10
        for n in findall(vec(O))[1:5:end]
            m = B.marginal(fb1, 1, zh[n], th[n])
            @test isapprox(out.values.RR[1, n], quantile(m, cdf(Normal(), Xn[1, n])); rtol = 1e-6)
        end
        # days with all stations dry carry no amount
        @test all(out.values.RR[1, .!vec(O)] .== 0.0)
    end

    @testset "regime without days (D10)" begin
        ctx0 = B.FitContext(wd; name = :RR, z = ones(Int, length(z)), K = 2, solver = LBFGS())
        θ0 = @test_logs (:warn, r"regime\(s\) 2 have fewer than 2 days") (:warn, r"regime 2 has 0 wet day") match_mode = :any B.fit_block(
            Rain(occurrence = Occurrence(from = :data)), ctx0)
        @test isapprox(θ0.occurrence.P[2, :, :, :], θ0.occurrence.P[1, :, :, :]; rtol = 1e-8)
        for s in 1:3
            @test SPSM.coef(θ0.amounts[s, 2]) == SPSM.coef(θ0.amounts[s, 1])
        end
        @test θ0.expmix[2][:, :, 2, :] == θ0.expmix[2][:, :, 1, :]
        # the empty regime counts no amount: the observations and the loglikelihood are those of one regime
        θ1 = B.fit_block(Rain(occurrence = Occurrence(from = :data)),
            B.FitContext(wd; name = :RR, z = ones(Int, length(z)), K = 1, solver = LBFGS()))
        @test θ0.amount_nobs == θ1.amount_nobs == count(>(0), Float64.(wd[:RR])[:, 2:end])
        @test θ0.amount_loglik ≈ θ1.amount_loglik rtol = 1e-10
    end

    @testset "a regime with one day takes the occurrence of all regimes" begin
        occ = Rain(occurrence = Occurrence(from = :data), amount = nothing, copula = nothing)
        z1 = ones(Int, length(z))
        z1[100] = 2
        θ = @test_logs (:warn, r"regime\(s\) 2 have fewer than 2 days") match_mode = :any B.fit_block(occ,
            B.FitContext(wd; name = :RR, z = z1, K = 2, solver = LBFGS()))
        θp = B.fit_block(occ, B.FitContext(wd; name = :RR, z = ones(Int, length(z)), K = 1, solver = LBFGS()))
        @test isapprox(θ.occurrence.P[2, :, :, :], θp.occurrence.P[1, :, :, :]; rtol = 1e-8)
    end

    @testset "a Rain block reads its observed past under its own name" begin
        bo = Rain(occurrence = Occurrence(from = :data), amount = nothing, copula = nothing)
        θo = B.fit_block(bo, ctx)
        day = Date(2007, 1, 2):Day(1):Date(2007, 1, 2)
        P = θo.occurrence.P
        t1 = SWGC.period_index(SWGC.Leap366(), day[1])
        # a level between the wet probabilities after a dry and after a wet day: the day is wet after one of the two
        u = reshape((P[1, :, 1, t1] .+ P[1, :, 2, t1]) ./ 2, 3, 1)
        wetday(name, wetpast) = B.simulate_block_noise(bo, θo; dates = day, z = [1], K = 2, name,
            past = NamedTuple{(name,)}((fill(Float64(wetpast), 3, 1),)), noise = (occurrence = u,)).derived[:occurrence]
        for name in (:RR, :XR)
            @test wetday(name, true) != wetday(name, false)
        end
        @test wetday(:XR, true) == wetday(:RR, true) && wetday(:XR, false) == wetday(:RR, false)
    end
end

@testset "rain through the engine" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    dts = collect(dates(wd))
    N = length(dts)
    ref = readfix("hmm_occurrence.json")
    init = SPSM.SmoothARPeriodicHMM(Float64.(ref["init"]["a"]), nestedarray(ref["init"]["theta_A"]),
        nestedarray(ref["init"]["theta_B"]), 366)
    em = (maxiter = 1000, tol = 1e-8, robust = true)

    @testset "learned regimes and rain (L1 of the HMM)" begin
        spec = ProductGenerator(Regimes(K = 2, init = init, em = em); RR = Rain())
        g = SWGC.fit(spec, wd; solver = LBFGS(), seed = 1, verbose = false)
        @test SWGC.nregimes(g) == 2 && SWGC.dates(g) == dts[2:end] && SWGC.nobs(g) == N - 1
        c = B._hmm_coefs(SWGC.regime_model(g))
        @test isapprox(c.A, nestedarray(ref["theta_A"]); rtol = 1e-6, atol = 1e-8)
        @test isapprox(c.B, nestedarray(ref["theta_B"]); rtol = 1e-6, atol = 1e-8)
        @test SWGC.decode(g).regime == CSV.File(joinpath(FIX, "hmm_viterbi.csv")).z_hat
        θ = g[:RR]
        @test θ.occurrence.reused && !θ.occurrence.delegate && θ.occurrence.loglik == 0.0 && θ.occurrence.dof == 0
        @test θ.occurrence.P == B._hmm_p(SWGC.regime_model(g))
        R = SWGC.params(g).regimes
        info = SWGC.fitinfo(g)
        lt = info.likelihood
        @test keys(lt) == (:regimes, :RR) && lt.regimes.loglikelihood == R.loglikelihood && lt.regimes.dof == R.dof
        @test lt.RR.loglikelihood ≈ θ.amount_loglik && lt.RR.dof == θ.amount_dof && lt.RR.objective === :conditional
        @test (lt.regimes.objective, lt.regimes.numerics) === (:marginal, :exact)
        @test info.history.regimes.converged && info.history.blocks.RR.dof == θ.amount_dof && info.seed == 1
        @test SWGC.bic(g; by = :regimes) ≈ -2 * R.loglikelihood + R.dof * log(N - 1)
        @test SWGC.dof(g) == R.dof + θ.amount_dof
        @test g[:RR].copula.independent == (2,) && g[:RR].loglik ≈ θ.amount_loglik
        # the fitted spec refits to the same parameters
        g2 = SWGC.fit(SWGC.spec(g), wd; solver = LBFGS(), seed = 1, verbose = false)
        @test g2[:RR].expmix == θ.expmix && SWGC.decode(g2).regime == SWGC.decode(g).regime

        past = wd[Date(2006, 12, 25):Day(1):Date(2006, 12, 31)]
        sims = SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 12, 31); nsim = 5, seed = 9, past)
        RRs = sims[:RR]
        @test size(RRs) == (3, 365, 5) && all(>=(0), RRs) && any(>(0), RRs) && all(in(1:2), sims[:regime])
        @test SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 12, 31); nsim = 5, seed = 9, past,
            threads = false)[:RR] == RRs
    end

    @testset "K selection through the engine" begin
        spec = ProductGenerator(Regimes(K = 2:3, init = SPSM.SliceEM([0], 1, 0.8), em = (maxiter = 15, tol = 1e-3, robust = true));
            RR = Rain(amount = nothing, copula = nothing))
        g = SWGC.fit(spec, wd; solver = LBFGS(), seed = 1, verbose = false)
        sel = SWGC.fitinfo(g).history.selection
        K = SWGC.spec(g).regimes.K
        @test K isa Int && K == sel[argmin([s.bic for s in sel])].K && SWGC.nregimes(g) == K && length(sel) == 2
        @test SWGC.spec(g).blocks.RR.copula === nothing
    end

    @testset "frozen regimes: reuse or refit the occurrence" begin
        hmm = SPSM.SmoothARPeriodicHMM(Float64.(ref["a"]), nestedarray(ref["theta_A"]), nestedarray(ref["theta_B"]), 366)
        rain0 = Rain(amount = nothing, copula = nothing)
        fit1(frozen, rain = rain0) = SWGC.fit(ProductGenerator(frozen; RR = rain), wd; solver = LBFGS(), seed = 1, verbose = false)
        P = B._hmm_p(hmm)
        g = fit1(Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "3"]))
        θ = g[:RO]
        @test θ.occurrence.reused && θ.occurrence.P == P && θ.occurrence.model === hmm && θ.occurrence.dof == 0
        @test θ.occurrence.loglik < 0 && !SWGC.params(g).regimes.owns_occurrence
        @test SWGC.loglikelihood(g) ≈ θ.occurrence.loglik
        # the stations of the HMM in another order: the rows follow the data
        g = fit1(Regimes(hmm, (DATE = dts, z = z); stations = ["3", "1", "2"]))
        @test g[:RO].occurrence.reused && g[:RO].occurrence.P == P[:, [2, 3, 1], :, :]
        # unknown stations, other stations, another memory or season, or from = :data: refit given the path
        for (frozen, rain) in ((Regimes(hmm, (DATE = dts, z = z)), rain0),
                               (Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "9"]), rain0),
                               (Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "3"]),
                                Rain(occurrence = Occurrence(memory = 2), amount = nothing, copula = nothing)),
                               (Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "3"]),
                                Rain(occurrence = Occurrence(season = 2), amount = nothing, copula = nothing)),
                               (Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "3"]),
                                Rain(occurrence = Occurrence(from = :data), amount = nothing, copula = nothing)))
            gr = fit1(frozen, rain)
            @test !gr[:RO].occurrence.reused && gr[:RO].occurrence.dof > 0
        end
        # a refit on the true path reproduces the legacy occurrence curves of the fixture
        gd = fit1(Regimes(hmm, (DATE = dts, z = z)), Rain(occurrence = Occurrence(from = :data), amount = nothing, copula = nothing))
        @test isapprox(gd[:RO].occurrence.P, fixture_pcurves(); rtol = 1e-6)
    end

    @testset "windows: the days before are the past" begin
        rain0 = Rain(amount = nothing, copula = nothing)
        spec = ProductGenerator(NoRegimes(); RR = rain0)
        all_days = SWGC.fit(spec, wd; solver = LBFGS(), seed = 1, verbose = false)
        win = SWGC.fit(spec, wd; solver = LBFGS(), seed = 1, verbose = false, window = dts[101]:Day(1):dts[end])
        @test all_days[:RO].occurrence.nobs == 3 * (N - 1)
        @test win[:RO].occurrence.nobs == 3 * (N - 100)                  # the last day before the window is the lag
        @test SWGC.nobs(win) == N - 100 && SWGC.dates(win) == dts[101:end]
        @test win[:RO].occurrence.pwet != all_days[:RO].occurrence.pwet
    end
end
