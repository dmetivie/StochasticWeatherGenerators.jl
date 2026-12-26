@testset "edge cases of fits and simulations" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    dts = collect(dates(wd))
    N = length(dts)
    ref = readfix("hmm_occurrence.json")
    hmm = SPSM.SmoothARPeriodicHMM(Float64.(ref["a"]), nestedarray(ref["theta_A"]), nestedarray(ref["theta_B"]), 366)
    frozen = Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "3"])

    @testset "missing values in the window are Core errors" begin
        TX = Matrix{Union{Missing,Float64}}(wd[:TX])
        TX[2, 50] = missing
        bad = WeatherData((TX = TX,), dts; stations = stations(wd))
        err = try SWGC.fit(ProductGenerator(; TX = Temperature()), bad; seed = 1, verbose = false); nothing catch e; e end
        @test err isa ArgumentError && occursin("TX has 1 missing day", err.msg) && occursin("station 2", err.msg)
        # a window that avoids it fits
        g = SWGC.fit(ProductGenerator(; TX = Temperature(dependence = nothing)), bad; window = dts[51]:Day(1):dts[end], seed = 1,
            solver = LBFGS(), verbose = false)
        @test SWGC.dates(g) == dts[51:end]
    end

    @testset "the calendars: 29 February" begin
        # Leap366: the 29 February of 2004 is the period index 60, once
        ctx = B.FitContext(wd; name = :TX)
        @test count(==(60), ctx.n2t) == 1 && ctx.n2t[findfirst(==(Date(2004, 2, 29)), dts)] == 60
        g = SWGC.fit(ProductGenerator(; TX = Temperature(dependence = nothing)), wd; solver = LBFGS(), seed = 1, verbose = false)
        # the stationary mean of the AR(1), and no marginal law for a law conditional on the previous day
        st = first(SWGC.stations(g))
        @test curve(g, :TX, :mean; station = st) ≈ curve(g, :TX, :μ; station = st) ./ (1 .- curve(g, :TX, :ρ; station = st))
        @test_throws ArgumentError B.marginal(g, :TX; station = st, t = 1)
        s = SWGC.simulate(g, 2008; nsim = 2, seed = 1)
        @test size(s[:TX]) == (3, 366, 2) && !any(isnan, s[:TX]) && Date(2008, 2, 29) in SWGC.dates(s)
        # NoLeap365: the index 60 is never produced and the 29 February is refused
        nd = collect(Date(2001, 1, 1):Day(1):Date(2002, 12, 31))
        X = 10 .+ 5 .* sin.(2π .* (1:length(nd))' ./ 365) .+ randn(Random.Xoshiro(3), 2, length(nd))
        wn = WeatherData((TX = X,), nd; stations = [1, 2], calendar = SWGC.NoLeap365())
        @test 60 ∉ B.FitContext(wn; name = :TX).n2t
        gn = SWGC.fit(ProductGenerator(; TX = Temperature(dependence = nothing)), wn; solver = LBFGS(), seed = 1, verbose = false)
        sn = SWGC.simulate(gn, 2003:2004; nsim = 2, seed = 2)
        @test size(sn[:TX]) == (2, 730, 2) && !any(isnan, sn[:TX])
        @test all(d -> SWGC.period_index(SWGC.NoLeap365(), d) != 60, SWGC.dates(sn))
        @test_throws ArgumentError SWGC.simulate(gn, [Date(2004, 2, 28), Date(2004, 2, 29)]; nsim = 1, seed = 1)
    end

    @testset "estimates that are not positive definite are projected" begin
        rng = Random.Xoshiro(1)
        n = 300
        X = randn(rng, 3, n)
        X[2, 1:100] = X[1, 1:100] .+ 0.05 .* randn(rng, 100)
        X[3, 101:200] = X[1, 101:200] .+ 0.05 .* randn(rng, 100)
        X[3, 201:300] = -X[2, 201:300] .+ 0.05 .* randn(rng, 100)
        mask = falses(3, n)
        mask[1:2, 1:100] .= true
        mask[[1, 3], 101:200] .= true
        mask[2:3, 201:300] .= true
        dep = MultisiteGaussian()
        mats = B.fit_dependence(dep, PairwiseRank(), X, mask, [1:n, 1:n])
        @test all(C -> minimum(eigvals(Symmetric(C))) > -1e-8 && all(diag(C) .≈ 1), mats)
        for ind in ((), (2,))
            p = B.GaussianDependenceParams(:regime, mats, ind)
            for g in 1:2
                F = B.factor(p, g)
                @test isapprox(F * transpose(F), p.used[g]; atol = 1e-8)
            end
            @test (2 in ind) ? p.used[2] == Matrix(1.0I, 3, 3) : p.used[2] == p.estimated[2]
        end
    end

    @testset "duplicated stations (|ρ| = 1)" begin
        RR = Float64.(wd[:RR])
        w2 = WeatherData((RR = vcat(RR[1:1, :], RR[1:1, :]),), dts; stations = [1, 2])
        rp = Rain(dependence = MultisiteGaussian(by = :pooled))
        ctx = B.FitContext(w2; name = :RR, z, K = 2, solver = LBFGS(),
            estimator = B._resolve_estimator(rp, OccurrenceFit(from = :data), "RR"))
        θ = B.fit_block(rp, ctx)
        C = only(θ.dependence.used)
        @test C[1, 2] > 1 - 1e-6
        F = B.factor(θ.dependence, 1)
        @test isapprox(F * transpose(F), C; atol = 1e-8)
        out = B.simulate_block_noise(rp, θ;
            dates = Date(2007, 1, 1):Day(1):Date(2007, 3, 1), z = ones(Int, 60), K = 2, name = :RR, stations = 1:2)
        wet = out.derived[:occurrence]
        @test size(wet) == (2, 60) && all(isfinite, out.values.RR)
    end

    @testset "simulations do not depend on threads or members" begin
        spec = ProductGenerator(frozen; RR = Rain(amount = Mixture(Exponential, 2)), TX = Temperature(dependence = nothing))
        g = SWGC.fit(spec, wd, TwoStage(RR = MixtureEM(maxiter = 50)); solver = LBFGS(), seed = 5, verbose = false)
        days = Date(2007, 1, 1):Day(1):Date(2007, 6, 30)
        past = wd[dts[end]:Day(1):dts[end]]
        full = SWGC.simulate(g, days; nsim = 6, seed = 31, past)
        @test SWGC.simulate(g, days; nsim = 6, seed = 31, past, threads = false)[:RR] == full[:RR]
        part = SWGC.simulate(g, days; nsim = 6, seed = 31, past, members = 3:5)
        for v in (:RR, :TX)
            @test part[v] == full[v][:, :, 3:5]
        end
        @test part[:regime] == full[:regime][:, 3:5]
        @test SWGC.simulate(g, days; nsim = 6, seed = 32, past)[:TX] != full[:TX]
    end

    @testset "spatial regimes: occurrences sampled by SPSM, nothing saved" begin
        rng = Random.Xoshiro(2)
        K, D = 2, 3
        sp = SPSM.SmoothARPeriodicHMMSpatial(fill(0.5, K), 0.5 .* randn(rng, K, K - 1, 3), 0.5 .* randn(rng, K, D, 2, 3),
            0.3 .* randn(rng, K, 3), 366, [0.0 1 2; 1 0 1; 2 1 0]; QMC_m = 5)
        n = 120
        zs = rand(rng, 1:K, n)
        w = wd[dts[1]:Day(1):dts[n]]
        src = Regimes(sp, (DATE = dts[1:n], z = zs); stations = ["1", "2", "3"])
        g = SWGC.fit(ProductGenerator(src; RR = Rain(amount = nothing, dependence = nothing)), w; seed = 1, solver = LBFGS(),
            verbose = false)
        oc = g[:RO].occurrence
        @test oc isa B.DelegatedOccurrenceParams && oc.model === sp && oc.loglik == 0.0 && SWGC.nregimes(g) == 2
        sims = SWGC.simulate(g, dts[n+1]:Day(1):dts[n+20]; nsim = 2, seed = 3, past = w[dts[n]:Day(1):dts[n]],
            given = (regime = rand(rng, 1:K, 20),))
        @test size(sims[:RO]) == (3, 20, 2) && all(x -> x in (0.0, 1.0), sims[:RO])
        # the spatial HMM is saved with the generator, which simulates the same after loading
        io = IOBuffer()
        SWGC.save_generator(io, g)
        g2 = SWGC.load_generator(IOBuffer(String(take!(io))))
        given = (regime = rand(Random.Xoshiro(7), 1:K, 20),)
        past2 = w[dts[n]:Day(1):dts[n]]
        @test SWGC.simulate(g2, dts[n+1]:Day(1):dts[n+20]; nsim = 2, seed = 3, past = past2, given)[:RO] ==
              SWGC.simulate(g, dts[n+1]:Day(1):dts[n+20]; nsim = 2, seed = 3, past = past2, given)[:RO]
        d = SWGC.decode(g, w; rng = Random.Xoshiro(1))
        @test length(d.regime) == n - 1 && all(in(1:K), d.regime)
        # stations in another order than the data cannot use the spatial emission
        src2 = Regimes(sp, (DATE = dts[1:n], z = zs); stations = ["3", "1", "2"])
        @test_throws ArgumentError SWGC.fit(ProductGenerator(src2; RR = Rain(amount = nothing, dependence = nothing)), w; seed = 1,
            solver = LBFGS(), verbose = false)
    end

    @testset "constant parameters (degree 0) and memory 0" begin
        ctx = B.FitContext(wd; name = :TX, z, K = 2, solver = LBFGS())
        θ = B.fit_block(Temperature(season = (μ = 2, ρ = 0, σ = 1), dependence = nothing), ctx)
        @test all(θ.ρ[:, t, :] == θ.ρ[:, 1, :] for t in 1:366) && !all(θ.μ[:, 100, :] == θ.μ[:, 1, :])
        @test length(SPSM.coef(θ.models[1]).ρ) == 1 * 2 && θ.dof == 3 * (5 * 2 + 1 * 2 + 3 * 2)
        θ0 = B.fit_block(Temperature(season = 0, dependence = nothing), ctx)
        @test all(θ0.μ[:, t, :] == θ0.μ[:, 1, :] for t in 1:366) && all(θ0.σ[:, t, :] == θ0.σ[:, 1, :] for t in 1:366)
        out = B.simulate_block_noise(Temperature(dependence = nothing), θ; dates = Date(2007, 1, 1):Day(1):Date(2007, 1, 30),
            z = ones(Int, 30), K = 2, name = :TX)
        @test size(out.values.TX) == (3, 30) && all(isfinite, out.values.TX)
        ctxd = B.FitContext(wd; name = :TN, z, K = 2, solver = LBFGS(),
            parents = (TX = (values = Float64.(wd[:TX]), innovations = nothing),))
        θd = B.fit_block(Difference(:TX; season = 0, coupling_season = 0), ctxd)
        @test size(θd.u) == (1, 2, 3) && all(θd.shape[:, t, :] == θd.shape[:, 1, :] for t in 1:366)

        # memory 0: the occurrence does not depend on the previous day
        r0 = Rain(occurrence = Occurrence(memory = 0, season = 0), amount = Mixture(Exponential, 2; season = 0), dependence = nothing)
        est0 = B._resolve_estimator(r0, (occurrence = OccurrenceFit(from = :data), amount = MixtureEM(maxiter = 30)), "RR")
        θr = B.fit_block(r0, B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS(), estimator = est0))
        @test size(θr.occurrence.P) == (2, 3, 1, 366) && all(θr.occurrence.P[:, :, 1, t] == θr.occurrence.P[:, :, 1, 1] for t in 1:366)
        @test θr.occurrence.nobs == 3 * length(z) && size(θr.expmix[1]) == (2, 366, 2, 3)
        o = B.simulate_block_noise(r0, θr; dates = Date(2007, 1, 1):Day(1):Date(2007, 1, 30), z = ones(Int, 30), K = 2, name = :RR)
        @test size(o.values.RR) == (3, 30) && all(>=(0), o.values.RR)

        # a generator with constant parts survives JSON
        spec = ProductGenerator(NoRegimes(); TX = Temperature(season = (μ = 2, ρ = 0, σ = 1), dependence = nothing),
            RR = Rain(occurrence = Occurrence(memory = 0, season = 0), amount = Mixture(Exponential, 2; season = 0), dependence = nothing))
        g = SWGC.fit(spec, wd, TwoStage(RR = MixtureEM(maxiter = 30)); solver = LBFGS(), seed = 1, verbose = false)
        io = IOBuffer()
        SWGC.save_generator(io, g)
        g2 = SWGC.load_generator(IOBuffer(take!(io)))
        days = Date(2007, 1, 1):Day(1):Date(2007, 3, 31)
        a, b = SWGC.simulate(g, days; nsim = 2, seed = 5), SWGC.simulate(g2, days; nsim = 2, seed = 5)
        @test a[:TX] == b[:TX] && a[:RR] == b[:RR] && SWGC.spec(g2) == spec
    end

    @testset "an empty past is no past for a Variable" begin
        ctx = B.FitContext(wd; name = :TX, z, K = 2, solver = LBFGS())
        θ = B.fit_block(Temperature(dependence = nothing), ctx)
        X = Float64.(wd[:TX])
        empty_past = (TX = zeros(3, 0),)
        ctx_empty = B.FitContext(wd; name = :TX, z, K = 2, past = empty_past)
        ε0 = B.innovations(Temperature(), θ, (TX = X,), ctx)
        @test B.innovations(Temperature(), θ, (TX = X,), ctx_empty) == ε0
        # a one-day past does standardize the first day with that day
        ctx_day = B.FitContext(wd; name = :TX, z, K = 2, past = (TX = X[:, 1:1],))
        εd = B.innovations(Temperature(), θ, (TX = X,), ctx_day)
        @test εd[:, 2:end] == ε0[:, 2:end] && εd[:, 1] != ε0[:, 1]
        # the simulation starts at the stationary law, as without past
        kw = (dates = Date(2007, 1, 1):Day(1):Date(2007, 1, 30), z = ones(Int, 30), K = 2, name = :TX)
        none = B.simulate_block_noise(Temperature(dependence = nothing), θ; kw...)
        emp = B.simulate_block_noise(Temperature(dependence = nothing), θ; kw..., past = empty_past)
        @test emp.values.TX == none.values.TX && all(isfinite, emp.values.TX)
    end

    @testset "past: only the variables that the blocks remember must be complete" begin
        spec = ProductGenerator(NoRegimes(); RR = Rain(), TX = Temperature(dependence = nothing), TN = Difference(:TX))
        g = SWGC.fit(spec, wd; solver = LBFGS(), seed = 1, verbose = false)
        days = Date(2007, 1, 1):Day(1):Date(2007, 1, 10)
        function pastwith(gap)       # the last 3 days, with a missing value of `gap` at station 1 on the last day
            cols = [v => (M = Matrix{Union{Missing,Float64}}(wd[v][:, end-2:end]); v == gap && (M[1, end] = missing); M)
                    for v in (:RR, :TX, :TN, :QQ)]
            return WeatherData(NamedTuple(cols), dts[end-2:end]; stations = stations(wd))
        end
        simulate(gap) = SWGC.simulate(g, days; nsim = 2, seed = 3, past = pastwith(gap))
        clean = simulate(nothing)
        # QQ is no variable of the generator and TN has no memory: neither is read
        for gap in (:QQ, :TN), v in (:RR, :TX, :TN)
            @test simulate(gap)[v] == clean[v]
        end
        for gap in (:RR, :TX)
            err = try simulate(gap); nothing catch e; e end
            @test err isa ArgumentError && occursin("missing $gap", err.msg)
        end
    end

    @testset "a Rain block under another name than RR remembers its past" begin
        wx = WeatherData((XR = Float64.(wd[:RR]),), dts; stations = stations(wd))
        g = SWGC.fit(ProductGenerator(NoRegimes(); XR = Rain(amount = nothing, dependence = nothing)), wx; solver = LBFGS(),
            seed = 1, verbose = false)
        day = Date(2007, 1, 1):Day(1):Date(2007, 1, 1)
        wetfreq(x) = vec(mean(SWGC.simulate(g, day; nsim = 3000, seed = 4,
            past = WeatherData((XR = fill(x, 3, 1),), [dts[end]]; stations = stations(wd)))[:RO][:, 1, :]; dims = 2))
        @test all(wetfreq(1.0) .- wetfreq(0.0) .> 0.03)
    end

    @testset "frozen regimes that stop before the data end: a Difference fits on an empty past" begin
        short = Regimes(hmm, (DATE = dts[1:N-30], z = z[1:N-30]); stations = ["1", "2", "3"])
        spec = ProductGenerator(short; TX = Temperature(dependence = nothing), TN = Difference(:TX))
        g = SWGC.fit(spec, wd; solver = LBFGS(), seed = 1, verbose = false)
        @test SWGC.dates(g) == dts[1:N-30]
        @test all(isfinite, g[:TN].shape) && all(isfinite, g[:TN].u) && isfinite(SWGC.loglikelihood(g))
    end
end
