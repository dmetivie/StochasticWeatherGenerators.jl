# The margins of the codepaper: Blocks against the fixtures of the paper code (rows M1 to M5, J1 and the PIT part of L1).

@testset "codepaper margins" begin
    cp = codepaper_data()
    T, K, D = 366, 2, 6
    S1 = cpfix("margins.json")
    θref = (p = fixarray(S1["margins"]["p"]), κ = fixarray(S1["margins"]["κ"]), σ = fixarray(S1["margins"]["σ"]),
        ξ = fixarray(S1["margins"]["ξ"]))
    pooled = (p = fixarray(S1["pooled"]["p"]), κ = fixarray(S1["pooled"]["κ"]), σ = fixarray(S1["pooled"]["σ"]),
        ξ = fixarray(S1["pooled"]["ξ"]))
    RR, z, n2t = cp.RR, cp.z, cp.n2t
    N = size(RR, 2)
    margins = codepaper_margins()
    reflaws = B.rain_distributions(θref, T; a = 0.1, b = 1.0)
    # the context of the fit of the Rain block `b` given the true regimes, its amounts by `amount`
    rain_ctx(b, amount) = B.FitContext(cp.wd; name = :RR, z, K, past = cp.past, solver = LBFGS(),
        estimator = B._resolve_estimator(b, (occurrence = OccurrenceFit(from = :data), amount), "RR"))

    @testset "M1: the laws" begin
        # the same laws from the cache of a Spliced part
        tailcoef = cat(θref.κ, θref.σ, θref.ξ; dims = 3)
        _, p, laws2 = B._spliced_caches(margins, θref.p, tailcoef, T)
        for c in S1["cells"]
            k, s, t = c["k"], c["s"], c["t"]
            r, q, ex = Float64.(c["r"]), Float64.(c["q"]), Float64.(c["excess"])
            for d in (reflaws[k, s, t], laws2[k, t, s])
                @test d.p ≈ c["p"] rtol = 1e-12
                @test cdf.(Ref(d), r) ≈ Float64.(c["cdf"]) rtol = 1e-12
                @test quantile.(Ref(d), q) ≈ Float64.(c["quantile"]) rtol = 1e-12
                @test logpdf.(Ref(d.tail), ex) ≈ Float64.(c["tail_logpdf"]) rtol = 1e-12
                @test all(params(d.tail) .≈ (c["κ"], c["σ"], c["ξ"]))
            end
        end
        @test p[:, 60, 3] ≈ [reflaws[k, 3, 60].p for k in 1:K] rtol = 1e-12
    end

    # the wet amounts and the days of each cell
    cell(k, s) = (idx = [n for n in 1:N if z[n] == k && RR[s, n] >= 0.1]; (RR[s, idx], n2t[idx]))

    @testset "M2: the probability of the body (least squares, the estimator of the fixtures)" begin
        for k in 1:K, s in 1:D
            r, t = cell(k, s)
            @test B._fit_weight(LogitLeastSquares(), r, t, T, 2; at = 1.0) ≈ θref.p[k, s, :] rtol = 1e-12
        end
    end

    @testset "M3: one EGPD fit (S1b)" begin
        e = cpfix("egpd_cell.json")
        y, t, θ0, uref = Float64.(e["y"]), Int.(e["t"]), Float64.(e["theta0"]), Float64.(e["u"])
        @test length(y) == e["n"] && e["retcode"] == "Success"
        est = MaximumLikelihood(solver = NelderMead(), maxiters = e["maxiters"],
            additional_loss = CurveTarget(:κ; target = 1.0, scale = e["penalty"]))
        u, info = B._fit_tail(Seasonal(EGPD; season = 2), est, y, t, θ0, T; maxiters = e["maxiters"], solver = nothing)
        reldiff = maximum(abs.(u .- uref) ./ max.(abs.(uref), 1e-300))
        @info "M3: EGPD cell fit" iterations = (info.iterations, e["iterations"]) max_relative_difference = reldiff
        # the objective of the paper code at the coefficients, times n
        family = B.egpd_family(T, 2)
        design = SPSM.PeriodicDesign(family.spec, 1:T)
        groups = SPSM.group_by_time(t, T)
        nll = SPSM.PeriodicNLL(family, design, y, groups)
        w = length.(groups) ./ length(y)
        Xκ = design.designs[SPSM.blockindex(family.spec, :κ)]
        objective(c) = nll(c) + B._κ_penalty(zeros(T), Xκ, SPSM.coefs(family.spec, c, :κ), w, e["penalty"])
        @test objective(uref) ≈ e["objective"] rtol = 1e-12
        @test info.iterations == e["iterations"] && info.converged
        @test u ≈ uref rtol = 1e-8
        @test objective(u) ≈ e["objective"] rtol = 1e-8
        # fit_egpd is the same fit
        @test B.fit_egpd(y, t, θ0, T; maxiters = e["maxiters"], solver = NelderMead()) == u
    end

    @testset "M4: the margins of a Rain block given the true regimes" begin
        b = Rain(amount = margins, copula = nothing)
        θ = B.fit_block(b, rain_ctx(b, codepaper_estimator()))
        sp = θ.amounts
        @test size(sp.weight) == (K, D, 5) && size(sp.tailcoef) == (K, D, 15) && size(sp.pooled) == (D, 15)
        @test isempty(sp.fallback) && θ.amount_nobs == count(RR .>= 0.1)
        # the pooled fits and the probabilities
        for s in 1:D
            @test sp.pooled[s, :] ≈ [pooled.κ[1, s, :]; pooled.σ[1, s, :]; pooled.ξ[1, s, :]] rtol = 1e-6
            for k in 1:K
                @test sp.weight[k, s, :] ≈ θref.p[k, s, :] rtol = 1e-6
            end
        end
        # the coefficients of the cells sit in a flat region of the likelihood: the fitted laws are compared
        refcoef = cat(θref.κ, θref.σ, θref.ξ; dims = 3)
        # the Nelder-Mead path is the one of the paper code, so the coefficients are the same
        @info "M4: largest relative difference of the tail coefficients" value = maximum(abs.(sp.tailcoef .- refcoef) ./ max.(abs.(refcoef), 1e-8))
        @test sp.tailcoef ≈ refcoef rtol = 1e-6
        grid = [0.1, 0.5, 1.0, 1.5, 4.0, 20.0, 60.0]
        qs = [0.01, 0.2, 0.5, 0.9, 0.99]
        for k in 1:K, s in 1:D, t in (1, 60, 200, 366)
            @test cdf.(Ref(sp.laws[k, t, s]), grid) ≈ cdf.(Ref(reflaws[k, s, t]), grid) rtol = 1e-4 atol = 1e-8
            @test quantile.(Ref(sp.laws[k, t, s]), qs) ≈ quantile.(Ref(reflaws[k, s, t]), qs) rtol = 1e-3
        end
    end

    @testset "M5: the probability of the body by maximum likelihood (the current paper code)" begin
        for (k, s) in ((1, 1), (2, 4))
            r, t = cell(k, s)
            c = B.fit_small_rain_probability(r, t, T, 2; b = 1.0)
            @test c == B._fit_weight(MaximumLikelihood(), r, t, T, 2; at = 1.0)
            # the score vanishes, and the Bernoulli fit of SPSM finds the same maximum
            X = SPSM.design_matrix(SPSM.TrigBasis(T, 2), t)
            y = Float64.(r .<= 1.0)
            @test maximum(abs, X' * (B.logistic.(X * c) .- y)) < 1e-5
            m0 = SPSM.SmoothDistribution(Bernoulli, T; K = 1, season = 2,
                init = B._fit_weight(LogitLeastSquares(), r, t, T, 2; at = 1.0))
            byhand = B._first(SPSM.fit_mle(m0, y; n2t = t, solver = LBFGS()))
            @test c ≈ vec(SPSM.column(byhand.family.spec, SPSM.coef(byhand), 1)) rtol = 1e-5
            # the likelihood of the maximum is at least that of the least squares fit of the fixtures
            ll(c) = sum(ifelse.(r .<= 1.0, log.(B.logistic.(X * c)), log1p.(-B.logistic.(X * c))))
            @test ll(c) >= ll(θref.p[k, s, :])
        end
    end

    @testset "M6: the margins of the paper code at d025421: pooled starts, maximum likelihood, shrinkage" begin
        S = cpfix_d025421("margins.json")
        @test S["settings"]["maxiters"] == 10_000 && S["settings"]["maxiters_pooled"] == 5000
        b = Rain(amount = margins, copula = nothing)
        for name in ("none", "tame")
            λ, λξ = S["shrinkage"][name]["shrinkage"], S["shrinkage"][name]["ξ_shrinkage"]
            fix = S["fits"][name]
            ref, pref = fixmargins(fix["margins"]), fixmargins(fix["pooled"])
            est = codepaper_estimator(; maxiters = 10_000, pooled_maxiters = 5000, shrinkage = λ,
                harmonic_shrinkage = λξ == 0 ? (;) : (ξ = λξ,), weight = MaximumLikelihood(shrinkage = λ))
            sp = B.fit_block(b, rain_ctx(b, est)).amounts
            @test isempty(sp.fallback)
            for s in 1:D
                @test sp.pooled[s, :] ≈ [pref.κ[1, s, :]; pref.σ[1, s, :]; pref.ξ[1, s, :]] rtol = 1e-6
                for k in 1:K
                    # Newton's method from the pooled probability of the station, as in the paper code
                    @test sp.weight[k, s, :] ≈ ref.p[k, s, :] rtol = 1e-12
                end
            end
            refcoef = cat(ref.κ, ref.σ, ref.ξ; dims = 3)
            rel = maximum(abs.(sp.tailcoef .- refcoef) ./ max.(abs.(refcoef), 1e-8))
            @info "M6 ($name): largest relative difference of the tail coefficients" rel
            @test sp.tailcoef ≈ refcoef rtol = 1e-6
            laws = B.rain_distributions(ref, T; a = 0.1, b = 1.0)
            for c in fix["cells"]
                k, s, t = c["k"], c["s"], c["t"]
                d = sp.laws[k, t, s]
                @test d.p ≈ c["p"] rtol = 1e-12
                @test cdf.(Ref(d), Float64.(c["r"])) ≈ Float64.(c["cdf"]) rtol = 1e-6
                @test quantile.(Ref(d), Float64.(c["q"])) ≈ Float64.(c["quantile"]) rtol = 1e-6
                @test cdf.(Ref(laws[k, s, t]), Float64.(c["r"])) ≈ Float64.(c["cdf"]) rtol = 1e-12
            end
        end
    end

    @testset "J1: the jitter of the rounded amounts" begin
        S2 = cpfix("latent.json")
        Random.seed!(S2["seed"])
        rng = copy(Random.default_rng())
        @test B.spread_small_amounts(rng, RR; a = 0.1, b = 1.0) == fixarray(S2["R_latent"])
    end

    @testset "L1: the levels of the latent field (the PIT part)" begin
        S2 = cpfix("latent.json")
        pd = fixarray(cpfix("pdry.json")["pdry"])
        laws = Array{eltype(reflaws)}(undef, K, T, D)
        for k in 1:K, t in 1:T, s in 1:D
            laws[k, t, s] = reflaws[k, s, t]
        end
        spec = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0)
        d = B.AmountFitData(RR, BitMatrix(RR .> 0), 1:N, pd, z, n2t, K, T, spec, nothing,
            (laws = laws, expmix = nothing, mixtures = nothing))
        # X = Φ⁻¹(pdry + (1 - pdry) clamp(U, 1e-6, 1 - 1e-6)) as in `latent_field`
        latent(U) = [isnan(U[s, n]) ? NaN : quantile(Normal(), pd[s, n] + (1 - pd[s, n]) * clamp(U[s, n], 1e-6, 1 - 1e-6))
                     for s in 1:D, n in 1:N]
        Random.seed!(S2["seed"])
        Xj = latent(B.pit(d; ties = :jitter, rng = copy(Random.default_rng())))
        Xref = fixarray(S2["X_jit"])
        @test isequal(isnan.(Xj), isnan.(Xref))
        @test filter(!isnan, Xj) ≈ filter(!isnan, Xref) rtol = 1e-12
        Xr = latent(B.pit(d))
        Xrefr = fixarray(S2["X_raw"])
        @test isequal(isnan.(Xr), isnan.(Xrefr))
        @test filter(!isnan, Xr) ≈ filter(!isnan, Xrefr) rtol = 1e-12
    end
end
