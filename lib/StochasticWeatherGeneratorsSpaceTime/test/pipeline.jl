# The rain model of the codepaper through the blocks: SpaceTime against the fixtures of the paper code
# (rows L1, X1, X2 and E2E of the plan, §4.2).

@testset "pipeline" begin
    cp = codepaper_field()
    (; Y, Ypast, z, n2t, h, R, pdry, truth) = cp
    D, N = size(Y)
    T, K = 366, 2
    seeded(s) = (Random.seed!(s); copy(Random.default_rng()))
    # the margins of the fixtures: the probability of the body by least squares, as in the codepaper then
    margins = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2, init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(),
        maxiters = 2000, pooled_maxiters = 1000, additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1)); at = 1.0,
        weight = SeasonalProbability(season = 2, estimator = LogitLeastSquares()))
    caches(laws) = (laws = permutedims(laws, (1, 3, 2)), expmix = nothing, mixtures = nothing)   # K×D×T to K×T×D
    amount_data(; R = R, days = 1:N, pdry = pdry, z = z, laws, amount = margins, θamount = nothing) =
        Blocks.AmountFitData(R, BitMatrix(R .> 0), days, pdry, z, n2t, K, T, amount, θamount, caches(laws))

    @testset "the latent field of the amounts (L1)" begin
        laws = Blocks.rain_distributions(fixmargins(readfix("margins.json")["margins"]), T; a = 0.1, b = 1.0)
        latent = readfix("latent.json")
        # the jitter of the codepaper, from the same generator state
        @test Blocks.spread_small_amounts(seeded(latent["seed"]), R; a = 0.1, b = 1.0) == fixarray(latent["R_latent"])
        # `pit` with the jitter, then the latent transform
        U = Blocks.pit(amount_data(; laws); ties = :jitter, rng = seeded(latent["seed"]), resolution = 0.1)
        X, pd = ST._latent_values(U, Y, pdry, 1e-6)
        Xref = fixarray(latent["X_jit"])
        @test pd == pdry && isequal(isnan.(X), isnan.(Xref))
        @info "L1 PIT and latent transform: largest relative difference against the codepaper" maximum(abs.(X[Y] .- Xref[Y]) ./ abs.(Xref[Y]))
        @test isapprox(X, Xref; rtol = 1e-12, nans = true)
        # and without the jitter, from the rounded amounts
        U0 = Blocks.pit(amount_data(; laws); ties = :none)
        X0, _ = ST._latent_values(U0, Y, pdry, 1e-6)
        @test isapprox(X0, fixarray(latent["X_raw"]); rtol = 1e-12, nans = true)
        @test all(isnan, U0[.!Y]) && all(isfinite, U0[Y])
    end

    # the rain block with the true parameters of the codepaper: the dry probabilities, the amount laws and the field
    truth_params(lag) = begin
        P = permutedims(fixarray(readfix("pdry.json")["B"]), (1, 3, 4, 2))            # K×T×D×2 to K×D×2×T
        occ = Blocks.OccurrenceParams(nothing, P, nothing, nothing, vec(mean(Y; dims = 2)), false, false, false, 0.0, 0, 0)
        laws = permutedims(Blocks.rain_distributions(fixmargins(cp.meta["truth"]["margins"]), T; a = 0.1, b = 1.0), (1, 3, 2))
        amounts = Blocks.SplicedParams(zeros(K, D, 5), fill(nothing, K, D), zeros(K, D, 15), nothing, zeros(K, T, D), laws,
            Tuple{Int,Int}[])
        return Blocks.RainParams(occ, amounts, nothing, nothing, ST.ConditionalFieldParams(truth, h, lag), 0.0, 0, 0)
    end

    @testset "the sampler through a Rain block (X1, X2)" begin
        b = Rain(occurrence = Occurrence(from = :data), amount = margins, copula = ConditionalField(truth; distances = h))
        for run in readfix("sampler.json")["runs"]
            w = run["first"]:run["last"]
            θ = truth_params(run["lag"])
            past = w.start == 1 ? cp.past : (RR = Float64.(Y[:, w.start-1:w.start-1]),)
            sim(noise) = Blocks.simulate_block_noise(b, θ; dates = cp.dates[w], z = z[w], past, noise, name = :RR, K)
            Xref, Rref = fixarray(run["X"]), fixarray(run["R"])
            # the occurrence is given, the amount noise is the generator of the reference
            out = sim((occurrence = Y[:, w], amount = seeded(run["seed"])))
            @test out.derived[:occurrence] == Y[:, w]
            @test isapprox(out.derived[:pdry], pdry[:, w]; rtol = 1e-12)
            @info "X1 sampler through Rain: largest relative difference against the codepaper" run["name"] maximum(abs.(out.values.RR .- Rref))
            @test isapprox(out.values.RR, Rref; rtol = 1e-12)
            # an injected field (X2)
            out2 = sim((occurrence = Y[:, w], amount = Xref))
            @test isapprox(out2.values.RR, Rref; rtol = 1e-12)
            @test all(out2.values.RR[.!Y[:, w]] .== 0)
        end
    end

    @testset "the pipeline given the regimes and the spatial HMM of the codepaper (E2E)" begin
        S6, S7 = readfix("hmm.json"), readfix("pipeline.json")
        ẑ = Int.(vec(fixarray(S6["viterbi"])))
        c = (a = vec(fixarray(S6["spatial"]["a"])), A = fixarray(S6["spatial"]["A"]), B = fixarray(S6["spatial"]["B"]),
            R = fixarray(S6["spatial"]["R"]))
        hmm = SPSM.SmoothARPeriodicHMMSpatial(c.a, c.A, c.B, c.R, T, h; QMC_m = 30)
        # the dry probabilities of the occurrence
        pdry_hat = Blocks.dry_probability(Array{Float64}(SPSM.curve(hmm, :p)), [Ypast Y], 1, ẑ, n2t)
        @test isapprox(pdry_hat, fixarray(S7["pdry_hat"]); rtol = 1e-14)
        # the margins given the path
        b0 = Rain(occurrence = Occurrence(from = :data), amount = margins, copula = nothing)
        θm = Blocks.fit_block(b0, Blocks.FitContext(cp.wd; name = :RR, z = ẑ, K, past = cp.past, solver = LBFGS()))
        sp = θm.amounts
        ref = S7["margins"]
        dmax = 0.0
        for k in 1:K, s in 1:D
            refcoef = [fixarray(ref["κ"])[k, s, :]; fixarray(ref["σ"])[k, s, :]; fixarray(ref["ξ"])[k, s, :]]
            dmax = max(dmax, maximum(abs.(sp.tailcoef[k, s, :] .- refcoef) ./ max.(abs.(refcoef), 1e-300)))
            @test sp.tailcoef[k, s, :] ≈ refcoef rtol = 1e-6
            @test sp.weight[k, s, :] ≈ fixarray(ref["p"])[k, s, :] rtol = 1e-6
        end
        @info "E2E margins given the Viterbi path: largest relative difference against the codepaper" dmax
        # the latent field of the amounts on the first 365 days, with the jitter of the codepaper
        days = 1:365
        pd = fill(NaN, D, N)
        pd[:, days] = pdry_hat[:, days]
        # the fixtures were made with LBFGS() and the solver's own tolerance
        field = ConditionalField(GneitingMatern; ties = :jitter, distances = h, estimator = PairwiseCensored(solver = LBFGS(), reltol = nothing))
        ctxf(rng) = Blocks.FitContext(cp.wd; name = :RR, z = ẑ, K, past = cp.past, solver = LBFGS(), rng)
        laws_ref = Blocks.rain_distributions(fixmargins(ref), T; a = 0.1, b = 1.0)
        a_ref = amount_data(; days, pdry = pd, z = ẑ, laws = laws_ref)
        Xref = fixarray(S7["X_hat"])
        Uref = Blocks.pit(a_ref; ties = :jitter, rng = seeded(S7["seed"]))[:, days]
        X, _ = ST._latent_values(Uref, Y[:, days], pdry_hat[:, days], 1e-6)
        @test Blocks.spread_small_amounts(seeded(S7["seed"]), R[:, days]; a = 0.1, b = 1.0) == fixarray(S7["R_latent"])
        @test isapprox(X, Xref; rtol = 1e-12, nans = true)
        # the covariance of the field, from the reference margins and from the fitted ones
        refθ = Float64.(S7["covariance"]["theta"])
        for (label, laws) in (("reference margins", laws_ref), ("fitted margins", permutedims(sp.laws, (1, 3, 2))))
            θf = Blocks.fit_amount_dependence(field, ctxf(seeded(S7["seed"])), amount_data(; days, pdry = pd, z = ẑ, laws))
            m = θf.structure
            θ = [m.c, m.a, m.α, m.β, m.δ, m.ν]
            @info "E2E covariance fit with the $label: largest absolute and relative differences against the codepaper" maximum(abs.(θ .- refθ)) maximum(abs.(θ .- refθ) ./ abs.(refθ))
            # the fit ends on its bounds, where β is 1e-13: an absolute tolerance
            @test isapprox(θ, refθ; rtol = 1e-6, atol = 1e-8)
            @test θf.loglik ≈ S7["covariance"]["loglikelihood"] rtol = 1e-6
            @test θf.npairs == (9, 24) && θf.lag == 10 && θf.distances == h
        end
        # the default estimator: the solver and the tolerance of the paper code at d025421
        S = readfix_d025421("covariance.json")["pipeline"]
        refd = Float64.(S["theta"])
        θd = Blocks.fit_amount_dependence(ConditionalField(GneitingMatern; ties = :jitter, distances = h),
            ctxf(seeded(S7["seed"])), amount_data(; days, pdry = pd, z = ẑ, laws = laws_ref))
        m = θd.structure
        θ = [m.c, m.a, m.α, m.β, m.δ, m.ν]
        @info "E2E covariance fit with the defaults (d025421): largest absolute and relative differences against the codepaper" maximum(abs.(θ .- refd)) maximum(abs.(θ .- refd) ./ abs.(refd))
        @test isapprox(θ, refd; rtol = 1e-6, atol = 1e-8)
        @test θd.loglik ≈ S["loglikelihood"] rtol = 1e-8
    end

    @testset "the Gibbs sampler through a Rain block (G1, d025421)" begin
        for run in readfix_d025421("gibbs.json")["runs"]
            w = run["first"]:run["last"]
            b = Rain(occurrence = Occurrence(from = :data), amount = margins,
                copula = ConditionalField(truth; distances = h, sampler = GibbsSampler(sweeps = run["sweeps"])))
            past = w.start == 1 ? cp.past : (RR = Float64.(Y[:, w.start-1:w.start-1]),)
            out = Blocks.simulate_block_noise(b, truth_params(run["lag"]); dates = cp.dates[w], z = z[w], past,
                noise = (occurrence = Y[:, w], amount = seeded(run["seed"])), name = :RR, K)
            @test out.derived[:occurrence] == Y[:, w]
            @test isapprox(out.values.RR, fixarray(run["R"]); rtol = 1e-12)
        end
    end
end
