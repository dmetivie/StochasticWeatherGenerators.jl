@testset "gaussian_field" begin
    cp = codepaper_field()
    (; meta, Y, z, n2t, h, pdry, truth) = cp
    D, N = size(Y)
    threshold = quantile.(Normal(), pdry)
    covfix = readfix("covariance.json")
    latent = readfix("latent.json")
    X_jit = fixarray(latent["X_jit"])
    # the laws of the true margins (sampler) and of the margins fitted given the true regimes (latent field)
    laws_truth = Blocks.rain_distributions(fixmargins(meta["truth"]["margins"]), 366; a = 0.1, b = 1.0)
    laws_fit = Blocks.rain_distributions(fixmargins(readfix("margins.json")["margins"]), 366; a = 0.1, b = 1.0)

    @testset "GneitingMatern and covariance" begin
        @test truth isa ST.GneitingMatern && truth isa Blocks.AbstractStructure
        @test truth == ST.GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6)
        C0 = ST.covariance(truth, h, 0)
        @test diag(C0) == fill(truth.σ², D)
        @test issymmetric(C0) && isposdef(C0)
        @test ST.covariance(truth, 55.0, 2) == only(ST.covariance(truth, [55.0], 2))
        @test all(ST.covariance(truth, 30.0, u + 1) < ST.covariance(truth, 30.0, u) for u in 0:9)
        @test issorted(ST.covariance(truth, [10.0, 30.0, 90.0, 200.0], 1); rev = true)
        # σ² scales the covariance, and the Matérn smoothness ν = 1/2 is the exponential
        @test ST.covariance(ST.GneitingMatern(2.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6), h, 3) ≈ 2 .* ST.covariance(truth, h, 3)
        m½ = ST.GneitingMatern(1.0, 100.0, 1.0, 1.0, 0.0, 0.0, 0.5)
        @test ST.covariance(m½, 70.0, 0) ≈ exp(-70 / 100) rtol = 1e-10
    end

    @testset "regressions of a day on its past" begin
        reg = ST._regressions(truth, h, 3)
        @test length(reg) == 4 && size(reg[1][1]) == (D, 0) && reg[1][2] == Matrix(Symmetric(ST.covariance(truth, h, 0)))
        for m in 1:3
            W, Σ = reg[m+1]
            @test size(W) == (D, m * D) && size(Σ) == (D, D) && isposdef(Σ)
            # the conditional law of X_n given X_{n-1}, …, X_{n-m} from the joint covariance matrix
            joint = reduce(vcat, [reduce(hcat, [ST.covariance(truth, h, abs(i - j)) for j in 0:m]) for i in 0:m])
            Σpp, Σ0p = joint[D+1:end, D+1:end], joint[1:D, D+1:end]
            @test W ≈ Σ0p / Σpp rtol = 1e-8
            @test Σ ≈ joint[1:D, 1:D] - Σ0p / Σpp * Σ0p' rtol = 1e-8 atol = 1e-12
        end
        # the cache is what `simulate_latent_field` uses by default
        Yw, pw = Y[:, 1:25], pdry[:, 1:25]
        rng = () -> Xoshiro(5)
        @test ST.simulate_latent_field(rng(), truth, h, Yw, pw; lag = 3) ==
              ST.simulate_latent_field(rng(), truth, h, Yw, pw; lag = 3, regressions = reg)
    end

    @testset "pairwise loglikelihood matches the codepaper (C1)" begin
        maxdist = 2maximum(h) / 3
        @test maxdist ≈ covfix["maxdist"] rtol = 1e-14
        pairs_u0, pairs_u = ST._near_pairs(h, maxdist)
        @test (length(pairs_u0), length(pairs_u)) == (covfix["npairs_u0"], covfix["npairs_u"])
        @test all(p -> p[1] < p[2], pairs_u0) && all(p -> p[3] ≤ maxdist, pairs_u)
        errors = Dict{String,Float64}()
        for (name, θ) in covfix["points"]
            ℓ = ST.pairwise_loglikelihood(ST.GneitingMatern(1.0, Float64.(θ)...), X_jit, threshold, h)
            errors[name] = abs(ℓ - covfix["loglikelihood"][name]) / abs(covfix["loglikelihood"][name])
            @test ℓ ≈ covfix["loglikelihood"][name] rtol = 1e-12
        end
        @info "C1 pairwise loglikelihood: largest relative error against the codepaper" maximum(values(errors))
    end

    @testset "the sum is over fixed chunks, whatever the threads" begin
        θ = Float64.(covfix["points"]["interior1"])
        model = ST.GneitingMatern(1.0, θ...)
        ℓ = ST.pairwise_loglikelihood(model, X_jit, threshold, h)
        pairs_u0, pairs_u = ST._near_pairs(h, 2maximum(h) / 3)
        scale = 2^(1 - model.ν) / gamma(model.ν)
        params_u0 = ST._lag_pair_params(model, pairs_u0, 0, scale)
        params_u = [ST._lag_pair_params(model, pairs_u, u, scale) for u in 1:10]
        Φc = cdf.(Normal(), threshold)
        parts = [ST._pairwise_loglikelihood(params_u0, params_u, X_jit, threshold, Φc, days, 0.0)
                 for days in Iterators.partition(1:N, cld(N, 16))]
        @test length(parts) == 16
        @test sum(parts; init = 0.0) === ℓ
        # other chunkings add the same terms in another order
        for nchunks in (1, 4, 7, N, 2N)
            @test ST.pairwise_loglikelihood(model, X_jit, threshold, h; nchunks) ≈ ℓ rtol = 1e-12
        end
        # the active pairs only skip terms that are exactly zero
        active = ST._active_pair_indices(X_jit, pairs_u0, pairs_u, 10)
        @test ST._pairwise_loglikelihood_precomputed(model, X_jit, threshold, Φc, pairs_u0, pairs_u; active_indices = active) === ℓ
    end

    @testset "covariance fit matches the codepaper (C2)" begin
        days = 1:365
        start, lower, upper = (Float64.(covfix[k]) for k in ("start", "lower", "upper"))
        @test (start, lower, upper) == (ST.COV_START, ST.COV_LOWER, ST.COV_UPPER)
        fit, info = ST.fit_covariance(X_jit[:, days], threshold[:, days], h, start; lower, upper,
            maxiters = covfix["maxiters"], solver = LBFGS(), return_info = true)
        θ = [fit.c, fit.a, fit.α, fit.β, fit.δ, fit.ν]
        ref = Float64.(covfix["short"]["theta"])
        @info "C2 covariance fit (short): largest absolute and relative differences against the codepaper" maximum(abs.(θ .- ref)) maximum(abs.(θ .- ref) ./ abs.(ref))
        # the fit ends on its bounds, where β is 1e-13: an absolute tolerance
        @test isapprox(θ, ref; rtol = 1e-6, atol = 1e-8)
        @test fit.σ² == 1.0
        @test info.loglik ≈ covfix["short"]["loglikelihood"] rtol = 1e-6
        @test info.iterations > 0 && info.converged isa Bool
        @test ST.fit_covariance(X_jit[:, days], threshold[:, days], h, start; lower, upper,
            maxiters = covfix["maxiters"], solver = LBFGS()) isa ST.GneitingMatern
        if get(ENV, "SWG_LONG_TESTS", "false") == "true"
            full = ST.fit_covariance(X_jit, threshold, h, start; lower, upper, maxiters = covfix["maxiters"], solver = LBFGS())
            @test isapprox([full.c, full.a, full.α, full.β, full.δ, full.ν], Float64.(covfix["full"]["theta"]); rtol = 1e-6, atol = 1e-8)
        end
    end

    @testset "latent field sampler matches the codepaper (X1)" begin
        for run in readfix("sampler.json")["runs"]
            w = run["first"]:run["last"]
            Random.seed!(run["seed"])
            rng = copy(Random.default_rng())
            X = ST.simulate_latent_field(rng, truth, h, Y[:, w], pdry[:, w]; lag = run["lag"])
            Xref = fixarray(run["X"])
            @info "X1 sampler: largest absolute difference against the codepaper" run["name"] maximum(abs.(X .- Xref))
            @test isapprox(X, Xref; rtol = 1e-12, atol = 1e-12)
            R = ST.rain_amounts(X, Y[:, w], z[w], n2t[w], pdry[:, w], laws_truth)
            @test isapprox(R, fixarray(run["R"]); rtol = 1e-12)
            @test findall(n -> !any(Y[:, w][:, n]), eachindex(w)) == run["all_dry"]
            @test findall(n -> all(Y[:, w][:, n]), eachindex(w)) == run["all_wet"]
            # the wet sites are above their threshold, the dry ones below
            @test all(X[Y[:, w]] .≥ threshold[:, w][Y[:, w]]) && all(X[.!Y[:, w]] .≤ threshold[:, w][.!Y[:, w]])
            @test all(R[.!Y[:, w]] .== 0) && all(R[Y[:, w]] .> 0)
        end
        # the second window holds 29 February 2004, period 60 of the 366-day year
        @test any(r -> 60 in n2t[r["first"]:r["last"]], readfix("sampler.json")["runs"])
    end

    @testset "latent field of the amounts (L1)" begin
        # the rebuild from the jittered amounts and the fitted margins
        X = ST.latent_field(fixarray(latent["R_latent"]), Y, z, n2t, pdry, laws_fit)
        Xref = fixarray(latent["X_jit"])
        @test isnan.(X) == .!Y && isnan.(Xref) == .!Y
        @info "L1 latent_field: largest relative difference against the codepaper" maximum(abs.(X[Y] .- Xref[Y]) ./ abs.(Xref[Y]))
        @test isapprox(X, Xref; rtol = 1e-12, nans = true)
        # from the raw (rounded) amounts
        Xraw = ST.latent_field(cp.R, Y, z, n2t, pdry, laws_fit)
        @test isapprox(Xraw, fixarray(latent["X_raw"]); rtol = 1e-12, nans = true)
        # rain_amounts inverts it where the level is not clamped
        w = 1:40
        Xs = ST.simulate_latent_field(Xoshiro(3), truth, h, Y[:, w], pdry[:, w]; lag = 5)
        Rs = ST.rain_amounts(Xs, Y[:, w], z[w], n2t[w], pdry[:, w], laws_truth)
        back = ST.latent_field(Rs, Y[:, w], z[w], n2t[w], pdry[:, w], laws_truth)
        level = [Y[s, n] ? (cdf(Normal(), Xs[s, n]) - pdry[s, n]) / (1 - pdry[s, n]) : NaN for s in 1:D, n in w]
        inside = Y[:, w] .&& (1e-6 .< level .< 1 - 1e-6)
        @test count(inside) > 20 && isapprox(back[inside], Xs[inside]; rtol = 1e-7)
    end
end
