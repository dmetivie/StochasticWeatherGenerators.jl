# The latent field: the vector autoregression on the factors of the visited (label, node) cells.

# a CovarianceFit with the constant structure θ[k] for label k
function constant_covariance(θs)
    p = count(n -> startswith(String(n), "c_"), keys(first(θs)))
    lower, upper, _ = MST.covariance_settings(PairwiseCensored(), p)
    spec = MST.covariance_spec(0, lower, upper)
    β = reduce(hcat, [MST._constant_β(spec, θ) for θ in θs])
    return MST.CovarianceFit(0, lower, upper, β, zeros(length(θs)), (0, 0), Any[nothing for _ in θs])
end

# the empirical covariance of the columns n and n - u of Z
lagcov(Z, u) = (N = size(Z, 2); Z[:, u+1:N] * transpose(Z[:, 1:N-u]) / (N - u))

@testset "latent field" begin
    θ1 = merge(ST.default_start(MultivariateGneitingMatern, 2),
        (a₁ = 3.0, α₁ = 0.7, a₂ = 2.0, α₂ = 0.5, β = 0.6, d₁ = 3.0, ε₁ = 0.6, d₂ = 2.0, ε₂ = 0.5, δ = 0.5, g₁ = 2.0,
         λ₁ = 0.6, g₂ = 2.0, λ₂ = 0.5, μ = 0.5, c_1 = 20.0, c_2 = 30.0, ν_1 = 1.0, ν_2 = 1.5, A_1 = 0.4, A_2 = 0.3,
         B_1 = 0.3, B_2 = 0.2, C_1 = 0.5, C_2 = 0.4, w_1 = 0.3, w_2 = 0.4, π¹_1_2 = 0.6, π²_1_2 = 0.3))
    θ2 = merge(θ1, (c_1 = 5.0, c_2 = 8.0, a₁ = 0.5, d₁ = 0.5, g₁ = 0.5, w_1 = 0.1, w_2 = 0.1))
    h = [0.0 10.0 25.0; 10.0 0.0 15.0; 25.0 15.0 0.0]
    cov = constant_covariance([θ1, θ2])
    dts = days_of(2000:2001)
    lab1 = MST.labels(nothing, dts)
    R1 = MST.fitted_regimes(Window(30), lab1)
    C = ST.lag_covariances(MultivariateGneitingMatern(θ1), h, 3)

    @testset "the stationary autocovariances of order M" begin
        cov1 = constant_covariance([θ1])
        N = 60_000
        for M in (1, 2)
            F = MST.latent_factors(cov1, R1, h, M, 12)
            @test length(F.factors) == 1 && F.cell == ones(Int, 1, 1)
            Z = MST.simulate_latent!(Xoshiro(M), Matrix{Float64}(undef, 6, N), F, ones(Int, N), fill(1, N))
            # the field reproduces C(0), …, C(M) up to Monte Carlo error
            for u in 0:M
                @test maximum(abs, lagcov(Z, u) - C[u+1]) < 0.05
            end
        end
        # with a long temporal memory, order 1 does not hold C(2) and order 2 does: the regression of the most recent
        # day comes first
        θ3 = merge(θ1, (α₁ = 0.2, ε₁ = 0.2, λ₁ = 0.2, a₁ = 0.3, d₁ = 0.3, g₁ = 0.3))
        C3 = ST.lag_covariances(MultivariateGneitingMatern(θ3), h, 2)
        F1, F2 = (MST.latent_factors(constant_covariance([θ3]), R1, h, M, 12) for M in 1:2)
        Z1 = MST.simulate_latent!(Xoshiro(3), Matrix{Float64}(undef, 6, N), F1, ones(Int, N), fill(1, N))
        Z2 = MST.simulate_latent!(Xoshiro(3), Matrix{Float64}(undef, 6, N), F2, ones(Int, N), fill(1, N))
        W1 = C3[2] / C3[1]
        @test maximum(abs, C3[3] - W1 * C3[2]) > 0.15
        @test maximum(abs, lagcov(Z1, 2) - W1 * C3[2]) < 0.05
        @test maximum(abs, lagcov(Z2, 2) - C3[3]) < 0.05
    end

    @testset "a switch of label" begin
        # with order 1, the day of label k after a day of label k′ has the variance C_k(0) + W_k (C_k′(0) - C_k(0)) W_kᵀ
        z = [fill(2, 30); 1; 1]
        lab = MST.labels((dts[1:32], z), dts[1:32])
        R = MST.fitted_regimes(Window(30), lab)
        F = MST.latent_factors(cov, R, h, 1, 12)
        C2 = ST.lag_covariances(MultivariateGneitingMatern(θ2), h, 1)
        W = C[2] / C[1]
        expected = C[1] + W * (C2[1] - C[1]) * transpose(W)
        reps = 20_000
        X = Matrix{Float64}(undef, 6, reps)
        Z = Matrix{Float64}(undef, 6, 32)
        rng = Xoshiro(5)
        for r in 1:reps
            MST.simulate_latent!(rng, Z, F, z, fill(10, 32))
            X[:, r] = Z[:, 31]
        end
        @test maximum(abs, X * transpose(X) / reps - expected) < 0.05
        @test maximum(abs, expected - C[1]) > 0.1
    end

    @testset "segments shorter than the order" begin
        z = repeat([1, 2], 50)
        lab = MST.labels((dts[1:100], z), dts[1:100])
        F = MST.latent_factors(cov, MST.fitted_regimes(Window(30), lab), h, 3, 12)
        Z = MST.simulate_latent!(Xoshiro(1), Matrix{Float64}(undef, 6, 100), F, z, fill(10, 100))
        @test all(isfinite, Z)
        # fewer days than the order: the days come from the stationary law of the first cell
        Zs = MST.simulate_latent!(Xoshiro(1), Matrix{Float64}(undef, 6, 2), F, [2, 1], [10, 10])
        Zr = MST.simulate_latent!(Xoshiro(1), Matrix{Float64}(undef, 6, 2), F, [2, 2], [10, 10])
        @test Zs == Zr
        @test isempty(MST.simulate_latent!(Xoshiro(1), Matrix{Float64}(undef, 6, 0), F, Int[], Int[]))
        @test_throws DimensionMismatch MST.simulate_latent!(Xoshiro(1), Matrix{Float64}(undef, 6, 3), F, [1, 1], [1, 1])
    end

    @testset "only the visited cells are built" begin
        # label 2 can neither start nor enter in June to August (period indices 153 to 244)
        lab = MST.labels((dts, repeat([1, 1, 2], 244)[1:length(dts)]), dts)
        R = MST.fitted_regimes(Window(30), lab)
        A = copy(R.A)
        A[:, 2, 152:243] .= 0
        A[:, 1, 152:243] .= 1
        clim = copy(R.clim)
        clim[2, 153:244] .= 0
        clim[1, 153:244] .= 1
        R2 = Blocks.FittedRegimes(R.source, nothing, 2, A, R.path, R.pathdates, R.fullpath, R.fulldates, clim, R.freq,
            R.loglikelihood, R.dof, nothing, false)
        reach = MST.visited_labels(R2)
        @test !any(reach[2, 153:244]) && reach[2, 152] && reach[2, 245] && all(reach[1, :])
        covs = MST.CovarianceFit(FOUR, cov.lower, cov.upper, repeat(cov.β; inner = (4, 1)), zeros(2), (0, 0), Any[nothing, nothing])
        F = MST.latent_factors(covs, R2, h, 1, 12)
        @test F.nodes == [1, 61, 153, 245] && F.cell[2, 3] == 0 && count(>(0), F.cell) == 7 == length(F.factors)
        @test MST.factor_bytes(F) == 7 * (6 * 6 * 8 + 6 * 6 * 8 + 6 * 0 * 8 + 6 * 6 * 8)
        @test_throws "is never visited" MST.simulate_latent!(Xoshiro(1), zeros(6, 2), F, [1, 2], [200, 200])
        # a given path may visit it: the cell is built for that path only
        G = MST._with_cells(F, covs, h, [1, 2], [200, 200])
        @test G.cell[2, 3] == 8 && F.cell[2, 3] == 0 && length(F.factors) == 7
        @test MST._with_cells(F, covs, h, [1, 1], [200, 200]) === F
        # smooth seasons: nodes evenly spaced, each period index takes its nearest
        τ, node = MST._nodes(1, 12)
        @test τ == [16, 46, 77, 107, 138, 168, 199, 229, 260, 290, 321, 351]
        @test node[1] == 1 && node[31] == 1 && node[32] == 2 && node[366] == 12
        @test MST._nodes(1, 400)[1] == 1:366
    end
end
