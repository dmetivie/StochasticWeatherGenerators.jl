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

    @testset "the transport map" begin
        rng = Xoshiro(11)
        for n in (1, 3, 6)
            B1, B2 = randn(rng, n, n), randn(rng, n, n)
            Γo, Γn = B1 * B1' + 0.1I, B2 * B2' + 0.1I
            A = MST.transport_map(Γo, Γn)
            @test A == A' && A * Γo * A ≈ Γn && isposdef(Symmetric(A))
            @test MST.transport_map(Γo, Γo) ≈ I(n)
            # of the maps from N(0, Γo) to N(0, Γn), it moves the state least: E‖AS - S‖² below that of the Cholesky map
            Lo, Ln = cholesky(Γo).L, cholesky(Γn).L
            Ac = Ln / Lo
            @test Ac * Γo * Ac' ≈ Γn
            moved(M) = tr((M - I) * Γo * (M - I)')
            @test moved(A) <= moved(Ac) + 1e-10
        end
        # a singular Γ_old: its eigenvalues are floored at 1e-10 times the largest, and the map moves that law exactly
        B = randn(rng, 4, 2)
        Γo, Γn = B * B', Matrix(1.0I, 4, 4) + fill(0.3, 4, 4)
        A = MST.transport_map(Γo, Γn)
        @test all(isfinite, A) && A == A'
        E = eigen(Symmetric(Γo))
        Γf = E.vectors * Diagonal(max.(E.values, 1e-10 * maximum(E.values))) * E.vectors'
        @test A * Γf * A ≈ Γn rtol = 1e-4
        # a singular Γ_new is reached exactly, by a positive semidefinite map
        A2 = MST.transport_map(Γn, Γo)
        @test A2 * Γn * A2 ≈ Γo atol = 1e-10
        @test minimum(eigvals(Symmetric(A2))) > -1e-8
        @test_throws DimensionMismatch MST.transport_map(Γn, Γn[1:3, 1:3])
    end

    @testset "a switch of label: the stationary law of the new cell" begin
        # 30 days of label 2, then label 1: the first day of label 1 has the covariance C_1(0), where the carry-over of
        # the paper gave C_1(0) + W (C_2(0) - C_1(0)) Wᵀ with M = 1; the lags of the new run are those of label 1
        z = [fill(2, 30); fill(1, 4)]
        tt = fill(10, 34)
        lab = MST.labels((dts[1:34], z), dts[1:34])
        R = MST.fitted_regimes(Window(30), lab)
        C2 = ST.lag_covariances(MultivariateGneitingMatern(θ2), h, 1)
        W = C[2] / C[1]
        @test maximum(abs, W * (C2[1] - C[1]) * transpose(W)) > 0.1
        reps = 20_000
        for M in (1, 2)
            F = MST._with_cells(MST.latent_factors(cov, R, h, M, 12), cov, h, z, tt)
            @test (F.cell[2, 1], F.cell[1, 1]) in keys(F.maps)
            X = [Matrix{Float64}(undef, 6, reps) for _ in 0:M]
            Z = Matrix{Float64}(undef, 6, 34)
            rng = Xoshiro(5 + M)
            for r in 1:reps
                MST.simulate_latent!(rng, Z, F, z, tt)
                for u in 0:M
                    X[u+1][:, r] = Z[:, 31+u]
                end
            end
            @test maximum(abs, X[1] * transpose(X[1]) / reps - C[1]) < 0.05
            for u in 1:M
                @test maximum(abs, X[u+1] * transpose(X[1]) / reps - C[u+1]) < 0.05
            end
        end
        # switch = :carryover keeps the state, builds no map, and gives the first day of label 1 the paper's covariance
        F = MST._with_cells(MST.latent_factors(cov, R, h, 1, 12; switch = :carryover), cov, h, z, tt)
        @test isempty(F.maps) && F.switch === :carryover && occursin("carry-over", repr(F))
        X = Matrix{Float64}(undef, 6, reps)
        Z = Matrix{Float64}(undef, 6, 34)
        rng = Xoshiro(9)
        for r in 1:reps
            MST.simulate_latent!(rng, Z, F, z, tt)
            X[:, r] = Z[:, 31]
        end
        @test maximum(abs, X * transpose(X) / reps - (C[1] + W * (C2[1] - C[1]) * transpose(W))) < 0.05
        @test_throws "switch must be :transport or :carryover" MST.latent_factors(cov, R, h, 1, 12; switch = :keep)
    end

    @testset "a covariance singular in floating point" begin
        # two sites at one place make C(0) singular; with switches of label every few days, the field stays standard
        # Gaussian and the two sites move together
        hs = [0.0 0.0 15.0; 0.0 0.0 15.0; 15.0 15.0 0.0]
        lab = MST.labels((dts[1:34], [fill(2, 30); fill(1, 4)]), dts[1:34])
        R = MST.fitted_regimes(Window(30), lab)
        z = repeat([fill(1, 7); fill(2, 5)], 2000)
        tt = fill(10, length(z))
        @test rank(ST.lag_covariances(MultivariateGneitingMatern(θ1), hs, 0)[1]) == 4
        for M in (1, 2)
            F = MST._with_cells(MST.latent_factors(cov, R, hs, M, 12), cov, hs, z, tt)
            Z = MST.simulate_latent!(Xoshiro(M), Matrix{Float64}(undef, 6, length(z)), F, z, tt)
            @test all(isfinite, Z) && maximum(abs, Z) < 6
            @test maximum(abs, diag(lagcov(Z, 0)) .- 1) < 0.05
            @test maximum(abs, Z[1, :] - Z[2, :]) < 1e-3 && maximum(abs, Z[4, :] - Z[5, :]) < 1e-3
        end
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
        # the state goes from one call to the next, also within the first `order` days: the days drawn in pieces are
        # those drawn at once, and a piece beyond the labels is an error
        st = MST._LatentState(6, 3)
        Zp = Matrix{Float64}(undef, 6, 100)
        rng = Xoshiro(1)
        for r in (1:1, 2:3, 4:4, 5:61, 62:100)
            MST._latent_days!(rng, view(Zp, :, r), F, z, fill(10, 100), st)
        end
        @test Zp == Z
        @test_throws "days 101 to 101 asked for 100 labels" MST._latent_days!(rng, zeros(6, 1), F, z, fill(10, 100), st)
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
        # the changes of cell: of label within a season, and of season at its first day (label 2 never follows itself in
        # this path); a season level does not change the covariance here, so the maps between the seasons of one label
        # are empty (the identity)
        @test length(F.maps) == 16 && count(isempty, values(F.maps)) == 4
        @test (F.cell[2, 2], F.cell[1, 3]) in keys(F.maps) && (F.cell[1, 3], F.cell[2, 4]) in keys(F.maps)
        @test all(size(A) == (6, 6) || isempty(A) for A in values(F.maps))
        @test MST.factor_bytes(F) == 7 * (6 * 6 * 8 + 6 * 6 * 8 + 6 * 0 * 8 + 6 * 6 * 8) + 12 * 6 * 6 * 8
        @test_throws "is never visited" MST.simulate_latent!(Xoshiro(1), zeros(6, 2), F, [1, 2], [200, 200])
        # a given path may visit it: the cell is built for that path only
        G = MST._with_cells(F, covs, h, [1, 2], [200, 200])
        @test G.cell[2, 3] == 8 && F.cell[2, 3] == 0 && length(F.factors) == 7
        @test haskey(G.maps, (F.cell[1, 3], 8)) && !haskey(F.maps, (F.cell[1, 3], 8)) && length(F.maps) == 16
        @test MST._with_cells(F, covs, h, [1, 1], [200, 200]) === F
        # a change of cell that F lacks is an error of simulate_latent!; the generator builds it for the path
        H = MST.LatentFactors(F.order, F.nodes, F.node, F.cell, F.factors, Dict{Tuple{Int,Int},Matrix{Float64}}())
        @test_throws "has no transport map" MST.simulate_latent!(Xoshiro(1), zeros(6, 3), H, [1, 2, 1], [10, 10, 10])
        Hp = MST._with_cells(H, covs, h, [1, 2, 1], [10, 10, 10])
        @test Hp.maps == Dict(p => F.maps[p] for p in ((F.cell[1, 1], F.cell[2, 1]), (F.cell[2, 1], F.cell[1, 1])))
        @test MST.simulate_latent!(Xoshiro(1), zeros(6, 3), Hp, [1, 2, 1], [10, 10, 10]) ==
              MST.simulate_latent!(Xoshiro(1), zeros(6, 3), F, [1, 2, 1], [10, 10, 10])
        # smooth seasons: nodes evenly spaced, each period index takes its nearest
        τ, node = MST._nodes(1, 12)
        @test τ == [16, 46, 77, 107, 138, 168, 199, 229, 260, 290, 321, 351]
        @test node[1] == 1 && node[31] == 1 && node[32] == 2 && node[366] == 12
        @test MST._nodes(1, 400)[1] == 1:366
        # a NamedTuple of indicator seasons: the nodes are its common levels, exact on every day; one smooth part is smooth
        lev = [Blocks.season_of_index(FOUR, τ) for τ in 1:366]
        τ, node = MST._nodes((c = FOUR, w = 0), 12)
        @test τ == [1, 61, 153, 245] && node == lev
        τ, node = MST._nodes((c = FOUR, w = Monthly()), 3)
        @test length(τ) == 12 && all(Blocks.month_of_index(τ[node[t]]) == Blocks.month_of_index(t) for t in 1:366)
        @test MST._nodes((c = FOUR, w = 1), 12)[1] == MST._nodes(1, 12)[1]
    end
end
