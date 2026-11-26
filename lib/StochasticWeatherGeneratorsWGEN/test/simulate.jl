# L2: the occurrence given the correlated normals, and the calibration of a simulated ensemble.

# a fitted WGEN assembled from monthly tables `P` (1×D×H×12) and matrices `Ω`, as the engine would store it
function manual_wgen(P, Ω; order = round(Int, log2(size(P, 3))), spec = WGEN(order = order, counting = :legacy))
    wd = rr_data()
    D = size(P, 2)
    cop = B.GaussianDependenceParams(:month, Ω)
    occ = B.OccurrenceParams(nothing, P, quantile.(Normal(), P), cop, fill(0.4, D), false, false, true, 0.0, 0, 0)
    θ = B.RainParams(occ, nothing, nothing, nothing, nothing, 0.0, 0, 0)
    fb = B.FittedBlock(B.product(spec).blocks.RR, θ, nothing, 0, 0)
    R, _ = B.fit_regimes(B.NoRegimes(), wd, (;), nothing)
    params = B.ProductParams(R, (RR = fb,), [:RR], order, nothing)
    return SWGC.FittedGenerator(spec, params, SWGC.FitInfo(wd; loglikelihood = nothing, dof = nothing, nobs = 0, history = (;)))
end

# the occurrences of `U` thresholded at the monthly tables, the slow way (state updated day by day, oldest day first)
function threshold_naive(U, P, dts, past)
    D, p = size(past)
    states = [Int.(past[j, :]) for j in 1:D]
    X = zeros(D, length(dts))
    for (n, d) in enumerate(dts), j in 1:D
        s = states[j]
        h = 1 + sum(s[i] << (i - 1) for i in 1:p)
        X[j, n] = U[j, n] <= quantile(Normal(), P[1, j, h, month(d)])
        states[j] = [s[2:end]; Int(X[j, n])]
    end
    return X
end

@testset "L2: occurrence given U" begin
    wd = rr_data()
    pw = readfix("sim_pathwise.json")["wgen"]
    P, Ωs = legacy_tables(2)                     # order 4
    @test Ωs[1] ≈ Float64[pw["Omega"][i][j] for i in 1:3, j in 1:3] atol = 1e-15
    U = Float64[pw["U"][j][n] for j in 1:3, n in 1:31]
    X = Float64[pw["X"][j][n] for j in 1:3, n in 1:31]
    Ypast = Float64[pw["Y_past"][j][k] for j in 1:3, k in 1:4]
    pdates = Date(2006, 12, 28):Day(1):Date(2006, 12, 31)
    past = WeatherData((RR = Ypast,), pdates; stations = SWGC.stations(wd))
    g = manual_wgen(P, Ωs)
    @test SWGC.simulated_variables(g) == [:RO]
    dts = Date(2007, 1, 1):Day(1):Date(2007, 1, 31)

    @testset "the legacy sampler, exactly" begin
        sim = B.simulate_noise(g, dts; past, noise = (RR = (occurrence = U,),))
        @test sim.values.RO == X
        @test sim.regimes === nothing
        @test Set(sim.values.RO) ⊆ Set([0.0, 1.0])
    end

    @testset "a year of days crosses the months" begin
        rng = Xoshiro(3)
        days = Date(2007, 1, 1):Day(1):Date(2007, 12, 31)
        Uy = randn(rng, 3, length(days))
        sim = B.simulate_noise(g, days; past, noise = (RR = (occurrence = Uy,),))
        @test sim.values.RO == threshold_naive(Uy, P, days, Int.(Ypast))
        # 29 February
        leap = Date(2008, 2, 20):Day(1):Date(2008, 3, 10)
        Ul = randn(rng, 3, length(leap))
        sim = B.simulate_noise(g, leap; past, noise = (RR = (occurrence = Ul,),))
        @test sim.values.RO == threshold_naive(Ul, P, leap, Int.(Ypast))
    end

    @testset "no noise given: the draws come from the copula, and the seed fixes them" begin
        a = B.simulate_noise(g, dts; past)
        b = B.simulate_noise(g, dts; past)
        @test a.values.RO == b.values.RO
        @test Set(a.values.RO) ⊆ Set([0.0, 1.0]) && size(a.values.RO) == (3, 31)
    end

    @testset "without past the lags are dry" begin
        sim = B.simulate_noise(g, dts; noise = (RR = (occurrence = U,),))
        @test sim.values.RO == threshold_naive(U, P, dts, zeros(Int, 3, 4))
    end
end

@testset "the simulated ensemble reproduces the occurrence statistics" begin
    wd = rr_data()
    Y = Float64.(wd[:RR] .> 0)
    days = dates(wd)
    months = month.(days)
    paircor(M, m, i, j) = cor(M[i, months .== m], M[j, months .== m])
    for p in (1, 2)
        g = fit(wd, WGEN(order = p); seed = 11, verbose = false)
        sims = simulate(g, days; nsim = 200, seed = 5)
        S = sims[:RO]                              # D × N × members
        @test size(S) == (3, length(days), 200)
        @test Set(S) ⊆ Set([0.0, 1.0])
        freq_obs = [mean(Y[:, months .== m]) for m in 1:12]
        freq_sim = [mean(S[:, months .== m, :]) for m in 1:12]
        @test maximum(abs.(freq_obs .- freq_sim)) < 0.05
        worst = 0.0
        for m in 1:12, (i, j) in ((1, 2), (1, 3), (2, 3))
            obs = paircor(Y, m, i, j)
            sim = mean(cor(S[i, months .== m, k], S[j, months .== m, k]) for k in 1:200)
            worst = max(worst, abs(obs - sim))
        end
        @test worst < 0.1
    end
end
