# the curves of tn_curves.csv as K×T×D arrays
function fixture_tn_curves()
    f = CSV.File(joinpath(FIX, "tn_curves.csv"))
    α, θ, ρ = (zeros(2, 366, 3) for _ in 1:3)
    for r in f
        α[r.k, r.t, r.STAID], θ[r.k, r.t, r.STAID], ρ[r.k, r.t, r.STAID] = r.alpha, r.theta, r.rho_TX_DT
    end
    return α, θ, ρ
end

# DifferenceParams built from the coefficients of tn.json and cor_txtn.json
function fixture_difference_params()
    tn, cr = readfix("tn.json"), readfix("cor_txtn.json")
    models = Any[]
    u = zeros(3, 2, 3)
    for s in 1:3
        m = B._distribution_model(Gamma, 366, 2, 1)
        c = SPSM.coef(m)
        for k in 1:2
            c.α[:, k] .= Float64.(tn["alpha"][s][k])
            c.θ[:, k] .= Float64.(tn["theta"][s][k])
            u[:, k, s] = Float64.(cr["u"][s][k])
        end
        push!(models, m)
    end
    shape, scale, ρ = (zeros(2, 366, 3) for _ in 1:3)
    for s in 1:3
        shape[:, :, s], scale[:, :, s] = B._curve_kt(models[s], :α, 2), B._curve_kt(models[s], :θ, 2)
        for k in 1:2
            ρ[k, :, s] = [B._rho_t(t / 366, u[:, k, s]) for t in 1:366]
        end
    end
    return B.DifferenceParams(models, shape, scale, u, ρ, 0.0, 0, 0)
end

@testset "Difference fit against the legacy fixtures (L1)" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    N = length(z)
    TX = Float64.(wd[:TX])
    mkctx(wd, z, K; kw...) = B.FitContext(wd; name = :TN, z, K, solver = LBFGS(),
        parents = (TX = (values = Float64.(wd[:TX]), innovations = nothing),), kw...)
    ctx = mkctx(wd, z, 2)
    θ = B.fit_block(Difference(:TX), ctx)
    tn, cr = readfix("tn.json"), readfix("cor_txtn.json")
    @test θ isa B.DifferenceParams && size(θ.u) == (3, 2, 3) && θ.nobs == 3 * N && θ.dof == 3 * 12

    @testset "Gamma marginals" begin
        for s in 1:3, k in 1:2
            c = SPSM.coef(θ.marginals[s])
            @test isapprox(c.α[:, k], Float64.(tn["alpha"][s][k]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.θ[:, k], Float64.(tn["theta"][s][k]); rtol = 1e-4, atol = 1e-6)
        end
        α, scale, ρ = fixture_tn_curves()
        @test isapprox(θ.shape, α; rtol = 1e-4) && isapprox(θ.scale, scale; rtol = 1e-4)
        @test isfinite(θ.loglik) && θ.loglik < 0
        Δ = TX .- Float64.(wd[:TN])
        n2t = ctx.n2t
        @test θ.loglik ≈ sum(logpdf(Gamma(θ.shape[z[n], n2t[n], s], θ.scale[z[n], n2t[n], s]), Δ[s, n]) for s in 1:3, n in 1:N)
        fb = B.FittedBlock(Difference(:TX), θ, 0.0, 0, 0)
        @test B._marginal(fb, 2, 1, 50) == Gamma(θ.shape[1, 50, 2], θ.scale[1, 50, 2])
    end

    @testset "coupling with the parent" begin
        for s in 1:3, k in 1:2
            @test isapprox(θ.u[:, k, s], Float64.(cr["u"][s][k]); rtol = 1e-4, atol = 1e-5)
        end
        _, _, ρ = fixture_tn_curves()
        @test isapprox(θ.ρ, ρ; rtol = 1e-4, atol = 1e-5)
        @test all(r -> -1 < r < 1, θ.ρ)
    end

    @testset "the coupling degree and the season" begin
        θ2 = B.fit_block(Difference(:TX; coupling_season = 2, season = (α = 1, θ = 2)), ctx)
        @test size(θ2.u) == (5, 2, 3) && θ2.dof == 3 * 2 * (3 + 5)
        @test all(r -> -1 < r < 1, θ2.ρ)
    end

    @testset "TN above TX is refused (D25)" begin
        TN = Float64.(wd[:TN])
        TN[2, 100] = TX[2, 100] + 1
        TN[3, 200] = TX[3, 200]
        TN[1, 300] = TX[1, 300] + 0.5
        TN[1, 301] = TX[1, 301] + 0.5
        bad = WeatherData((TX = TX, TN = TN), dates(wd); stations = stations(wd))
        err = try B.fit_block(Difference(:TX), mkctx(bad, z, 2)); nothing catch e; e end
        @test err isa ArgumentError && occursin("4 value(s)", err.msg)
        d = dates(wd)
        @test occursin("station 2, $(d[100])", err.msg) && occursin("station 3, $(d[200])", err.msg) && occursin("station 1, $(d[300])", err.msg)
        @test !occursin("$(d[301])", err.msg) && occursin("window", err.msg)
        @test_throws ArgumentError B.fit_block(Difference(:TX), B.FitContext(wd; name = :TN, z, K = 2, solver = LBFGS()))
        @test_throws ArgumentError B.fit_block(Difference(:TX), B.FitContext(wd; name = :TN, z, K = 2, solver = LBFGS(),
            parents = (TX = (values = nothing, innovations = nothing),)))
    end

    @testset "a regime that is never visited (D10)" begin
        z3 = [k == 2 ? 3 : 1 for k in z]
        θ3 = @test_logs (:warn, r"regime\(s\) 2 have fewer than 2 days") match_mode = :any B.fit_block(Difference(:TX), mkctx(wd, z3, 3))
        θp = B.fit_block(Difference(:TX), mkctx(wd, ones(Int, N), 1))
        @test isapprox(θ3.shape[2, :, :], θp.shape[1, :, :]; rtol = 1e-6) && isapprox(θ3.scale[2, :, :], θp.scale[1, :, :]; rtol = 1e-6)
        @test size(θ3.u) == (3, 3, 3) && all(isfinite, θ3.u) && all(isfinite, θ3.ρ)
        # the regimes of the data are used in order: regime 3 is the old regime 2
        @test isapprox(θ3.shape[3, :, :], θ.shape[2, :, :]; rtol = 1e-3)
    end
end

@testset "Difference sampler against the legacy pathwise simulation (L2)" begin
    sim = fixture_sim()
    θ = fixture_difference_params()
    α, scale, ρ = fixture_tn_curves()
    @test isapprox(θ.shape, α; rtol = 1e-12) && isapprox(θ.scale, scale; rtol = 1e-12) && isapprox(θ.ρ, ρ; rtol = 1e-12)
    TX, ε, η, DT, TN = sim.col(:TX), sim.col(:eps_TX), sim.col(:eta_TN), sim.col(:DT), sim.col(:TN)
    dts = sim.dates[2:end]
    parent = B.BlockOutput((TX = TX[:, 2:end],); innovations = ε[:, 2:end])
    out = B.simulate_block_noise(Difference(:TX), θ; dates = dts, z = sim.z[2:end], parents = (TX = parent,),
        noise = η[:, 2:end], name = :TN)
    @test isapprox(out.derived[:difference], DT[:, 2:end]; rtol = 1e-10)
    @test isapprox(out.values.TN, TN[:, 2:end]; rtol = 1e-10)
    @test all(out.values.TN .< TX[:, 2:end])
    # a parent without innovations cannot be simulated
    noinn = B.BlockOutput((TX = TX[:, 2:end],))
    @test_throws ArgumentError B.simulate_block_noise(Difference(:TX), θ; dates = dts, z = sim.z[2:end],
        parents = (TX = noinn,), noise = η[:, 2:end], name = :TN)
    @test_throws ArgumentError B.simulate_block_noise(Difference(:TX), θ; dates = dts, z = sim.z[2:end], noise = η[:, 2:end], name = :TN)
    # without noise the draws are standard normals, station by station
    out2 = B.simulate_block_noise(Difference(:TX), θ; dates = dts[1:50], z = sim.z[2:51], parents = (TX = B.BlockOutput(
        (TX = TX[:, 2:51],); innovations = ε[:, 2:51]),), name = :TN)
    @test all(isfinite, out2.values.TN) && out2.derived[:difference] != out.derived[:difference][:, 1:50]
    k, t = sim.z[2], SWGC.period_index(SWGC.Leap366(), dts[1])
    r = θ.ρ[k, t, 1]
    v = muladd(sqrt(1 - r^2), randn(SWGC.stream(UInt64(0), 1, "TN")), r * ε[1, 2])
    @test isapprox(out2.derived[:difference][1, 1], quantile(Gamma(θ.shape[k, t, 1], θ.scale[k, t, 1]), cdf(Normal(), v)); rtol = 1e-12)
end
