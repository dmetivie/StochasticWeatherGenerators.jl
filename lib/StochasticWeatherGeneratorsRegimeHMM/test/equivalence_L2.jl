# L2: the pathwise simulation of RegimeHMM against the legacy samplers, given the legacy noise.

# the fitted generator with the coefficients of the legacy fits in place of the fitted ones (TX, TN, QQ, ETPP)
function fixture_generator()
    g = fixture_fit()
    p = SWGC.params(g)
    θ = (TX = fixture_ar1_params(1), TN = fixture_difference_params(), QQ = fixture_ar1_params(2; clip = 0.0),
        ETPP = fixture_ar1_params(3; clip = 0.0))
    # the fitted copulas stay: given the legacy noise they are not used, in an ensemble they couple the stations
    withcopula(θ::B.AR1Params, old) = B.AR1Params(θ.models, θ.μ, θ.ρ, θ.σ, θ.init, old.dependence, θ.clip, θ.loglik, θ.nobs, θ.dof)
    withcopula(θ, old) = θ
    blocks = map(keys(p.blocks)) do v
        fb = p.blocks[v]
        haskey(θ, v) ? B.FittedBlock(fb.spec, withcopula(θ[v], fb.θ), fb.loglik, fb.dof, fb.nobs) : fb
    end
    params = B.ProductParams(p.regimes, NamedTuple{keys(p.blocks)}(blocks), p.order, p.maxmemory, p.training)
    return SWGC.FittedGenerator(SWGC.spec(g), params, SWGC.fitinfo(g))
end

@testset "L2: RegimeHMM against the legacy samplers" begin
    sim = fixture_sim()
    ref = readfix("sim_pathwise.json")
    g = fixture_generator()
    dts = sim.dates[2:end]
    z = sim.z[2:end]
    L = length(dts)
    first_day = sim.dates[1]
    # the state on the first legacy day, as a table
    past = (DATE = fill(first_day, 3), STAID = collect(1:3), RR = zeros(3), TX = sim.col(:TX)[:, 1],
        TN = sim.col(:TN)[:, 1], QQ = sim.col(:QQ)[:, 1], ETPP = sim.col(:ETPP)[:, 1])
    @test past.TX == Float64.(ref["y1"]["TX"]) && past.QQ == Float64.(ref["y1"]["QQ"]) && past.ETPP == Float64.(ref["y1"]["ETPP"])
    noise = (TX = sim.col(:eps_TX)[:, 2:end], TN = sim.col(:eta_TN)[:, 2:end], QQ = sim.col(:eps_QQ)[:, 2:end],
        ETPP = sim.col(:eps_ETPP)[:, 2:end])

    out = B.simulate_noise(g, dts; past, given = (regime = z,), noise)
    @test out.regimes == z
    @test keys(out.values) == (:RR, :TX, :TN, :QQ, :ETPP)

    @testset "TX, QQ and ETPP" begin
        @test isapprox(out.values.TX, sim.col(:TX)[:, 2:end]; rtol = 1e-12)
        # QQ and ETPP are clipped at zero, the recursion is not
        @test isapprox(out.values.QQ, max.(sim.col(:QQ)[:, 2:end], 0.0); rtol = 1e-12)
        @test isapprox(out.values.ETPP, max.(sim.col(:ETPP)[:, 2:end], 0.0); rtol = 1e-12)
        @test all(>=(0), out.values.QQ) && all(>=(0), out.values.ETPP)
    end

    @testset "TN" begin
        @test isapprox(out.values.TN, sim.col(:TN)[:, 2:end]; rtol = 1e-10)
        DT = out.values.TX .- out.values.TN
        @test isapprox(DT, sim.col(:DT)[:, 2:end]; rtol = 1e-10)
        @test all(out.values.TN .< out.values.TX)
    end

    @testset "rain is drawn when it has no noise" begin
        @test size(out.values.RR) == (3, L) && all(>=(0), out.values.RR) && any(>(0), out.values.RR)
        out2 = B.simulate_noise(g, dts; past, given = (regime = z,), noise)
        @test out2.values.RR == out.values.RR
        # the other variables do not depend on the rain
        @test out2.values.TX == out.values.TX
    end

    @testset "conditioning" begin
        # a different regime path changes the AR(1) coefficients, so the outputs
        z2 = [k == 1 ? 2 : 1 for k in z]
        out3 = B.simulate_noise(g, dts; past, given = (regime = z2,), noise)
        @test out3.regimes == z2 && out3.values.TX != out.values.TX
        # a regime path outside 1:K, of the wrong length, and a variable without the regimes
        @test_throws ArgumentError simulate(g, dts; past, given = (regime = fill(3, L),), nsim = 1)
        @test_throws DimensionMismatch simulate(g, dts; past, given = (regime = z[1:10],), nsim = 1)
        @test_throws ArgumentError simulate(g, dts; past, given = (TX = out.values.TX,), nsim = 1)
        # a child without its parent
        err = try simulate(g, dts; past, given = (regime = z, TN = out.values.TN), nsim = 1) catch e e end
        @test err isa ArgumentError && occursin("TX", err.msg)
        # a given parent is copied, and its child follows it
        s = simulate(g, dts; past, given = (regime = z, TX = out.values.TX), nsim = 2, seed = 1)
        @test s[:TX][:, :, 1] == out.values.TX && s[:TX][:, :, 2] == out.values.TX && s[:regime][:, 1] == z
        @test all(s[:TN] .< s[:TX]) && s[:TN][:, :, 1] != s[:TN][:, :, 2]
    end
end
