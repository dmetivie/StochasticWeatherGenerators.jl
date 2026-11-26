# Selection of the number of regimes by the Stage-1 BIC.

@testset "selection of K" begin
    fd = fixture_data()
    wd = fd.wd
    N = length(fd.z)
    em = (maxiter = 30, tol = 1e-3, robust = true)

    @testset "K = 2:3 on the fixture data" begin
        a = RegimeHMM(regimes = Regimes(K = 2:3, em = em), RR = Rain(), TX = Temperature(), others = :ignore)
        g = @test_logs (:info, r"K = \d selected by BIC among 2:3") match_mode = :any fit(wd, a; solver = LBFGS(),
            seed = 1, verbose = true)
        table = SWGC.fitinfo(g).history.selection
        @test length(table) == 2 && [r.K for r in table] == [2, 3]
        @test all(r -> keys(r) == (:K, :loglikelihood, :dof, :bic), table)
        @test all(r -> r.bic ≈ -2 * r.loglikelihood + r.dof * log(N - 1), table)
        Kbest = table[argmin([r.bic for r in table])].K
        @test SWGC.spec(g).regimes.K == Kbest
        @test SWGC.nregimes(g) == Kbest
        # the blocks are fitted with the selected number of regimes
        @test size(g[:RR].occurrence.P, 1) == Kbest && size(g[:TX].μ, 1) == Kbest
        @test length(g[:TX].copula.estimated) == Kbest
        @test SWGC.transitions(g) isa Array{Float64,3} && size(SWGC.transitions(g), 1) == Kbest
        # the fitted spec has one K and the same other fields
        s = SWGC.spec(g)
        @test s isa RegimeHMM && s.regimes.em == em && s.others === :ignore && keys(s.blocks) == (:RR, :TX)
        @test s.regimes == Regimes(K = Kbest, em = em)
        # it refits to the same regimes, without a selection
        g2 = fit(wd, s; solver = LBFGS(), seed = 1, verbose = false)
        @test SWGC.fitinfo(g2).history.selection === nothing
        @test SWGC.decode(g2).regime == SWGC.decode(g).regime
    end

    @testset "K as a range is the constructor's K" begin
        @test RegimeHMM(K = 2:6).regimes == Regimes(K = 2:6)
        @test RegimeHMM(K = 3:3).regimes == Regimes(K = 3:3)
    end

    @testset "a single value in a range" begin
        a = RegimeHMM(regimes = Regimes(K = 2:2, em = em), RR = Rain(amount = nothing, copula = nothing), others = :ignore)
        g = fit(wd, a; solver = LBFGS(), seed = 1, verbose = false)
        @test length(SWGC.fitinfo(g).history.selection) == 1 && SWGC.spec(g).regimes.K == 2
    end

    @testset "frozen regimes and an additional loss refuse a range" begin
        @test_throws ArgumentError RegimeHMM(K = 2:3, regimes = fixture_spec().regimes)
        loss(phi, θ, p) = 0.0
        a = RegimeHMM(regimes = Regimes(K = 2:3, em = em, additional_loss = loss), RR = Rain(), others = :ignore)
        err = try fit(wd, a; solver = LBFGS(), seed = 1, verbose = false) catch e e end
        @test err isa ArgumentError && occursin("BIC", err.msg)
    end

    @testset "learned regimes need rain" begin
        notrain = WeatherData((TX = Float64.(wd[:TX]),), dates(wd); stations = stations(wd))
        err = try fit(notrain, RegimeHMM(K = 2); solver = LBFGS(), seed = 1, verbose = false) catch e e end
        @test err isa ArgumentError && occursin("Rain", err.msg)
    end
end
