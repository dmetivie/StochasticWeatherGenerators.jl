# The number of regimes is one integer: several K are compared by fitting each one.

@testset "comparing K" begin
    err = try Regimes(K = 2:3) catch e e end
    @test err isa ArgumentError && occursin("fitting each one", err.msg)
    @test_throws ArgumentError RegimeHMM(K = 2:6)

    # the BIC of the regimes of two fits counts the same observations
    wd = fixture_data().wd
    alg = TwoStage(regimes = BaumWelch(maxiter = 30))
    g2, g3 = (fit(RegimeHMM(K = K, RR = Rain(amount = nothing, dependence = nothing), others = :ignore), wd, alg;
        solver = LBFGS(), seed = 1, verbose = false) for K in (2, 3))
    @test SWGC.nobs(g2; by = :regimes) == SWGC.nobs(g3; by = :regimes) == length(dates(wd)) - 1
    @test SWGC.dof(g3; by = :regimes) > SWGC.dof(g2; by = :regimes)
    for g in (g2, g3)
        @test SWGC.bic(g; by = :regimes) ≈ -2 * SWGC.loglikelihood(g; by = :regimes) +
                                            SWGC.dof(g; by = :regimes) * log(SWGC.nobs(g; by = :regimes))
    end
end
