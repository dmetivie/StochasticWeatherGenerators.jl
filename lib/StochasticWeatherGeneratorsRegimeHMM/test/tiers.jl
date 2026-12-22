# The three tiers of 00-plan §2 on the fixture data: a class that is customised, read, refitted and extended.

@testset "tiers" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    N = length(z)
    dts = collect(dates(wd))
    frozen = Regimes(fixture_hmm(), (DATE = dts, z = z); stations = string.(stations(wd)))

    @testset "T0: frozen regimes, default blocks" begin
        swg = fit(RegimeHMM(regimes = frozen), wd; solver = LBFGS(), seed = 1, verbose = false)
        @test keys(SWGC.spec(swg).blocks) == (:RR, :TX, :TN, :QQ, :ETPP)
        sims = simulate(swg, 2007:2007; nsim = 3, seed = 50000, past = wd[Date(2006, 12, 25):Day(1):Date(2006, 12, 31)])
        @test size(sims[:RR]) == (3, 365, 3) && all(in(1:2), sims[:regime])
        @test all(sims[:TN] .< sims[:TX]) && all(>=(0), sims[:QQ]) && all(>=(0), sims[:RR])
    end

    @testset "T1: a customised class" begin
        model = RegimeHMM(
            regimes = frozen,
            RR = Rain(occurrence = Occurrence(memory = 2), amount = Mixture(Exponential, Gamma),
                dependence = MultisiteGaussian(by = :regime)),
            TX = Temperature(season = (μ = 2, ρ = 0, σ = 1)),
            TN = Difference(:TX, Gamma; season = 1),
            QQ = Variable(Normal; dynamics = AR1(), clip = 0.0),
            ETPP = Variable(Normal; dynamics = AR1(), clip = 0.0, dependence = nothing))
        alg = TwoStage(RR = (amount = MixtureEM(maxiter = 2000), dependence = PairwiseRank()))
        swg = fit(model, wd, alg; solver = LBFGS(), seed = 1, verbose = false)
        s = SWGC.spec(swg)
        @test s isa RegimeHMM && keys(s.blocks) == (:RR, :TX, :TN, :QQ, :ETPP)
        @test s.blocks.RR.occurrence.memory == 2 && s.blocks.TX == model.blocks.TX

        # the read-outs
        @test swg[:TX] isa B.FittedBlock && length(swg[:TX].models) == 3
        c = curve(swg, :TX, :ρ; station = 1, regime = 2)
        @test c isa AbstractVector && length(c) == 366 && all(r -> -1 < r < 1, c)
        @test all(≈(first(c)), c)                                  # a constant autocorrelation (degree 0)
        @test size(curve(swg, :TX, :μ; station = 2)) == (2, 366)
        @test size(curve(swg, :RR, :p; station = 1, regime = 1)) == (366,)
        @test size(SWGC.transitions(swg)) == (2, 2, 366) && all(sum(SWGC.transitions(swg); dims = 2) .≈ 1)
        @test SWGC.correlation(swg, :RR; regime = 1) == swg[:RR].dependence.used[1]
        @test size(SWGC.correlation(swg, :TX; regime = 2)) == (3, 3)
        @test_throws ArgumentError SWGC.correlation(swg, :ETPP; regime = 1)         # no dependence
        @test_throws ArgumentError curve(swg, :TX, :θ; station = 1)
        @test SWGC.regime_model(swg) isa SPSM.SmoothARPeriodicHMM
        @test occursin("RegimeHMM(", sprint(show, MIME"text/plain"(), swg))

        # the information criteria, by block
        info = SWGC.fitinfo(swg)
        by = SWGC.bic(swg; by = :components)
        @test SWGC.bic(swg) ≈ sum(by)
        @test by isa NamedTuple && all(v -> haskey(by, v), (:RR, :TX, :TN, :QQ, :ETPP))
        @test by.TX ≈ -2 * swg[:TX].loglik + swg[:TX].dof * log(swg[:TX].nobs)
        @test SWGC.aic(swg; by = :TN) ≈ -2 * swg[:TN].loglik + 2 * swg[:TN].dof

        # the fitted spec and algorithm refit to the same parameters
        a = SWGC.fitalgorithm(swg)
        @test a.blocks.RR.amount == MixtureEM(maxiter = 2000) && a.blocks.TN == MaximumLikelihood()
        swg2 = fit(s, wd, a; solver = LBFGS(), seed = 1, verbose = false)
        @test swg2[:TX].μ == swg[:TX].μ && swg2[:RR].expmix === swg[:RR].expmix === nothing || swg2[:RR].mixtures == swg[:RR].mixtures
        @test swg2[:TN].shape == swg[:TN].shape && swg2[:QQ].dependence.estimated == swg[:QQ].dependence.estimated
        @test SWGC.fitinfo(swg2).likelihood == info.likelihood && SWGC.spec(swg2) == s

        # a station is added under the same frozen regimes: the other stations keep their parameters
        extra = WeatherData((RR = 1.1 .* Float64.(wd[:RR])[1:1, :], TX = Float64.(wd[:TX])[1:1, :] .+ 0.5,
            TN = Float64.(wd[:TN])[1:1, :] .+ 0.5, QQ = Float64.(wd[:QQ])[1:1, :] .+ 0.1, ETPP = Float64.(wd[:ETPP])[1:1, :]),
            dts; stations = [4])
        wd4 = merge(wd, extra)
        @test stations(wd4) == [1, 2, 3, 4]
        swg4 = fit(s, wd4, a; solver = LBFGS(), seed = 1, verbose = false)
        @test size(swg4[:TX].μ) == (2, 366, 4) && isapprox(swg4[:TX].μ[:, :, 1:3], swg[:TX].μ; rtol = 1e-6)
        @test isapprox(swg4[:TN].shape[:, :, 1:3], swg[:TN].shape; rtol = 1e-6)
        @test size(SWGC.correlation(swg4, :TX; regime = 1)) == (4, 4)
        @test size(swg4[:RR].occurrence.P) == (2, 4, 4, 366)
    end
end
