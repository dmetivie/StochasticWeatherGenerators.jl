@testset "rain" begin
    @testset "Occurrence" begin
        o = Occurrence()
        @test o.memory == 1 && o.season == 1 && o.from === :regimes && o.copula === nothing
        @test o.counting === :calendar && o.additional_loss === nothing
        @test Occurrence(memory = 4, season = 2, from = :data).memory == 4
        @test Occurrence(season = Monthly()).season isa Monthly
        @test Occurrence(memory = Int8(2)).memory === 2
        @test B.memory(Occurrence(memory = 3)) == 3

        @test_throws ArgumentError Occurrence(memory = -1)
        @test_throws ArgumentError Occurrence(memory = 1.5)
        @test_throws ArgumentError Occurrence(memory = true)
        @test_throws ArgumentError Occurrence(season = -1)
        @test_throws ArgumentError Occurrence(from = :hmm)
        @test_throws ArgumentError Occurrence(counting = :both)
        @test_throws ArgumentError Occurrence(copula = :gaussian)

        mm = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 100))
        @test Occurrence(season = Monthly(), copula = mm).copula === mm
        # the copula only exists for Monthly() tables, by month, estimated by MomentMatching (D22)
        @test_throws ArgumentError Occurrence(copula = mm)
        @test_throws ArgumentError Occurrence(season = Monthly(), copula = MultisiteGaussian(by = :month))
        @test_throws ArgumentError Occurrence(season = Monthly(), copula = MultisiteGaussian(by = :regime, estimator = MomentMatching()))
        @test_throws ArgumentError Occurrence(season = Monthly(), copula = MultisiteGaussian(by = :month, estimator = PairwiseRank()))
        @test_throws ArgumentError Occurrence(season = Monthly(), copula = MultisiteGaussian(by = :month, estimator = MomentMatching(), independent = (1,)))
        # additional_loss does not apply to Monthly() tables (D31)
        @test_throws ArgumentError Occurrence(season = Monthly(), additional_loss = identity)
        @test Occurrence(additional_loss = identity).additional_loss === identity
    end

    @testset "Mixture" begin
        m = Mixture(Exponential, 2)
        @test m.families == (Exponential, Exponential) && m.season == 1
        @test m.em == (maxiter = 5000, tol = 2e-4, robust = true)
        @test Mixture(Exponential, Gamma).families == (Exponential, Gamma)
        @test Mixture(Gamma, 3; season = 2).families == (Gamma, Gamma, Gamma)
        @test Mixture(Weibull, LogNormal; em = (maxiter = 10,)).em == (maxiter = 10, tol = 2e-4, robust = true)
        @test Mixture(Exponential, 2; additional_loss = identity).additional_loss === identity

        # a mixture has at least two components: one cannot be fitted
        @test_throws ArgumentError Mixture(Exponential, 0)
        @test_throws ArgumentError Mixture(Exponential, 1)
        @test_throws ArgumentError Mixture(Exponential)
        @test_throws ArgumentError Mixture()
        @test_throws ArgumentError Mixture(Normal, 2)
        @test_throws ArgumentError Mixture(Exponential, 2; season = -1)
        @test_throws ArgumentError Mixture(Exponential, 2; season = Monthly())
        @test_throws ArgumentError Mixture(Exponential, 2; season = (a = 1,))
        @test_throws ArgumentError Mixture(Exponential, 2; em = (foo = 1,))
    end

    @testset "Rain" begin
        r = Rain()
        @test r.occurrence == Occurrence() && r.amount == Mixture(Exponential, 2)
        @test r.copula == MultisiteGaussian(by = :regime, estimator = PairwiseRank(), independent = :last)
        @test r.copula.independent === :last
        @test MultisiteGaussian().independent == ()                # an explicit copula is not independent (D14)
        @test Rain(amount = nothing).amount === nothing
        @test Rain(copula = nothing).copula === nothing
        @test_throws ArgumentError Rain(occurrence = :wet)
        @test_throws ArgumentError Rain(amount = Exponential)
        @test_throws ArgumentError Rain(copula = 1)
        @test_throws ArgumentError Rain(copula = MultisiteGaussian(estimator = PearsonResiduals()))
        @test_throws ArgumentError Rain(copula = MultisiteGaussian(estimator = MomentMatching()))
        @test !B.has_additional_loss(r)
        @test B.has_additional_loss(Rain(occurrence = Occurrence(additional_loss = identity)))
        @test B.has_additional_loss(Rain(amount = Mixture(Exponential, 2; additional_loss = identity)))
    end

    @testset "amount quantile" begin
        mix = MixtureModel([Exponential(3.0), Exponential(12.0)], [0.4, 0.6])
        us = range(1e-4, 1 - 1e-4; length = 1000)
        @test B._quantile.(Ref(mix), us) ≈ quantile.(Ref(mix), us) rtol = 1e-10
        @test isfinite(B._quantile(mix, 0.0)) && isfinite(B._quantile(mix, 1.0))
        @test B._quantile(mix, 0.0) >= 0
    end

    @testset "OccurrenceParams, RainParams" begin
        θ = B.OccurrenceParams(nothing, zeros(1, 1, 2, 366), nothing, nothing, [0.3], false, false, false, -1.0, 10, 2)
        @test θ.P == zeros(1, 1, 2, 366) && θ.dof == 2
        rp = B.RainParams(θ, nothing, nothing, nothing, nothing, 0.0, 0, 0)
        @test rp.occurrence === θ
    end
end
