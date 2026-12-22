@testset "rain" begin
    @testset "Occurrence" begin
        o = Occurrence()
        @test o.memory == 1 && o.season == 1 && o.dependence === nothing
        @test Occurrence(memory = 4, season = 2).memory == 4
        @test Occurrence(season = Monthly()).season isa Monthly
        @test Occurrence(memory = Int8(2)).memory === 2
        @test B.memory(Occurrence(memory = 3)) == 3

        @test_throws ArgumentError Occurrence(memory = -1)
        @test_throws ArgumentError Occurrence(memory = 1.5)
        @test_throws ArgumentError Occurrence(memory = true)
        @test_throws ArgumentError Occurrence(season = -1)
        @test_throws ArgumentError Occurrence(dependence = :gaussian)

        mm = MultisiteGaussian(by = :month)
        @test Occurrence(season = Monthly(), dependence = mm).dependence === mm
        # the copula only exists for Monthly() tables, by month (D22)
        @test_throws ArgumentError Occurrence(dependence = mm)
        @test_throws ArgumentError Occurrence(season = Monthly(), dependence = MultisiteGaussian(by = :regime))
        @test_throws ArgumentError Occurrence(season = Monthly(), dependence = MultisiteGaussian(by = :month, independent = (1,)))
    end

    @testset "OccurrenceFit" begin
        e = OccurrenceFit()
        @test e.from === :regimes && e.counting === :calendar && e.additional_loss === nothing && e.dependence === nothing
        @test OccurrenceFit(from = :data).from === :data
        @test OccurrenceFit(additional_loss = identity).additional_loss === identity
        @test_throws ArgumentError OccurrenceFit(from = :hmm)
        @test_throws ArgumentError OccurrenceFit(counting = :both)
        @test_throws ArgumentError OccurrenceFit(dependence = :gaussian)

        res(occ, est) = B._resolve_estimator(Rain(occurrence = occ, amount = nothing, dependence = nothing),
            (occurrence = est,), "RR")
        monthly = Occurrence(season = Monthly(), dependence = MultisiteGaussian(by = :month))
        @test res(monthly, OccurrenceFit(dependence = MomentMatching(nsim = 100))).occurrence.dependence == MomentMatching(nsim = 100)
        # the copula is estimated by MomentMatching only, and an occurrence without dependence takes no dependence
        @test_throws ArgumentError res(monthly, OccurrenceFit(dependence = PairwiseRank()))
        @test_throws ArgumentError res(Occurrence(season = Monthly()), OccurrenceFit(dependence = MomentMatching()))
        # additional_loss does not apply to Monthly() tables (D31)
        @test_throws ArgumentError res(Occurrence(season = Monthly()), OccurrenceFit(additional_loss = identity))
        @test res(Occurrence(), OccurrenceFit(additional_loss = identity)).occurrence.additional_loss === identity
    end

    @testset "Mixture" begin
        m = Mixture(Exponential, 2)
        @test m.families == (Exponential, Exponential) && m.season == 1 && m.pool === nothing
        @test Mixture(Exponential, Gamma).families == (Exponential, Gamma)
        @test Mixture(Gamma, 3; season = 2).families == (Gamma, Gamma, Gamma)
        e = MixtureEM()
        @test (e.maxiter, e.tol, e.robust, e.additional_loss) == (5000, 2e-4, true, nothing)
        e10 = MixtureEM(maxiter = 10)
        @test (e10.maxiter, e10.tol, e10.robust) == (10, 2e-4, true)
        @test MixtureEM(additional_loss = identity).additional_loss === identity

        # a mixture has at least two components: one cannot be fitted
        @test_throws ArgumentError Mixture(Exponential, 0)
        @test_throws ArgumentError Mixture(Exponential, 1)
        @test_throws ArgumentError Mixture(Exponential)
        @test_throws ArgumentError Mixture()
        @test_throws ArgumentError Mixture(Normal, 2)
        @test_throws ArgumentError Mixture(Exponential, 2; season = -1)
        @test_throws ArgumentError Mixture(Exponential, 2; season = Monthly())
        @test_throws ArgumentError Mixture(Exponential, 2; season = (a = 1,))
        @test_throws ArgumentError MixtureEM(maxiter = 0)
        @test_throws ArgumentError MixtureEM(tol = 0.0)
        @test_throws ArgumentError MixtureEM(robust = 1)
    end

    @testset "Rain" begin
        r = Rain()
        @test r.occurrence == Occurrence() && r.amount == Mixture(Exponential, 2)
        @test r.dependence == MultisiteGaussian(by = :regime, independent = :last)
        @test r.dependence.independent === :last
        @test MultisiteGaussian().independent == ()                # an explicit dependence is not independent (D14)
        @test Rain(amount = nothing).amount === nothing
        @test Rain(dependence = nothing).dependence === nothing
        @test_throws ArgumentError Rain(occurrence = :wet)
        @test_throws ArgumentError Rain(amount = Exponential)
        @test_throws ArgumentError Rain(dependence = 1)

        d = B.default_estimator(r)
        @test d == (occurrence = OccurrenceFit(), amount = MixtureEM(), dependence = PairwiseRank())
        @test B.default_estimator(Rain(amount = nothing)) == (occurrence = OccurrenceFit(), amount = nothing, dependence = nothing)
        # the amount dependence is estimated by PairwiseRank only
        @test_throws ArgumentError B._resolve_estimator(r, (dependence = PearsonResiduals(),), "RR")
        @test_throws ArgumentError B._resolve_estimator(r, (dependence = MomentMatching(),), "RR")
        @test !B.is_penalized(r, d)
        @test B.is_penalized(r, merge(d, (occurrence = OccurrenceFit(additional_loss = identity),)))
        @test B.is_penalized(r, merge(d, (amount = MixtureEM(additional_loss = identity),)))
        # pooled amounts are penalized whatever the estimator
        @test B.is_penalized(Rain(amount = Mixture(Exponential, 2; pool = B.NearestSites())), d)
    end
end
