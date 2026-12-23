@testset "rain" begin
    @testset "Occurrence" begin
        o = Occurrence()
        @test o.memory == 1 && o.season == 1 && o.dependence === nothing
        @test Occurrence(memory = 4, season = 2).memory == 4
        @test Occurrence(season = Monthly()).season isa Monthly
        @test Occurrence(memory = Int8(2)).memory === 2
        @test B.memory(Occurrence(memory = 3)) == 3

        mm = MultisiteGaussian(by = :month)
        @test Occurrence(season = Monthly(), dependence = mm).dependence === mm
        # the copula only exists for Monthly() tables, by month (D22)
        for bad in ((memory = -1,), (memory = 1.5,), (memory = true,), (season = -1,), (dependence = :gaussian,),
                    (dependence = mm,), (season = Monthly(), dependence = MultisiteGaussian(by = :regime)),
                    (season = Monthly(), dependence = MultisiteGaussian(by = :month, independent = (1,))))
            @test_throws ArgumentError Occurrence(; bad...)
        end
    end

    @testset "OccurrenceFit" begin
        e = OccurrenceFit()
        @test e.from === :regimes && e.counting === :calendar && e.additional_loss === nothing && e.dependence === nothing
        @test OccurrenceFit(from = :data).from === :data
        @test OccurrenceFit(additional_loss = identity).additional_loss === identity
        for bad in ((from = :hmm,), (counting = :both,), (dependence = :gaussian,))
            @test_throws ArgumentError OccurrenceFit(; bad...)
        end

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
        for f in (() -> Mixture(Exponential, 0), () -> Mixture(Exponential, 1), () -> Mixture(Exponential), () -> Mixture())
            @test_throws ArgumentError f()
        end
        for season in (-1, Monthly(), (a = 1,))
            @test_throws ArgumentError Mixture(Exponential, 2; season)
        end
        for bad in ((maxiter = 0,), (tol = 0.0,), (robust = 1,))
            @test_throws ArgumentError MixtureEM(; bad...)
        end
    end

    @testset "Rain" begin
        r = Rain()
        @test r.occurrence == Occurrence() && r.amount == Mixture(Exponential, 2)
        @test r.dependence == MultisiteGaussian(by = :regime, independent = :last)
        @test MultisiteGaussian().independent == ()                # an explicit dependence is not independent (D14)
        @test Rain(amount = nothing).amount === nothing
        @test Rain(dependence = nothing).dependence === nothing
        for bad in ((occurrence = :wet,), (amount = Exponential,), (dependence = 1,))
            @test_throws ArgumentError Rain(; bad...)
        end

        d = B.default_estimator(r)
        @test d == (occurrence = OccurrenceFit(), amount = MixtureEM(), dependence = PairwiseRank())
        @test B.default_estimator(Rain(amount = nothing)) == (occurrence = OccurrenceFit(), amount = nothing, dependence = nothing)
        # the amount dependence is estimated by PairwiseRank only
        for est in (PearsonResiduals(), MomentMatching())
            @test_throws ArgumentError B._resolve_estimator(r, (dependence = est,), "RR")
        end
        @test !B.is_penalized(r, d)
        @test B.is_penalized(r, merge(d, (occurrence = OccurrenceFit(additional_loss = identity),)))
        @test B.is_penalized(r, merge(d, (amount = MixtureEM(additional_loss = identity),)))
        # pooled amounts are penalized whatever the estimator
        @test B.is_penalized(Rain(amount = Mixture(Exponential, 2; pool = B.NearestSites())), d)
    end
end
