# The algorithm of the product generators: the estimator tree, its defaults, its routing and its refusals.

# a class whose default algorithm refits the occurrence from the data
struct AlgToy <: B.AbstractProductClass end
B.product(::AlgToy) = ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2), dependence = nothing))
SWGC.default_algorithm(::AlgToy) = TwoStage(RR = (occurrence = OccurrenceFit(from = :data, counting = :legacy),))

@testset "algorithm" begin
    wd = fixture_data().wd
    resolve(gen, alg) = SWGC.resolve_algorithm(gen, alg, wd)
    message(f) = try
        f()
        ""
    catch e
        e isa ArgumentError || rethrow()
        e.msg
    end
    spliced = Spliced(Uniform(0.1, 1.0), Seasonal(Gamma; season = 2); at = 1.0, weight = SeasonalProbability(season = 2))
    gen = ProductGenerator(Regimes(K = 2); RR = Rain(amount = spliced), TX = Temperature(), TN = Difference(:TX))
    spatial = ProductGenerator(Regimes(K = 2, emission = Spatial()); RR = Rain())

    @testset "the defaults fill every part" begin
        a = resolve(gen, TwoStage())
        @test a.regimes == BaumWelch() && a.decode == Viterbi()
        @test a.blocks.RR == (occurrence = OccurrenceFit(), amount = (tail = MaximumLikelihood(), weight = MaximumLikelihood()),
            dependence = PairwiseRank())
        @test a.blocks.TX == (dynamics = AR1Fit(), dependence = PearsonResiduals())
        @test a.blocks.TN == MaximumLikelihood()
        @test resolve(spatial, TwoStage()).regimes == SpatialEM()
        # parts absent from the model take no estimator
        dry = ProductGenerator(NoRegimes(); RR = Rain(amount = nothing), TX = Temperature(dependence = nothing))
        b = resolve(dry, TwoStage())
        @test b.regimes === nothing
        @test b.blocks.RR == (occurrence = OccurrenceFit(), amount = nothing, dependence = nothing)
        @test b.blocks.TX == (dynamics = AR1Fit(), dependence = nothing)
        # a default that cannot fit its part is refused before the fit
        egpd = ProductGenerator(NoRegimes(); RR = Rain(amount = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD); at = 1.0)))
        @test occursin("derivative-free solver", message(() -> resolve(egpd, TwoStage())))
        @test resolve(egpd, TwoStage(RR = (amount = (tail = MaximumLikelihood(solver = NelderMead()),),))).blocks.RR.amount.tail ==
              MaximumLikelihood(solver = NelderMead())
        # resolving a resolved tree gives it back
        @test resolve(gen, a) == a
    end

    @testset "a single estimator goes to the one part that takes it" begin
        @test resolve(gen, TwoStage(TX = AR1Fit(additional_loss = SPSM.RidgePenalty(1.0)))).blocks.TX.dynamics ==
              AR1Fit(additional_loss = SPSM.RidgePenalty(1.0))
        mix = ProductGenerator(NoRegimes(); RR = Rain())
        @test resolve(mix, TwoStage(RR = MixtureEM(maxiter = 7))).blocks.RR.amount == MixtureEM(maxiter = 7)
        @test resolve(mix, TwoStage(RR = OccurrenceFit(from = :data))).blocks.RR.occurrence == OccurrenceFit(from = :data)
        @test resolve(mix, TwoStage(RR = PairwiseRank())).blocks.RR.dependence == PairwiseRank()
        # a nested part keeps its siblings at their defaults
        t = resolve(gen, TwoStage(RR = (amount = (weight = LogitLeastSquares(),),))).blocks.RR.amount
        @test t == (tail = MaximumLikelihood(), weight = LogitLeastSquares())
        # no part of a Spliced Rain takes one MaximumLikelihood: the tail and the weight both would
        @test occursin("fits none of them", message(() -> resolve(gen, TwoStage(RR = MaximumLikelihood()))))
        @test occursin("fits none of them", message(() -> resolve(gen, TwoStage(TX = PairwiseRank()))))
    end

    @testset "refusals name the place and the choices" begin
        @test occursin("names the block XX, but the generator has the blocks RR, TX, TN",
            message(() -> resolve(gen, TwoStage(XX = MixtureEM()))))
        @test occursin("RR has no part foo; its parts are occurrence, amount, dependence",
            message(() -> resolve(gen, TwoStage(RR = (foo = MixtureEM(),)))))
        @test occursin("RR.amount.tail is fitted by MaximumLikelihood(…), got MixtureEM",
            message(() -> resolve(gen, TwoStage(RR = (amount = (tail = MixtureEM(),),)))))
        @test occursin("RR.occurrence is fitted by one estimator",
            message(() -> resolve(gen, TwoStage(RR = (occurrence = (from = :data,),)))))
        @test occursin("RR.amount is not in the model",
            message(() -> resolve(ProductGenerator(NoRegimes(); RR = Rain(amount = nothing)),
                TwoStage(RR = (amount = MixtureEM(),)))))
        # the Gaussian dependence of a block takes the estimator of its block
        @test occursin("PearsonResiduals", message(() -> resolve(gen, TwoStage(RR = (dependence = PearsonResiduals(),)))))
        @test occursin("PairwiseRank", message(() -> resolve(gen, TwoStage(TX = (dependence = PairwiseRank(),)))))
        # options a part cannot use
        @test occursin("maxiters is not used", message(() -> resolve(gen, TwoStage(TN = MaximumLikelihood(maxiters = 5)))))
        @test !isempty(message(() -> resolve(gen, TwoStage(RR = (amount = (weight = MaximumLikelihood(maxiters = 5),),)))))
        monthly = ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(season = Monthly()), amount = nothing))
        @test occursin("additional_loss with Monthly() tables",
            message(() -> resolve(monthly, TwoStage(RR = OccurrenceFit(additional_loss = SPSM.RidgePenalty(1.0))))))
        @test occursin("this one has none",
            message(() -> resolve(gen, TwoStage(RR = OccurrenceFit(dependence = MomentMatching())))))
    end

    @testset "the estimator of the regimes" begin
        direct = SPSM.DirectLoglikelihood()
        @test resolve(spatial, TwoStage(regimes = SWGC.Chain(SpatialEM(), direct))).regimes == SWGC.Chain(SpatialEM(), direct)
        @test resolve(spatial, TwoStage(regimes = SWGC.Chain(SpatialEM(maxiter = 0), direct))).regimes.stages[1].maxiter == 0
        @test occursin("follow it by a direct fit",
            message(() -> resolve(spatial, TwoStage(regimes = SpatialEM(maxiter = 0)))))
        @test occursin("fitted by SpatialEM(…) or Chain", message(() -> resolve(spatial, TwoStage(regimes = BaumWelch()))))
        @test occursin("then DirectLoglikelihood",
            message(() -> resolve(spatial, TwoStage(regimes = SWGC.Chain(SpatialEM(), BaumWelch())))))
        @test occursin("FixedQMC", message(() -> resolve(spatial,
            TwoStage(regimes = SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood(emission = SPSM.RandomQMC()))))))
        @test !isempty(message(() -> resolve(spatial, TwoStage(regimes = SWGC.Chain(SpatialEM(), direct, direct)))))
        @test occursin("SpatialEM and its Chain fit Regimes(emission = Spatial",
            message(() -> resolve(gen, TwoStage(regimes = SpatialEM()))))
        @test occursin("take no estimator",
            message(() -> resolve(ProductGenerator(NoRegimes(); RR = Rain()), TwoStage(regimes = BaumWelch()))))
    end

    @testset "a partial tree keeps the defaults of its class" begin
        a = resolve(AlgToy(), TwoStage(RR = (amount = MixtureEM(maxiter = 7),)))
        @test a.blocks.RR.occurrence == OccurrenceFit(from = :data, counting = :legacy)
        @test a.blocks.RR.amount == MixtureEM(maxiter = 7)
        @test resolve(AlgToy(), TwoStage()) == resolve(AlgToy(), SWGC.default_algorithm(AlgToy()))
        # a given part replaces the default of the class
        @test resolve(AlgToy(), TwoStage(RR = OccurrenceFit())).blocks.RR.occurrence == OccurrenceFit()
    end

    @testset "penalties come from the estimators" begin
        @test !B.is_penalized(nothing) && !B.is_penalized(BaumWelch()) && !B.is_penalized(MaximumLikelihood())
        @test B.is_penalized(MaximumLikelihood(shrinkage = Shrink(0.1)))
        @test !B.is_penalized(MaximumLikelihood(shrinkage = Shrink(0.0; extra = (ξ = 0.0,))))
        @test B.is_penalized(MaximumLikelihood(shrinkage = Shrink(0.0; extra = (ξ = 1.0,))))
        @test B.is_penalized(SpatialEM(init = BaumWelch(additional_loss = SPSM.RidgePenalty(1.0))))
        @test B.is_penalized(SWGC.Chain(SpatialEM(), SPSM.DirectLoglikelihood())) == false
        @test B.is_penalized((occurrence = OccurrenceFit(), amount = (tail = MaximumLikelihood(shrinkage = Shrink(1.0)),
            weight = LogitLeastSquares()), dependence = nothing))
        # pooled amounts are penalized whatever their estimator
        pooled = Rain(amount = Mixture(Exponential, 2; pool = NearestSites()))
        @test B.is_penalized(pooled, resolve(ProductGenerator(NoRegimes(); RR = pooled), TwoStage()).blocks.RR)
    end

    @testset "fit with the default algorithm" begin
        small = ProductGenerator(Regimes(K = 2); RR = Rain(amount = Mixture(Exponential, 2)))
        g1 = SWGC.fit(small, wd; seed = 3)
        g2 = SWGC.fit(small, wd, TwoStage(); seed = 3)
        g3 = SWGC.fit(small, wd, SWGC.fitalgorithm(g1); seed = 3)
        @test SWGC.fitalgorithm(g1) == resolve(small, TwoStage())
        for g in (g2, g3)
            @test SWGC.loglikelihood(g; by = :components) == SWGC.loglikelihood(g1; by = :components)
            @test g.params.regimes.path == g1.params.regimes.path
        end
        path = tempname() * ".swg.json"
        SWGC.save_generator(path, g1)
        @test SWGC.fitalgorithm(SWGC.load_generator(path)) == SWGC.fitalgorithm(g1)
        @test_throws ArgumentError SWGC.fit(small, wd, SWGC.Chain(BaumWelch()); seed = 3)
    end
end
