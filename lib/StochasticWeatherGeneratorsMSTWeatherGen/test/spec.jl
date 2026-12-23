# The specification: constructors, validation, smooth parts, ==, hash and runnable show.

# module in which printed specs are evaluated: the names of a user
@eval module SpecEval
using StochasticWeatherGeneratorsMSTWeatherGen
using Distributions: Normal, Gamma, Weibull, LogNormal, Exponential
using SmoothPeriodicStatsModels: ConstantBasis, FourierBasis, CyclicBSplineBasis
end

@testset "spec" begin
    vars = (RR = ZeroInflated(Empirical()), FF = Empirical(), TX = Parametric(Normal; season = 2))

    @testset "defaults" begin
        m = MSTWeatherGen(variables = vars)
        @test m.regimes === nothing && m.season == FOUR && m.transitions == Window(30)
        @test m.order == 1 && m.nodes == 12 && m.variables == vars
        @test m isa SWGC.AbstractGenerator
        @test Empirical().standardize === nothing
        @test Empirical(standardize = Int8(2)).standardize === 2
        @test Parametric(Normal).season === nothing && Parametric(Normal).family === Normal
        @test Parametric(Normal{Float64}) == Parametric(Normal)        # the family, not one of its types
        @test ZeroInflated(Empirical()).lower === 0.0 && ZeroInflated(Empirical()).season === nothing
        @test ZeroInflated(Empirical()).pool == NearestSites() && NearestSites === Blocks.NearestSites
        @test ZeroInflated(Empirical(); pool = nothing).pool === nothing
        @test ZeroInflated(Empirical(), 0.0, nothing).pool == NearestSites()
        @test fieldnames(Parametric) == (:family, :season) && fieldnames(MSTWeatherGen) ==
              (:regimes, :season, :variables, :transitions, :order, :nodes, :switch)
        @test Window(0).L == 0 && Window(Int8(5)) == Window(5)
        @test MSTWeatherGen(variables = vars, order = 0x02, nodes = Int16(4)).order === 2
        # the seasons of the vocabulary of Blocks are accepted everywhere
        for s in (0, 3, FOUR, Monthly(), SPSM.CyclicBSplineBasis(366, 6), SPSM.TrigBasis(366, 2))
            @test MSTWeatherGen(variables = (TX = Parametric(Normal),), season = s).season == s
            @test MSTWeatherGen(variables = (TX = Parametric(Normal),), transitions = s).transitions == s
            @test Parametric(Gamma; season = s).season == s && ZeroInflated(Empirical(); season = s).season == s
        end
        @test Parametric(Gamma; season = (α = 0, θ = Monthly())).season == (α = 0, θ = Monthly())
        @test Empirical(standardize = (σ = 1, μ = 2)).standardize == (σ = 1, μ = 2)
        # an IndicatorBasis with a user function is accepted for fitting
        b = SPSM.IndicatorBasis(t -> t <= 183 ? 1 : 2, 1:2)
        @test MSTWeatherGen(variables = (RR = ZeroInflated(Empirical()),), season = b).season === b
        # a model season per covariance parameter, with parts that have their own season
        m = MSTWeatherGen(variables = (TX = Parametric(Normal; season = 1),), season = (a₁ = 1, c = 0))
        @test m.season == (a₁ = 1, c = 0)
    end

    @testset "==, hash" begin
        p = (Date(2000, 1, 1):Day(1):Date(2000, 1, 4), [1, 2, 2, 1])
        a = MSTWeatherGen(regimes = p, variables = vars, transitions = 1)
        b = MSTWeatherGen(regimes = (collect(p[1]), copy(p[2])), variables = vars, transitions = 1)
        @test a == b && hash(a) == hash(b)
        for c in (MSTWeatherGen(regimes = (p[1], [1, 2, 1, 1]), variables = vars, transitions = 1),
            MSTWeatherGen(variables = vars, transitions = 1), MSTWeatherGen(regimes = p, variables = vars),
            MSTWeatherGen(regimes = p, variables = (RR = ZeroInflated(Empirical()),), transitions = 1),
            MSTWeatherGen(regimes = p, variables = vars, transitions = 1, order = 2))
            @test a != c
        end
        @test ZeroInflated(Empirical(); lower = -0.0) == ZeroInflated(Empirical(); lower = 0.0)
        @test hash(ZeroInflated(Empirical(); lower = -0.0)) == hash(ZeroInflated(Empirical(); lower = 0.0))
        @test Empirical() != Empirical(standardize = 1) && Parametric(Normal) != Parametric(Gamma)
        @test Parametric(Normal; season = 1) != Parametric(Normal) && Window(3) != Window(4)
        @test ZeroInflated(Empirical()) != ZeroInflated(Parametric(Gamma)) && ZeroInflated(Empirical()) != Empirical()
        @test ZeroInflated(Empirical()) == ZeroInflated(Empirical(); pool = NearestSites(min_values = 50))
        @test hash(ZeroInflated(Empirical())) == hash(ZeroInflated(Empirical(); pool = NearestSites(dry_fraction = 0.8)))
        @test ZeroInflated(Empirical()) != ZeroInflated(Empirical(); pool = nothing)
        @test ZeroInflated(Empirical()) != ZeroInflated(Empirical(); pool = NearestSites(maxdist = 100))
        @test MSTFit(shrinkage = (TX = Shrink(1.0),)) == MSTFit(shrinkage = (TX = Shrink(1),)) &&
              hash(MSTFit(shrinkage = (TX = Shrink(1.0),))) == hash(MSTFit(shrinkage = (TX = Shrink(1),)))
        @test MSTFit(shrinkage = (TX = Shrink(1.0),)) != MSTFit() && MSTFit(covariance = PairwiseCensored(maxlag = 2)) != MSTFit()
        @test hash(Empirical(standardize = 2)) == hash(Empirical(standardize = 2))
        @test MST.LabelPath(collect(p[1]), p[2]) == MST.LabelPath(collect(p[1]), copy(p[2]))
    end

    @testset "show prints runnable Julia" begin
        @test repr(Empirical()) == "Empirical()"
        @test repr(ZeroInflated(Parametric(Gamma); lower = 0.1, season = Monthly())) ==
              "ZeroInflated(Parametric(Gamma); lower = 0.1, season = Monthly())"
        @test repr(MSTWeatherGen(variables = (TX = Empirical(),))) == "MSTWeatherGen(variables = (TX = Empirical(),))"
        @test repr(ZeroInflated(Empirical(); pool = nothing)) == "ZeroInflated(Empirical(); pool = nothing)"
        @test repr(ZeroInflated(Empirical(); pool = NearestSites(min_values = 30, maxdist = 50))) ==
              "ZeroInflated(Empirical(); pool = NearestSites(min_values = 30, maxdist = 50.0))"
        @test repr(MSTFit()) == "MSTFit()"
        @test repr(MSTFit(shrinkage = (TX = Shrink(0.5),))) == "MSTFit(shrinkage = (TX = Shrink(0.5),))"
        specs = [MSTFit(), MSTFit(covariance = PairwiseCensored(maxlag = 2), shrinkage = (TX = Shrink(2.0), RR = Shrink(0.1))),
            ZeroInflated(Parametric(Gamma; season = Monthly())), Empirical(), Empirical(standardize = 2), Empirical(standardize = (μ = 2, σ = 1)), Parametric(Normal),
            Parametric(Weibull; season = Monthly()), Parametric(Gamma; season = (α = 0, θ = 2)),
            Parametric(LogNormal; season = SPSM.CyclicBSplineBasis(366, 5)), ZeroInflated(Empirical()),
            ZeroInflated(Parametric(Exponential); lower = 0.5, season = 1), Window(0), Window(15),
            ZeroInflated(Empirical(); pool = nothing),
            ZeroInflated(Parametric(Gamma); pool = NearestSites(min_values = 10, dry_fraction = 0.5, maxdist = 80.0)),
            MSTWeatherGen(variables = vars), MSTWeatherGen(variables = (TX = Empirical(),), season = Monthly(),
                transitions = 0, order = 3, nodes = 5),
            MSTWeatherGen(variables = (TX = Parametric(Normal),), season = SPSM.TrigBasis(366, 2), transitions = Window(7)),
            MSTWeatherGen(variables = (TX = Parametric(Normal; season = 1),), season = (a₁ = 1, c = 0)),
            MSTWeatherGen(variables = vars, season = Seasons(COLD = (11, 12, 1, 2, 3), WARM = 4:10))]
        for s in specs
            @test Core.eval(SpecEval, Meta.parse(repr(s))) == s
        end
        # a path is printed as a comment that stands for nothing
        dts = Date(2001, 1, 1):Day(1):Date(2001, 1, 10)
        m = MSTWeatherGen(regimes = (dts, [1, 2, 3, 1, 1, 2, 2, 3, 3, 1]), variables = (TX = Empirical(),))
        @test repr(m) == "MSTWeatherGen(regimes = #= labels 1:3 on 10 days, 2001-01-01 … 2001-01-10 =# nothing, " *
                         "variables = (TX = Empirical(),))"
        @test Core.eval(SpecEval, Meta.parse(repr(m))) == MSTWeatherGen(variables = (TX = Empirical(),))
    end

    @testset "validation" begin
        @test occursin("needs `variables`", message(() -> MSTWeatherGen()))
        @test occursin("must be a NamedTuple", message(() -> MSTWeatherGen(variables = [Empirical()])))
        @test occursin("variables is empty", message(() -> MSTWeatherGen(variables = NamedTuple())))
        @test occursin("the margin of RR must be", message(() -> MSTWeatherGen(variables = (RR = Normal,))))
        for bad in (-1, 1.5, true, :monthly, "1", nothing)
            @test_throws ArgumentError MSTWeatherGen(variables = (TX = Parametric(Normal),), season = bad)
        end
        @test occursin("at least 0", message(() -> MSTWeatherGen(variables = (TX = Parametric(Normal),), season = -1)))
        # an Empirical table needs an indicator or constant season; the fix depends on the censoring
        msg = message(() -> MSTWeatherGen(variables = (TX = Empirical(),), season = 1))
        @test occursin("TX = Empirical()", msg) && occursin("Empirical(standardize = 1) with season = 0", msg)
        msg = message(() -> MSTWeatherGen(variables = (RR = ZeroInflated(Empirical()),), season = 2))
        @test occursin("ZeroInflated(Parametric(Gamma))", msg)
        @test_throws ArgumentError MSTWeatherGen(variables = (TX = Empirical(standardize = 2),),
            season = SPSM.CyclicBSplineBasis(366, 6))
        # a model season per covariance parameter: the parts need their own
        msg = message(() -> MSTWeatherGen(variables = (TX = Parametric(Normal),), season = (a₁ = 1,)))
        @test occursin("needs its own season", msg) && occursin("parameters of TX", msg)
        msg = message(() -> MSTWeatherGen(variables = (RR = ZeroInflated(Parametric(Gamma; season = 1)),), season = (a₁ = 1,)))
        @test occursin("atom p₀ of RR", msg)
        @test_throws ArgumentError MSTWeatherGen(variables = (TX = Empirical(),), season = (a = 0,))
        # transitions, order, nodes
        @test occursin("is one value", message(() -> MSTWeatherGen(variables = vars, transitions = (a = 1,))))
        @test_throws ArgumentError MSTWeatherGen(variables = vars, transitions = -2)
        @test_throws ArgumentError MSTWeatherGen(variables = vars, transitions = :window)
        for bad in (-1, 1.5, true, "2")
            @test occursin("integer of at least 0", message(() -> Window(bad)))
        end
        for bad in (0, -1, 1.5, true, nothing)
            @test occursin("order must be", message(() -> MSTWeatherGen(variables = vars, order = bad)))
            @test occursin("nodes must be", message(() -> MSTWeatherGen(variables = vars, nodes = bad)))
        end
        # margins
        @test_throws ArgumentError Empirical(standardize = -1)
        @test occursin("must name exactly :μ, :σ", message(() -> Empirical(standardize = (μ = 1,))))
        @test occursin("continuous family", message(() -> Parametric(Bernoulli)))
        @test occursin("continuous family", message(() -> Parametric(Poisson)))
        @test occursin("continuous family", message(() -> Parametric(1.0)))
        @test occursin("seasonal_family", message(() -> Parametric(Distributions.Cauchy)))
        @test occursin("must name exactly :μ, :σ", message(() -> Parametric(Normal; season = (μ = 1,))))
        @test_throws ArgumentError Parametric(Normal; season = -2)
        @test occursin("not another ZeroInflated", message(() -> ZeroInflated(ZeroInflated(Empirical()))))
        @test occursin("not censored", message(() -> ZeroInflated(Empirical(standardize = 2))))
        @test occursin("positive reals", message(() -> ZeroInflated(Parametric(Normal))))
        @test occursin("finite", message(() -> ZeroInflated(Empirical(); lower = Inf)))
        @test occursin("real number", message(() -> ZeroInflated(Empirical(); lower = true)))
        @test occursin("is one value", message(() -> ZeroInflated(Empirical(); season = (p = 1,))))
        @test occursin("takes a margin", message(() -> ZeroInflated(Gamma)))
        for bad in (true, 50, :nearest, (min_values = 50,))
            @test occursin("pool must be NearestSites(…) or nothing", message(() -> ZeroInflated(Empirical(); pool = bad)))
        end
        @test occursin("maxdist", message(() -> ZeroInflated(Empirical(); pool = NearestSites(maxdist = 0))))
        # the shrinkage belongs to the algorithm
        @test occursin("MSTFit(shrinkage", message(() -> Parametric(Gamma; shrinkage = 1.0)))
        @test occursin("season only, got lower", message(() -> Parametric(Gamma; lower = 1.0)))
        @test occursin("MSTFit(shrinkage", message(() -> Empirical(shrinkage = 1.0)))
        for bad in (1.0, (TX = 1.0,), [Shrink(1.0)], (TX = nothing,))
            @test occursin("NamedTuple of Shrink(λ) by variable", message(() -> MSTFit(shrinkage = bad)))
        end
        @test occursin("not available", message(() -> MSTFit(shrinkage = (TX = Shrink(1.0; extra = (μ = 1.0,)),))))
        @test occursin("no fitted curves", message(() -> Empirical(standardize = 2, shrinkage = 0.0)))
        @test occursin("standardize only, got lower", message(() -> Empirical(lower = 0.0)))
        # the positional constructors validate as well
        @test_throws ArgumentError MSTWeatherGen(nothing, 1, (TX = Empirical(),), Window(30), 1, 12)
        @test_throws ArgumentError MSTWeatherGen(nothing, FOUR, (TX = Empirical(),), Window(30), 0, 12)
        for bad in (:keep, "carryover", nothing, missing, true)
            @test occursin("switch must be :transport or :carryover", message(() -> MSTWeatherGen(variables = (TX = Empirical(),),
                switch = bad)))
        end
        @test_throws ArgumentError MSTWeatherGen(nothing, FOUR, (TX = Empirical(),), Window(30), 1, 12,
            :paper)
        @test_throws ArgumentError Empirical(-3)
        @test_throws ArgumentError Parametric(Bernoulli, nothing)
        @test_throws ArgumentError ZeroInflated(Empirical(), Inf, nothing)
        @test_throws ArgumentError ZeroInflated(Empirical(), 0.0, nothing, 50)
        @test_throws MethodError Parametric(Gamma, nothing, 1.0)
    end

    @testset "saved specs" begin
        plain(x) = SWGC.from_plain(SWGC.to_plain(x))
        for s in (ZeroInflated(Empirical()), ZeroInflated(Empirical(); pool = nothing),
                ZeroInflated(Parametric(Gamma); lower = 0.1, pool = NearestSites(min_values = 5, maxdist = 30.0)),
                MSTWeatherGen(variables = (RR = ZeroInflated(Empirical(); pool = NearestSites(dry_fraction = 0.9)),)),
                MSTWeatherGen(variables = (TX = Empirical(),), switch = :carryover))
            @test plain(s) == s
        end
        # a model saved before `switch` transports the state
        tree = SWGC.to_plain(MSTWeatherGen(variables = (TX = Empirical(),), switch = :carryover))
        delete!(tree["fields"], "switch")
        @test SWGC.from_plain(tree) == MSTWeatherGen(variables = (TX = Empirical(),))
        # a spec saved before `pool` pools by R's rule
        tree = SWGC.to_plain(ZeroInflated(Empirical(); lower = 0.2, pool = nothing))
        delete!(tree["fields"], "pool")
        @test SWGC.from_plain(tree) == ZeroInflated(Empirical(); lower = 0.2)
        # the algorithm
        for a in (MSTFit(), MSTFit(covariance = PairwiseCensored(maxlag = 2), shrinkage = (TX = Shrink(3.0),)))
            b = plain(a)
            @test b == a && typeof(b) == typeof(a)
        end
    end

    @testset "the covariance estimator of MSTFit" begin
        m = MSTWeatherGen(variables = vars)
        @test MSTFit().covariance == PairwiseCensored(pairs = SampledPairs(ncenters = 15, npartners = 15), maxlag = 1)
        @test MSTFit().covariance.given === nothing && MSTFit().covariance.σ² == 1 && MSTFit().shrinkage == (;)
        @test SWGC.default_algorithm(m) == MSTFit()
        e = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 4), maxlag = 2, start = (c_1 = 50.0,),
            lower = (c = 10.0, A_2 = 0.0), upper = (A_2 = 0.0, α₁ = 0.8), maxiters = 5, given = :none)
        a = MSTFit(covariance = e)
        @test Core.eval(SpecEval, Meta.parse(repr(a))) == a && occursin("covariance = PairwiseCensored(", repr(a))
        # the estimator belongs to the algorithm, which is checked against the model before the fit
        @test occursin("belongs to the algorithm", message(() -> MSTWeatherGen(variables = vars, estimator = e)))
        @test occursin("no keyword order2", message(() -> MSTWeatherGen(variables = vars, order2 = 1)))
        checked(e) = SWGC.resolve_algorithm(m, MSTFit(covariance = e), nothing)
        @test checked(e) == a
        @test occursin("fitted by MSTFit", message(() -> SWGC.resolve_algorithm(m, Blocks.TwoStage(), nothing)))
        shrunk(s) = SWGC.resolve_algorithm(m, MSTFit(shrinkage = s), nothing)
        @test shrunk((TX = Shrink(2.0),)).shrinkage.TX == Shrink(2.0)
        @test occursin("RR, whose margin ZeroInflated(Empirical()) has no fitted curves", message(() -> shrunk((RR = Shrink(1.0),))))
        @test occursin("names WIND, which is not a variable", message(() -> shrunk((WIND = Shrink(1.0),))))
        @test occursin("has no fitted curves", message(() -> SWGC.resolve_algorithm(MSTWeatherGen(variables = (TX = Empirical(),)),
            MSTFit(shrinkage = (TX = Shrink(1.0),)), nothing)))
        b = MSTWeatherGen(variables = vars, switch = :carryover)
        @test b != m && Core.eval(SpecEval, Meta.parse(repr(b))) == b && occursin("switch = :carryover", repr(b)) &&
              !occursin("switch", repr(m)) && m.switch === :transport
        # the bounds: the parameter space narrowed by name or by group, a name over its group
        lower, upper, start = MST.covariance_settings(e, 3)
        @test keys(lower) == keys(upper) == keys(ST.default_start(MultivariateGneitingMatern, 3))
        @test lower.c_1 == lower.c_3 == 10.0 && upper.c_2 == Inf && lower.A_2 == upper.A_2 == 0.0
        @test (lower.α₁, upper.α₁) == (0.0, 0.8) && (lower.π¹_1_3, upper.π²_2_3) == (-1.0, 1.0)
        @test start == (c_1 = 50.0,)
        _, _, start = MST.covariance_settings(PairwiseCensored(start = (c = 30.0, c_2 = 40.0, π¹ = 0.2)), 2)
        @test start == (c_1 = 30.0, c_2 = 40.0, π¹_1_2 = 0.2)
        # MSTWeatherGen fits the unconditional likelihood of a unit-variance field, with named settings
        @test occursin("given = :none", message(() -> MSTFit(covariance = PairwiseCensored(given = :occurrence))))
        @test occursin("unit variance", message(() -> checked(PairwiseCensored(σ² = 2))))
        @test occursin("names the parameters", message(() -> checked(PairwiseCensored(start = [280.0, 2 / 3, 1.0, 0.5, 0.1, 0.5]))))
        @test occursin("fitted by PairwiseCensored", message(() -> MSTFit(covariance = :pairwise)))
        msg = message(() -> checked(PairwiseCensored(lower = (c_4 = 1.0,))))
        @test occursin(":c_4", msg) && occursin("of 3 variables", msg) && occursin("c_3", msg)
        @test occursin("leave its parameter space", message(() -> checked(PairwiseCensored(upper = (α₁ = 1.5,)))))
        @test occursin("leave its parameter space", message(() -> checked(PairwiseCensored(lower = (π¹ = -2.0,)))))
        @test occursin("exceeds its upper bound", message(() -> checked(PairwiseCensored(lower = (c = 50.0,), upper = (c_2 = 10.0,)))))
        @test occursin("strictly between", message(() -> checked(PairwiseCensored(start = (w = 0.0,)))))
        @test occursin("strictly between", message(() -> checked(PairwiseCensored(start = (c_1 = 5.0,), lower = (c = 10.0,)))))
        # lower = upper fixes a parameter, at a value of its closed parameter space
        f = PairwiseCensored(lower = (A = 0.0, α₂ = 1.0), upper = (A = 0.0, α₂ = 1.0), start = (A_1 = 0.0,))
        @test checked(f).covariance == f
        @test occursin("fixed value", message(() -> checked(PairwiseCensored(lower = (A = 0.0,), upper = (A = 0.0,), start = (A_1 = 0.1,)))))
        @test occursin("must be in [0, 1)", message(() -> checked(PairwiseCensored(lower = (B = 1.0,), upper = (B = 1.0,)))))
        # a NamedTuple model season names covariance parameters as well
        @test MSTWeatherGen(variables = (TX = Parametric(Normal; season = 1),), season = (c = 1, π¹ = 0, μ = 2)).season ==
              (c = 1, π¹ = 0, μ = 2)
        msg = message(() -> MSTWeatherGen(variables = (TX = Parametric(Normal; season = 1),), season = (a = 1,)))
        @test occursin("the model season names :a", msg) && occursin("a₁", msg)
    end

    @testset "regimes path" begin
        dts = Date(2001, 1, 1):Day(1):Date(2001, 1, 6)
        m = MSTWeatherGen(regimes = (DATE = collect(dts), z = [2, 1, 1, 2, 2, 1]), variables = (TX = Empirical(),))
        @test m.regimes isa MST.LabelPath && m.regimes.z == [2, 1, 1, 2, 2, 1]
        # an unsorted path is sorted by date
        p = MST.LabelPath(reverse(collect(dts)), [1, 2, 2, 1, 1, 2])
        @test p.dates == collect(dts) && p.z == [2, 1, 1, 2, 2, 1]
        msg = message(() -> MST.LabelPath([Date(2001, 1, 1), Date(2001, 1, 2), Date(2001, 1, 1)], [1, 2, 1]))
        @test occursin("several labels to 2001-01-01", msg) && occursin("one label per day", msg)
        msg = message(() -> MST.LabelPath(collect(dts), [1, 0, 2, 2, -1, 1]))
        @test occursin("1 to K", msg) && occursin("2001-01-02, 2001-01-05", msg) && occursin("labels -1, 0", msg)
        msg = message(() -> MST.LabelPath(collect(dts), [1, 3, 3, 1, 4, 1]))
        @test occursin("2 never occur; relabel them 1 to 3", msg)
        @test occursin("integers", message(() -> MSTWeatherGen(regimes = (dts, [1.0, 2, 1, 2, 1, 2]),
            variables = (TX = Empirical(),))))
        @test_throws ArgumentError MSTWeatherGen(regimes = 3, variables = (TX = Empirical(),))
        @test_throws ArgumentError MSTWeatherGen(regimes = (x = [1, 2],), variables = (TX = Empirical(),))
        @test_throws DimensionMismatch MST.LabelPath(collect(dts), [1, 2])
    end

    @testset "smooth parts" begin
        @test isempty(MST.smooth_parts(MSTWeatherGen(variables = (RR = ZeroInflated(Empirical()),), transitions = Monthly())))
        @test MST.smooth_parts(MSTWeatherGen(variables = (TX = Parametric(Normal),), season = 1)) ==
              ["season = 1", "TX = Parametric(Normal)"]
        @test MST.smooth_parts(MSTWeatherGen(variables = vars)) == ["TX = Parametric(Normal; season = 2)"]
        @test MST.smooth_parts(MSTWeatherGen(variables = (FF = Empirical(standardize = 3),), transitions = 2)) ==
              ["transitions = 2"]
        @test MST.smooth_parts(MSTWeatherGen(variables = (RR = ZeroInflated(Empirical(); season = 1),), season = 0)) ==
              ["RR = ZeroInflated(Empirical(); season = 1)"]
        @test isempty(MST.smooth_parts(MSTWeatherGen(variables = (TX = Parametric(Normal; season = 0),), season = 0)))
    end
end
