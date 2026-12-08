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
        m = MSTWeatherGen(variables = (TX = Parametric(Normal; season = 1),), season = (a = 1, c = 0))
        @test m.season == (a = 1, c = 0)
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
        @test hash(Empirical(standardize = 2)) == hash(Empirical(standardize = 2))
        @test MST.LabelPath(collect(p[1]), p[2]) == MST.LabelPath(collect(p[1]), copy(p[2]))
    end

    @testset "show prints runnable Julia" begin
        @test repr(Empirical()) == "Empirical()"
        @test repr(ZeroInflated(Parametric(Gamma); lower = 0.1, season = Monthly())) ==
              "ZeroInflated(Parametric(Gamma); lower = 0.1, season = Monthly())"
        @test repr(MSTWeatherGen(variables = (TX = Empirical(),))) == "MSTWeatherGen(variables = (TX = Empirical(),))"
        specs = [Empirical(), Empirical(standardize = 2), Empirical(standardize = (μ = 2, σ = 1)), Parametric(Normal),
            Parametric(Weibull; season = Monthly()), Parametric(Gamma; season = (α = 0, θ = 2)),
            Parametric(LogNormal; season = SPSM.CyclicBSplineBasis(366, 5)), ZeroInflated(Empirical()),
            ZeroInflated(Parametric(Exponential); lower = 0.5, season = 1), Window(0), Window(15),
            MSTWeatherGen(variables = vars), MSTWeatherGen(variables = (TX = Empirical(),), season = Monthly(),
                transitions = 0, order = 3, nodes = 5),
            MSTWeatherGen(variables = (TX = Parametric(Normal),), season = SPSM.TrigBasis(366, 2), transitions = Window(7)),
            MSTWeatherGen(variables = (TX = Parametric(Normal; season = 1),), season = (a = 1, c = 0)),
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
        msg = message(() -> MSTWeatherGen(variables = (TX = Parametric(Normal),), season = (a = 1,)))
        @test occursin("needs its own season", msg) && occursin("parameters of TX", msg)
        msg = message(() -> MSTWeatherGen(variables = (RR = ZeroInflated(Parametric(Gamma; season = 1)),), season = (a = 1,)))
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
        # the positional constructors validate as well
        @test_throws ArgumentError MSTWeatherGen(nothing, 1, (TX = Empirical(),), Window(30), 1, 12)
        @test_throws ArgumentError MSTWeatherGen(nothing, FOUR, (TX = Empirical(),), Window(30), 0, 12)
        @test_throws ArgumentError Empirical(-3)
        @test_throws ArgumentError Parametric(Bernoulli, nothing)
        @test_throws ArgumentError ZeroInflated(Empirical(), Inf, nothing)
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
