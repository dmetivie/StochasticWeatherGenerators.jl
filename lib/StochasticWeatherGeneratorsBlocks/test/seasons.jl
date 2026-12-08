# Seasons and season_basis: groups of months, the level of each period index, and the basis of every season value.

# module in which printed `Seasons` are evaluated: the names of a user who imports it
@eval module SeasonsEval
using StochasticWeatherGeneratorsBlocks: Seasons
end

@testset "seasons" begin
    Seasons, season_basis, season_of_index = B.Seasons, B.season_basis, B.season_of_index
    four = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)
    message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    month_lengths = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]       # of the 366-day index
    odd = Seasons(A = (1, 6, 12), B = [2:5; 7:11])

    @testset "groups" begin
        @test keys(four) == (:DJF, :MAM, :JJA, :SON) && length(four) == 4
        @test four == Seasons((DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11))
        # a month, a tuple, a vector or a range, in any order, all give the same seasons
        @test four == Seasons(DJF = [2, 12, 1], MAM = (5, 3, 4), JJA = collect(6:8), SON = 9:11)
        @test Seasons(A = 12, B = 1:11) == Seasons(A = (12,), B = [1:11;])
        @test Seasons(A = Int8(12), B = UInt8.(1:11)) == Seasons(A = 12, B = 1:11)
        # the order of the groups is the order of the levels
        @test four != Seasons(MAM = 3:5, DJF = (12, 1, 2), JJA = 6:8, SON = 9:11)
        @test four != Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SUMMER = 9:11)
        @test hash(four) == hash(Seasons(DJF = [2, 12, 1], MAM = 3:5, JJA = 6:8, SON = 9:11))
        # one group of the whole year is allowed, and so are twelve groups
        @test length(Seasons(YEAR = 1:12)) == 1
        @test length(Seasons(; (Symbol("m$m") => m for m in 1:12)...)) == 12
        # the broadcast treats the seasons as one value
        @test season_of_index.(four, [1, 100, 366]) == [1, 2, 1]
    end

    @testset "months are validated" begin
        msg = message(() -> Seasons(DJF = (12, 1, 2), MAM = 3:5, SON = 9:11))
        @test occursin("months 6, 7, 8 are in no group", msg) && occursin("exactly once", msg)
        @test occursin("month 12 is in no group", message(() -> Seasons(A = 1:11)))
        msg = message(() -> Seasons(A = 1:6, B = 6:12))
        @test occursin("month 6 is in the groups :A and :B", msg)
        msg = message(() -> Seasons(A = 1:7, B = 6:12, C = 7:8))
        @test occursin("month 6 is in the groups :A and :B", msg) && occursin("month 7 is in the groups :A, :B and :C", msg)
        @test occursin("month 1 is repeated in the group :A", message(() -> Seasons(A = (1, 1), B = 2:12)))
        # missing and duplicated at once are both named
        msg = message(() -> Seasons(A = 1:5, B = 5:7))
        @test occursin("month 5 is in the groups", msg) && occursin("months 8, 9, 10, 11, 12 are in no group", msg)
        for bad in (0, 13, -1, 100)
            msg = message(() -> Seasons(A = 1:12, B = bad))
            @test occursin("must be in 1:12, got $bad", msg) && occursin(":B", msg)
        end
        @test occursin("got 0, 13", message(() -> Seasons(A = (0, 1, 13), B = 2:12)))
        @test occursin("at least one group", message(() -> Seasons()))
        @test occursin("at least one group", message(() -> Seasons(NamedTuple())))
        @test occursin("group :A of Seasons has no months", message(() -> Seasons(A = (), B = 1:12)))
        @test occursin("group :A of Seasons has no months", message(() -> Seasons(A = Int[], B = 1:12)))
        for bad in (1.5, 2.0, "3", :mar, true, nothing, missing, (1, 2.0), (1, true), [1, "2"], 1:0.5:3, Set([1, 2]))
            @test_throws ArgumentError Seasons(A = bad, B = 3:12)
        end
        @test occursin("month or a tuple, vector or range", message(() -> Seasons(A = "winter", B = 1:12)))
        # the positional form of the reserved stub names the fix
        @test occursin("named groups", message(() -> Seasons(1:3)))
        @test occursin("named groups", message(() -> Seasons([1:100])))
        # data that does not describe seasons cannot be built
        @test_throws ArgumentError B.Seasons((:A,), ntuple(_ -> 2, 12))        # group 2 does not exist
        @test_throws ArgumentError B.Seasons((:A, :B), ntuple(_ -> 1, 12))     # B is empty
        @test_throws ArgumentError B.Seasons((:A, :A), ntuple(m -> 1 + (m > 6), 12))
        @test_throws ArgumentError B.Seasons((), ntuple(_ -> 1, 12))
    end

    @testset "the level of a period index" begin
        # the whole 366-day index, by the length of each month
        @test [season_of_index(four, t) for t in 1:366] ==
              vcat((fill(l, n) for (l, n) in zip([1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1], month_lengths))...)
        # DJF wraps the year
        @test season_of_index(four, 1) == 1 && season_of_index(four, 59) == 1
        @test season_of_index(four, 335) == 4 && season_of_index(four, 336) == 1 && season_of_index(four, 366) == 1
        # 29 February is t = 60 and belongs to the group of February
        @test season_of_index(four, 60) == season_of_index(four, 59) == 1
        feb = Seasons(FEB = 2, REST = [1; 3:12])
        @test [season_of_index(feb, t) for t in (31, 32, 59, 60, 61)] == [2, 1, 1, 1, 2]
        @test count(==(1), season_of_index.(feb, 1:366)) == 29
        # the groups follow the dates of a leap year (period index = day of the year)
        for d in Date(2004, 1, 1):Day(1):Date(2004, 12, 31)
            @test season_of_index(four, dayofyear(d)) == (month(d) in (12, 1, 2) ? 1 : month(d) in 3:5 ? 2 : month(d) in 6:8 ? 3 : 4)
        end
        # a group of scattered months, and a single group
        @test all(season_of_index(odd, t) == (B.month_of_index(t) in (1, 6, 12) ? 1 : 2) for t in 1:366)
        @test all(==(1), season_of_index.(Seasons(YEAR = 1:12), 1:366))
        # outside the index
        for t in (0, -1, 367, 1000)
            @test_throws ArgumentError season_of_index(four, t)
        end
        @test_throws MethodError season_of_index(four, 1.0)
        @test season_of_index(four, UInt16(60)) == 1
    end

    @testset "season_basis of Seasons and Monthly()" begin
        b = season_basis(four)
        @test SPSM.nbasis(b) == 4
        X = SPSM.design_matrix(b, 1:366)
        @test size(X) == (366, 4) && all(x -> x == 0 || x == 1, X)
        @test all(sum(X; dims = 2) .== 1)                                   # one-hot
        @test [findfirst(==(1), X[t, :]) for t in 1:366] == season_of_index.(four, 1:366)
        @test X[60, :] == X[59, :] == [1, 0, 0, 0] && X[366, :] == [1, 0, 0, 0] && X[1, :] == [1, 0, 0, 0]
        @test X[61, :] == [0, 1, 0, 0] && X[335, :] == [0, 0, 0, 1]
        @test vec(sum(X; dims = 1)) == [31 + 29 + 31, 31 + 30 + 31, 30 + 31 + 31, 30 + 31 + 30]
        @test vec(sum(SPSM.design_matrix(season_basis(odd), 1:366); dims = 1)) == [31 + 30 + 31, 366 - (31 + 30 + 31)]
        # equal seasons give equal bases, different ones do not
        @test season_basis(four) == season_basis(Seasons(DJF = [2, 12, 1], MAM = 3:5, JJA = 6:8, SON = 9:11))
        @test hash(season_basis(four)) == hash(season_basis(Seasons(DJF = [2, 12, 1], MAM = 3:5, JJA = 6:8, SON = 9:11)))
        @test season_basis(four) != season_basis(Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON2 = 9:11))
        @test season_basis(four) != season_basis(Seasons(MAM = 3:5, DJF = (12, 1, 2), JJA = 6:8, SON = 9:11))
        @test season_basis(four) == season_basis(four, 366)
        # any subset or order of the period indices
        @test SPSM.design_matrix(b, [366, 60, 150]) == [1 0 0 0; 1 0 0 0; 0 1 0 0]
        # Monthly()
        m = season_basis(B.Monthly())
        @test SPSM.nbasis(m) == 12 && m == season_basis(B.Monthly(), 366)
        Xm = SPSM.design_matrix(m, 1:366)
        @test [findfirst(==(1), Xm[t, :]) for t in 1:366] == B.month_of_index.(1:366)
        @test all(sum(Xm; dims = 2) .== 1) && vec(sum(Xm; dims = 1)) == month_lengths
        # twelve groups of one month each is Monthly()
        @test SPSM.design_matrix(season_basis(Seasons(; (Symbol("m$m") => m for m in 1:12)...)), 1:366) == Xm
        # the 366-day index only
        for T in (365, 367, 12, 1)
            @test occursin("must be 366, got $T", message(() -> season_basis(four, T)))
            @test occursin("must be 366, got $T", message(() -> season_basis(B.Monthly(), T)))
        end
    end

    @testset "season_basis of the other season values" begin
        # an integer is the trigonometric basis of the other blocks, and degree 0 the constant
        for d in (0, 1, 2, 5)
            @test season_basis(d) == B._trig(366, d)
            @test SPSM.design_matrix(season_basis(d), 1:366) == SPSM.design_matrix(B._trig(366, d), 1:366)
        end
        @test season_basis(0) == SPSM.ConstantBasis()
        @test SPSM.nbasis(season_basis(3)) == 7
        @test season_basis(2, 365) == B._trig(365, 2) && season_basis(Int8(2)) == season_basis(2)
        @test season_basis(2, 365) != season_basis(2)
        @test_throws ArgumentError season_basis(-1)
        @test occursin("at least 0", message(() -> season_basis(-1)))
        @test occursin("must be an integer", message(() -> season_basis(true)))
        # a basis is returned as it is, for any T
        spline_ = SPSM.CyclicBSplineBasis(366, 8)
        for basis in (SPSM.ConstantBasis(), SPSM.TrigBasis(366, 3), spline_,
                      SPSM.IndicatorBasis(B.month_of_index, 1:12), SPSM.TrigBasis(366, 1) + SPSM.IndicatorBasis(identity, 1:2))
            @test season_basis(basis) === basis && season_basis(basis, 100) === basis
        end
        # a NamedTuple maps over its values
        spline = SPSM.CyclicBSplineBasis(366, 8)
        nt = season_basis((μ = 2, ρ = 0, σ = four, w = B.Monthly(), c = spline))
        @test keys(nt) == (:μ, :ρ, :σ, :w, :c)
        @test nt.μ == B._trig(366, 2) && nt.ρ == SPSM.ConstantBasis() && nt.σ == season_basis(four)
        @test nt.w == season_basis(B.Monthly()) && nt.c === spline
        @test season_basis((a = 1,), 365) == (a = B._trig(365, 1),)
        @test season_basis(NamedTuple()) == NamedTuple()
        @test_throws ArgumentError season_basis((a = four,), 365)
        @test_throws ArgumentError season_basis((a = 1, b = :nope))
        # everything else lists what is accepted
        for bad in (:monthly, "Monthly", 1.0, 2.5, nothing, missing, [1, 2], (1, 2), 1:3, sin, Seasons, B.Monthly)
            msg = message(() -> season_basis(bad))
            @test occursin("Seasons(...)", msg) && occursin("Monthly()", msg) && occursin("basis", msg) &&
                  occursin("integer degree", msg)
        end
    end

    @testset "show and ==" begin
        roundtrip(x) = Core.eval(SeasonsEval, Meta.parse(repr(x)))
        @test repr(four) == "Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)"
        examples = Any[four, Seasons(YEAR = 1:12), Seasons(A = 4, B = [1:3; 5:12]), Seasons(A = (1, 6), B = (7:12..., 2:5...)),
            Seasons(A = (12, 1), B = 2:11), Seasons(NOV = (11, 12, 1, 2), MAR = 3:10), Seasons(; (Symbol("m$m") => m for m in 1:12)...),
            Seasons(A = [12, 1, 5], B = [2:4; 6:11]), Seasons(; (Symbol("a b") => 1:6, :c => 7:12)...),
            Seasons(solver = 1:6, additional_loss = 7:12), Seasons(DJF = (12, 1, 2), REST = 3:11)]
        for s in examples
            @test roundtrip(s) == s && hash(roundtrip(s)) == hash(s)
            @test roundtrip(s) isa Seasons && repr(roundtrip(s)) == repr(s)
        end
        # a group that wraps the year is printed from its first month
        @test repr(Seasons(A = (1, 2, 12), B = 3:11)) == "Seasons(A = (12, 1, 2), B = 3:11)"
        @test repr(Seasons(A = [12, 1, 5], B = [2:4; 6:11])) == "Seasons(A = (12, 1, 5), B = (2, 3, 4, 6, 7, 8, 9, 10, 11))"
        @test repr(Seasons(A = 4, B = [1:3; 5:12])) == "Seasons(A = 4, B = (5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3))"
        @test repr(Seasons(YEAR = 1:12)) == "Seasons(YEAR = 1:12)" && repr(Seasons(YEAR = 12:-1:1)) == "Seasons(YEAR = 1:12)"
        @test repr(Seasons(A = 1:6, B = 7:12)) == "Seasons(A = 1:6, B = 7:12)"
        # the basis prints the seasons it was built from
        @test occursin(repr(four), repr(season_basis(four))) && startswith(repr(season_basis(four)), "IndicatorBasis(")
        # == and hash are field by field
        @test four == four && four != Seasons(YEAR = 1:12) && four != B.Monthly() && four != Rain()
        @test Set([four, Seasons(DJF = [2, 12, 1], MAM = 3:5, JJA = 6:8, SON = 9:11), Seasons(YEAR = 1:12)]) ==
              Set([four, Seasons(YEAR = 1:12)])
    end

    @testset "persistence" begin
        plain_roundtrip(x) = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x))))
        for s in (four, Seasons(YEAR = 1:12), Seasons(A = (12, 1), B = 2:11), Seasons(; (Symbol("m$m") => m for m in 1:12)...),
                  Seasons(; (Symbol("a b") => 1:6, :c => 7:12)...))
            @test plain_roundtrip(s) == s && plain_roundtrip(s) isa Seasons
            @test repr(plain_roundtrip(s)) == repr(s)
        end
        tree = SWGC.to_plain(four)
        @test tree["_type"] == "StochasticWeatherGeneratorsBlocks.Seasons" && tree["_package"] == "StochasticWeatherGeneratorsBlocks"
        # inside a tuple or a NamedTuple, as the season of a model
        @test plain_roundtrip((season = four, other = 2)) == (season = four, other = 2)
        @test plain_roundtrip((four, B.Monthly(), 3)) == (four, B.Monthly(), 3)
        # a file whose groups do not match its months is refused
        bad = SWGC.to_plain(four)
        bad["fields"]["level"]["data"][1] = 9
        err = try SWGC.from_plain(JSON.parse(JSON.json(bad))); nothing catch e; e end
        @test err isa ArgumentError && occursin("with no empty group", err.msg)
        gone = SWGC.to_plain(four)
        delete!(gone["fields"], "level")
        err = try SWGC.from_plain(JSON.parse(JSON.json(gone))); nothing catch e; e end
        @test err isa ArgumentError && occursin("lacks fields level", err.msg)
    end

    @testset "the blocks still refuse Seasons" begin
        s = Seasons(A = 1:6, B = 7:12)
        refused = [
            "Occurrence" => () -> Occurrence(season = s), "Mixture" => () -> Mixture(Exponential, 2; season = s),
            "Variable" => () -> Temperature(season = s),
            "Difference" => () -> Difference(:TX; season = s), "Regimes" => () -> Regimes(season = s),
            "Seasonal" => () -> Seasonal(Gamma; season = s), "_bases" => () -> B._bases(s, (:μ,), 366),
            "_check_season" => () -> B._check_season(s, "a block"),
            "_check_season with names" => () -> B._check_season(s, "a block"; names = (:μ,), monthly = true),
        ]
        for (name, f) in refused
            err = try f(); nothing catch e; e end
            @test err isa ArgumentError
            err isa ArgumentError && @test occursin("not available", err.msg)
        end
        # a NamedTuple of seasons is still not a NamedTuple of degrees
        @test_throws ArgumentError Temperature(season = (μ = s, ρ = 1, σ = 1))
        # the message shows the value
        @test occursin(repr(s), message(() -> Occurrence(season = s)))
        # the accepted season values are unchanged
        @test Occurrence(season = 2).season == 2 && Occurrence(season = B.Monthly()).season isa B.Monthly
        @test B._check_season(3, "a block") == 3 && B._check_season((μ = 1, ρ = 2), "a block"; names = (:μ, :ρ)) == (μ = 1, ρ = 2)
    end
end
