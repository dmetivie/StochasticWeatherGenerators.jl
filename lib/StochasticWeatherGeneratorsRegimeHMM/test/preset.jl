# The RegimeHMM class without fitting: construction, copy with overrides, the default block of each kind, show, persistence.

module ShowEnv
using StochasticWeatherGeneratorsRegimeHMM, StochasticWeatherGeneratorsBlocks, Distributions
end

# the spec printed and evaluated again in a module that has the umbrella names
show_roundtrip(x) = Base.eval(ShowEnv, Meta.parse(repr(x)))

# the same data with one variable of an unknown kind
function with_kind(wd, v, kind)
    kinds = [x === v ? kind : k for (x, k) in zip(wd.vars, wd.kinds)]
    return WeatherData(wd.dates, wd.stations, wd.vars, wd.names, kinds, wd.values, wd.sitemeta, wd.crs, wd.calendar,
        wd.datecol, wd.stationcol)
end

# a dependence of the amounts whose likelihood is composite, as the one of a spatial field fitted by pairs
struct FakeField <: B.AbstractDependence end
B.amount_dependence(::FakeField) = true
B.dependence_likelihood_kind(::FakeField) = :composite

@testset "preset" begin
    @testset "construction" begin
        a = RegimeHMM()
        @test a.regimes == Regimes(K = 4)
        @test a.blocks == (;)
        @test a.estimation == TwoStage()
        @test a.kinds == (;)
        @test a.others === :auto
        @test a.preset === :legacy

        @test RegimeHMM(K = 3).regimes == Regimes(K = 3)
        @test RegimeHMM(K = 2:5).regimes == Regimes(K = 2:5)
        @test RegimeHMM(regimes = NoRegimes()).regimes == NoRegimes()
        @test RegimeHMM(regimes = Regimes(K = 2, season = 2)).regimes.season == 2

        b = RegimeHMM(K = 3, RR = Rain(occurrence = Occurrence(memory = 2)), TX = Temperature(), kinds = (WIND = :positive,))
        @test keys(b.blocks) == (:RR, :TX)
        @test b.blocks.RR.occurrence.memory == 2
        @test b.kinds == (WIND = :positive,)

        @test RegimeHMM(RR = Rain(), others = :ignore).others === :ignore
    end

    @testset "construction errors" begin
        # a K range with another regime source, or K and regimes together
        @test_throws ArgumentError RegimeHMM(K = 2:3, regimes = NoRegimes())
        @test_throws ArgumentError RegimeHMM(K = 3, regimes = Regimes(K = 3))
        err = try RegimeHMM(K = 2, regimes = NoRegimes()) catch e e end
        @test occursin("not both", sprint(showerror, err))
        # K = 1 is the absence of regimes
        err = try RegimeHMM(K = 1) catch e e end
        @test err isa ArgumentError && occursin("NoRegimes", err.msg)
        @test_throws ArgumentError RegimeHMM(K = 0)
        @test_throws ArgumentError RegimeHMM(K = 2.5)
        @test_throws ArgumentError RegimeHMM(K = 3:2)
        @test_throws ArgumentError RegimeHMM(K = 1:3)
        # wrong types
        @test_throws ArgumentError RegimeHMM(regimes = 4)
        @test_throws ArgumentError RegimeHMM(regimes = Rain())
        @test_throws ArgumentError RegimeHMM(estimation = :twostage)
        @test_throws ArgumentError RegimeHMM(RR = Normal)
        @test_throws ArgumentError RegimeHMM(TX = 3)
        @test_throws ArgumentError RegimeHMM(foo = 1)
        @test_throws ArgumentError RegimeHMM(kinds = (WIND = "positive",))
        @test_throws ArgumentError RegimeHMM(kinds = [:positive])
        # others
        @test_throws ArgumentError RegimeHMM(others = :drop)
        err = try RegimeHMM(others = :ignore) catch e e end
        @test err isa ArgumentError && occursin("declare one", err.msg)
        @test_throws ArgumentError RegimeHMM(RegimeHMM(RR = Rain()); others = :ignore, RR = 3)
    end

    @testset "preset" begin
        @test RegimeHMM(preset = :legacy).preset === :legacy
        for p in (:modern, :Legacy, :default)
            err = try RegimeHMM(preset = p) catch e e end
            @test err isa ArgumentError
            @test occursin("preset = :$p", err.msg) && occursin("not available", err.msg) && occursin(":legacy", err.msg)
        end
        @test_throws ArgumentError RegimeHMM(preset = "legacy")
        @test_throws ArgumentError RegimeHMM(RegimeHMM(); preset = :modern)
    end

    @testset "copy with overrides" begin
        base = RegimeHMM(K = 3, RR = Rain(), TX = Temperature(), kinds = (W = :positive,))
        @test RegimeHMM(base) == base

        c = RegimeHMM(base; K = 5)
        @test c.regimes == Regimes(K = 5)
        @test c.blocks == base.blocks && c.kinds == base.kinds
        @test base.regimes == Regimes(K = 3)

        c = RegimeHMM(base; regimes = NoRegimes())
        @test c.regimes == NoRegimes() && c.blocks == base.blocks
        @test_throws ArgumentError RegimeHMM(base; K = 2, regimes = NoRegimes())
        @test RegimeHMM(base; K = 2:4).regimes == Regimes(K = 2:4)

        # blocks merge by name: replaced in place, new ones appended
        c = RegimeHMM(base; TX = Temperature(season = 2), TN = Difference(:TX))
        @test keys(c.blocks) == (:RR, :TX, :TN)
        @test c.blocks.TX == Temperature(season = 2)
        @test c.blocks.RR == base.blocks.RR
        @test keys(base.blocks) == (:RR, :TX) && base.blocks.TX == Temperature()
        @test_throws ArgumentError RegimeHMM(base; TX = 3)

        @test RegimeHMM(base; others = :ignore).others === :ignore
        @test RegimeHMM(base; kinds = (V = :continuous,)).kinds == (V = :continuous,)
        @test RegimeHMM(base; estimation = TwoStage()).estimation == TwoStage()
        @test_throws ArgumentError RegimeHMM(base; preset = :modern)
        @test RegimeHMM(RegimeHMM(); K = 3) == RegimeHMM(K = 3)
        @test_throws ArgumentError RegimeHMM(RegimeHMM(); others = :ignore)
        @test RegimeHMM(RegimeHMM(); others = :ignore, RR = Rain()) == RegimeHMM(RR = Rain(), others = :ignore)
    end

    @testset "class hooks" begin
        a = RegimeHMM(K = 3, RR = Rain(), TX = Temperature(), kinds = (W = :positive,))
        @test SWGC.likelihood_kind(a) === :plugin
        @test SWGC.likelihood_kind(RegimeHMM) === :plugin
        # the kind of an instance is as weak as its blocks and its regimes
        @test SWGC.likelihood_kind(RegimeHMM(regimes = Regimes(K = 2), RR = Rain(copula = FakeField()))) === :composite
        @test SWGC.likelihood_kind(RegimeHMM(regimes = NoRegimes(), RR = Rain(copula = FakeField()))) === :composite
        @test SWGC.likelihood_kind(RegimeHMM(regimes = Regimes(K = 2, emission = Spatial()), RR = Rain())) === :mc_noisy
        @test SWGC.likelihood_kind(RegimeHMM(regimes = NoRegimes(), RR = Rain())) === :plugin
        @test SWGC.likelihood_kind(RegimeHMM(regimes = NoRegimes())) === :plugin
        @test SWGC.likelihood_kind(RegimeHMM(K = 2, RR = Rain(copula = nothing), TX = Temperature())) === :plugin
        @test SWGC.declared_kinds(a) == (W = :positive,)
        @test SWGC.declared_kinds(RegimeHMM()) == (;)
        @test SWGC.timestep(a) == Day(1)
        @test SWGC.capabilities(a) == (regimes = true,)
        @test SWGC.capabilities(RegimeHMM(regimes = NoRegimes())) == (regimes = false,)
        @test SWGC.regime_source(a) == Regimes(K = 3)
        @test a isa B.AbstractProductClass && a isa SWGC.AbstractGenerator

        @test B.product(a) == ProductGenerator(Regimes(K = 3); RR = Rain(), TX = Temperature())
        @test expand(a) == B.product(a)
        @test B.product(RegimeHMM(regimes = NoRegimes(), estimation = TwoStage())) == ProductGenerator(NoRegimes())

        r = B.with_regimes(a, Regimes(K = 2))
        @test r isa RegimeHMM && r.regimes == Regimes(K = 2) && r.blocks == a.blocks && r.kinds == a.kinds
        @test B.with_regimes(a, NoRegimes()).regimes == NoRegimes()

        # every variable is requested unless others = :ignore
        @test SWGC.requested_variables(a) === nothing
        @test SWGC.requested_variables(RegimeHMM(RR = Rain(), TX = Temperature(), others = :ignore)) == [:RR, :TX]
        @test SWGC.requested_variables(RegimeHMM(RR = Rain(), TN = Difference(:TX), others = :ignore)) == [:RR, :TN, :TX]
        @test SWGC.requested_variables(RegimeHMM(TX = Temperature(), TN = Difference(:TX), others = :ignore)) == [:TX, :TN]
    end

    @testset "default block of each kind" begin
        wd = toy_data(:RR, :TX, :TN, :QQ, :ETPP, :FG, :A, :B; kinds = (A = :positive, B = :continuous))
        @test SWGC.kinds(wd) == (RR = :rain, TX = :temperature, TN = :lower_temperature, QQ = :radiation,
            ETPP = :evapotranspiration, FG = :wind, A = :positive, B = :continuous)
        r = SWGC.resolve(RegimeHMM(regimes = NoRegimes()), wd)
        @test r isa RegimeHMM
        @test keys(r.blocks) == (:RR, :TX, :TN, :QQ, :ETPP, :FG, :A, :B)
        @test r.blocks.RR == Rain()
        @test r.blocks.TX == Temperature()
        @test r.blocks.TN == Difference(:TX, Gamma)
        for v in (:QQ, :ETPP, :FG, :A)
            @test r.blocks[v] == Variable(Normal; dynamics = AR1(), clip = 0.0)
            @test r.blocks[v].clip === 0.0
        end
        @test r.blocks.B == Variable(Normal; dynamics = AR1())
        @test r.blocks.B.clip === nothing
        @test r.blocks.B == Temperature()
        # resolving keeps the other fields and is idempotent
        @test r.regimes == NoRegimes() && r.kinds == (;) && r.others === :auto && r.preset === :legacy
        @test SWGC.resolve(r, wd) == r
        # the resolved class lowers to the product engine
        @test B.product(r) == ProductGenerator(NoRegimes(); r.blocks...)

        # a learned regime source with a rain variable
        r = SWGC.resolve(RegimeHMM(K = 3), wd)
        @test r.regimes == Regimes(K = 3) && r.blocks.RR == Rain()
    end

    @testset "blocks follow the order of the data" begin
        wd = toy_data(:RR, :TX, :QQ)
        r = SWGC.resolve(RegimeHMM(QQ = Temperature(season = 2), RR = Rain(), TX = Temperature(), regimes = NoRegimes()), wd)
        @test keys(r.blocks) == (:RR, :TX, :QQ)
        @test r.blocks.QQ == Temperature(season = 2)
        # user blocks are kept as given, whatever the kind
        r = SWGC.resolve(RegimeHMM(RR = Rain(amount = nothing), TX = Variable(Normal; clip = 5.0), regimes = NoRegimes()), wd)
        @test r.blocks.RR == Rain(amount = nothing)
        @test r.blocks.TX == Variable(Normal; clip = 5.0)
        @test r.blocks.QQ == Variable(Normal; dynamics = AR1(), clip = 0.0)
    end

    @testset "Difference needs exactly one temperature" begin
        # TN without TX is a temperature
        r = SWGC.resolve(RegimeHMM(regimes = NoRegimes()), toy_data(:RR, :TN))
        @test r.blocks.TN == Temperature()
        r = SWGC.resolve(RegimeHMM(regimes = NoRegimes()), toy_data(:TN))
        @test r.blocks.TN == Temperature()
        # TN with TX is the difference to it, in any column order
        r = SWGC.resolve(RegimeHMM(regimes = NoRegimes()), toy_data(:TN, :TX))
        @test keys(r.blocks) == (:TN, :TX)
        @test r.blocks.TN == Difference(:TX) && r.blocks.TX == Temperature()
        # the parent has its own block, which may be declared
        r = SWGC.resolve(RegimeHMM(TX = Temperature(season = 2), regimes = NoRegimes()), toy_data(:TX, :TN))
        @test r.blocks.TN == Difference(:TX) && r.blocks.TX == Temperature(season = 2)
        # two temperatures: TN is not the difference to either
        r = SWGC.resolve(RegimeHMM(regimes = NoRegimes(), kinds = (T2 = :temperature,)), toy_data(:TX, :TN, :T2; kinds = (T2 = :temperature,)))
        @test r.blocks.TN == Temperature() && r.blocks.T2 == Temperature()
        # no temperature
        r = SWGC.resolve(RegimeHMM(regimes = NoRegimes()), toy_data(:TN, :QQ))
        @test r.blocks.TN == Temperature()
        # a declared Difference is kept
        r = SWGC.resolve(RegimeHMM(TN = Difference(:TX, Gamma; season = 2), regimes = NoRegimes()), toy_data(:TX, :TN))
        @test r.blocks.TN == Difference(:TX; season = 2)
        # a parent that no block produces is an engine error
        @test_throws ArgumentError SWGC.resolve(RegimeHMM(TN = Difference(:TX), regimes = NoRegimes()), toy_data(:TN, :QQ))
    end

    @testset "others = :ignore" begin
        wd = toy_data(:RR, :TX, :TN, :QQ)
        r = SWGC.resolve(RegimeHMM(RR = Rain(), TX = Temperature(season = 2), others = :ignore), wd)
        @test keys(r.blocks) == (:RR, :TX)
        @test r.others === :ignore
        # the parent of a block is kept, with its default block
        r = SWGC.resolve(RegimeHMM(TN = Difference(:TX), regimes = NoRegimes(), others = :ignore), wd)
        @test keys(r.blocks) == (:TX, :TN)
        @test r.blocks.TX == Temperature() && r.blocks.TN == Difference(:TX)
        # the same on the data that requested_variables selects
        a = RegimeHMM(TN = Difference(:TX), regimes = NoRegimes(), others = :ignore)
        sel = WeatherData(wd.dates, wd.stations, [:TX, :TN], [:TX, :TN], [:temperature, :lower_temperature],
            wd.values[2:3], wd.sitemeta, wd.crs, wd.calendar, wd.datecol, wd.stationcol)
        @test keys(SWGC.resolve(a, sel).blocks) == (:TX, :TN)
        # nothing else is fitted
        @test keys(SWGC.resolve(RegimeHMM(RR = Rain(), others = :ignore), wd).blocks) == (:RR,)
        # a block for a variable absent from the data
        @test_throws ArgumentError SWGC.resolve(RegimeHMM(RR = Rain(), WIND = Temperature(), others = :ignore), wd)
    end

    @testset "kinds without a default block" begin
        # :custom needs a block
        wd = toy_data(:RR, :X; kinds = (X = :custom,))
        err = try SWGC.resolve(RegimeHMM(regimes = NoRegimes()), wd) catch e e end
        @test err isa ArgumentError && err.msg == "declare a block: RegimeHMM(X = …)"
        r = SWGC.resolve(RegimeHMM(X = Variable(Normal), regimes = NoRegimes()), wd)
        @test r.blocks.X == Variable(Normal) && r.blocks.RR == Rain()
        # with others = :ignore the custom variable is not fitted
        r = SWGC.resolve(RegimeHMM(RR = Rain(), others = :ignore), wd)
        @test keys(r.blocks) == (:RR,)

        # an unknown kind
        wd2 = with_kind(toy_data(:RR, :TX), :TX, :foo)
        err = try SWGC.resolve(RegimeHMM(regimes = NoRegimes()), wd2) catch e e end
        @test err isa ArgumentError && occursin(":foo", err.msg) && occursin("RegimeHMM(TX = …)", err.msg)
        r = SWGC.resolve(RegimeHMM(TX = Temperature(), regimes = NoRegimes()), wd2)
        @test r.blocks.TX == Temperature()
    end

    @testset "validation by the engine" begin
        wd = toy_data(:RR, :TX)
        # a block for a variable absent from the data
        err = try SWGC.resolve(RegimeHMM(WIND = Temperature(), regimes = NoRegimes()), wd) catch e e end
        @test err isa ArgumentError && occursin("no column WIND", err.msg) && occursin("RR, TX", err.msg)
        # a block keyed by an alias of a variable of the data names the canonical key
        err = try SWGC.resolve(RegimeHMM(TMAX = Temperature(), regimes = NoRegimes()), wd) catch e e end
        @test err isa ArgumentError && occursin("TMAX is TX here: name the block TX = …", err.msg) && !occursin("no column", err.msg)
        walias = WeatherData((TMAX = 10 .+ rand(Xoshiro(1), 2, 10), PRCP = rand(Xoshiro(2), 2, 10)), Date(2001, 1, 1):Day(1):Date(2001, 1, 10))
        err = try SWGC.resolve(RegimeHMM(TMAX = Temperature(), regimes = NoRegimes()), walias) catch e e end   # the column is named TMAX
        @test err isa ArgumentError && occursin("TMAX is TX here", err.msg)
        @test keys(SWGC.resolve(RegimeHMM(TX = Temperature(), regimes = NoRegimes()), walias).blocks) == (:TX, :RR)
        err = try SWGC.resolve(RegimeHMM(PET = Temperature(), regimes = NoRegimes()), wd) catch e e end   # an alias of a variable not in the data
        @test err isa ArgumentError && occursin("no column PET", err.msg)
        # learned regimes need one rain block
        err = try SWGC.resolve(RegimeHMM(K = 3), toy_data(:TX, :QQ)) catch e e end
        @test err isa ArgumentError && occursin("Rain", err.msg)
        @test SWGC.resolve(RegimeHMM(regimes = NoRegimes()), toy_data(:TX, :QQ)) isa RegimeHMM
        err = try SWGC.resolve(RegimeHMM(K = 3), toy_data(:RR, :R2; kinds = (R2 = :rain,))) catch e e end
        @test err isa ArgumentError && occursin("exactly one Rain", err.msg)
        @test_throws ArgumentError SWGC.resolve(RegimeHMM(regimes = Regimes(ref_station = 3)), wd)
        # a K range cannot be combined with an additional loss
        loss(phi, θ, p) = 0.0
        a = RegimeHMM(regimes = Regimes(K = 2:3, additional_loss = loss))
        err = try SWGC.resolve(a, wd) catch e e end
        @test err isa ArgumentError && occursin("additional_loss", err.msg) && occursin("BIC", err.msg)
        @test SWGC.resolve(RegimeHMM(regimes = Regimes(K = 2, additional_loss = loss)), wd) isa RegimeHMM
        if isdefined(SPSM, :RidgePenalty)
            a = RegimeHMM(regimes = Regimes(K = 2:3, additional_loss = SPSM.RidgePenalty(1.0)))
            @test_throws ArgumentError SWGC.resolve(a, wd)
        end
        # the default Occurrence copula needs one regime, so a rain copula by regime resolves with K regimes
        r = SWGC.resolve(RegimeHMM(K = 3), wd)
        @test r.blocks.RR == Rain()
    end

    @testset "frozen regimes" begin
        dts = collect(Date(2001, 1, 1):Day(1):Date(2001, 1, 10))
        hmm = SPSM.SmoothARPeriodicHMM(2, 2, 366; memory = 1, season = (A = 1, B = 1))
        frozen = Regimes(hmm, (DATE = dts, z = [1, 2, 2, 1, 1, 2, 1, 2, 2, 1]))
        a = RegimeHMM(regimes = frozen)
        @test a.regimes === frozen
        @test SWGC.capabilities(a) == (regimes = true,)
        r = SWGC.resolve(a, toy_data(:RR, :TX))
        @test r.regimes === frozen && keys(r.blocks) == (:RR, :TX)
        # a K range with frozen regimes is a mistake
        @test_throws ArgumentError RegimeHMM(K = 2:3, regimes = frozen)
        @test_throws ArgumentError RegimeHMM(a; K = 2:3, regimes = frozen)
        @test RegimeHMM(a; K = 2:3).regimes == Regimes(K = 2:3)
        # the frozen regimes of a copy are the same object
        @test RegimeHMM(a; RR = Rain()).regimes === frozen
    end

    @testset "show" begin
        @test repr(RegimeHMM()) == "RegimeHMM()"
        @test sprint(show, MIME"text/plain"(), RegimeHMM()) == "RegimeHMM()  # blocks chosen from your columns at fit time"
        @test repr(RegimeHMM(K = 3)) == "RegimeHMM(regimes = Regimes(K = 3))"
        @test repr(RegimeHMM(K = 2:5)) == "RegimeHMM(regimes = Regimes(K = 2:5))"
        @test repr(RegimeHMM(regimes = NoRegimes())) == "RegimeHMM(regimes = NoRegimes())"
        @test repr(RegimeHMM(kinds = (WIND = :positive,))) == "RegimeHMM(kinds = (WIND = :positive,))"
        @test repr(RegimeHMM(RR = Rain(), others = :ignore)) == "RegimeHMM(regimes = Regimes(), others = :ignore, RR = Rain())"
        # a resolved class prints its blocks, without the note
        r = SWGC.resolve(RegimeHMM(regimes = NoRegimes()), toy_data(:TN, :TX, :QQ, :RR))
        @test repr(r) == "RegimeHMM(regimes = NoRegimes(), TN = Difference(:TX), TX = Temperature(), " *
                         "QQ = Variable(Normal; clip = 0.0), RR = Rain())"
        @test sprint(show, MIME"text/plain"(), r) == repr(r)
        @test !occursin("#", repr(RegimeHMM(RR = Rain())))
        # printed inside a collection, the closing bracket stays code
        @test endswith(repr([RegimeHMM()]), "[RegimeHMM()]")
        @test sprint(print, RegimeHMM(K = 3)) == repr(RegimeHMM(K = 3))
    end

    @testset "show round trip" begin
        wd = toy_data(:RR, :TX, :TN, :QQ, :ETPP)
        specs = Any[RegimeHMM(), RegimeHMM(K = 3), RegimeHMM(K = 2:5), RegimeHMM(regimes = NoRegimes()),
            RegimeHMM(regimes = Regimes(K = 3, season = 2, em = (maxiter = 100, tol = 1e-4, robust = false))),
            RegimeHMM(kinds = (WIND = :positive, X = :custom)), RegimeHMM(RR = Rain(), TX = Temperature(), others = :ignore),
            RegimeHMM(K = 2, RR = Rain(occurrence = Occurrence(memory = 2, from = :data), amount = Mixture(Gamma, 3)),
                TX = Temperature(season = 2), TN = Difference(:TX; season = 2), QQ = Variable(Normal; clip = 0.0, season = 3)),
            RegimeHMM(RR = Rain(amount = nothing, copula = nothing), TX = Temperature(copula = nothing)),
            RegimeHMM(RegimeHMM(K = 3, RR = Rain()); TX = Temperature(), K = 4),
            SWGC.resolve(RegimeHMM(), wd), SWGC.resolve(RegimeHMM(K = 2, others = :ignore, RR = Rain()), wd)]
        for s in specs
            @test show_roundtrip(s) == s
            @test hash(show_roundtrip(s)) == hash(s)
        end
    end

    @testset "equality" begin
        a = RegimeHMM(K = 3, RR = Rain())
        @test a == RegimeHMM(K = 3, RR = Rain())
        @test hash(a) == hash(RegimeHMM(K = 3, RR = Rain()))
        for b in (RegimeHMM(K = 4, RR = Rain()), RegimeHMM(K = 3, RR = Rain(amount = nothing)), RegimeHMM(K = 3),
            RegimeHMM(K = 3, RR = Rain(), kinds = (W = :positive,)), RegimeHMM(K = 3, RR = Rain(), others = :ignore),
            RegimeHMM(K = 3, RR = Rain(), TX = Temperature()), RegimeHMM(regimes = NoRegimes(), RR = Rain()))
            @test a != b
        end
    end

    @testset "persistence of the spec" begin
        wd = toy_data(:RR, :TX, :TN)
        specs = Any[RegimeHMM(), RegimeHMM(K = 2:5, kinds = (WIND = :positive,)),
            RegimeHMM(regimes = NoRegimes(), RR = Rain(), TX = Temperature(season = 2), others = :ignore),
            RegimeHMM(K = 3, RR = Rain(amount = Mixture(Exponential, Gamma)), TN = Difference(:TX)),
            SWGC.resolve(RegimeHMM(K = 3), wd)]
        for a in specs
            tree = SWGC.to_plain(a)
            @test tree["_type"] == "StochasticWeatherGeneratorsRegimeHMM.RegimeHMM"
            @test SWGC.from_plain(tree) == a
            text = JSON.json(tree)
            @test SWGC.from_plain(JSON.parse(text)) == a
        end
        # the frozen regimes of an external HMM are written with the spec
        dts = collect(Date(2001, 1, 1):Day(1):Date(2001, 1, 10))
        hmm = SPSM.SmoothARPeriodicHMM(2, 2, 366; memory = 1, season = (A = 1, B = 1))
        frozen = Regimes(hmm, (DATE = dts, z = [1, 2, 2, 1, 1, 2, 1, 2, 2, 1]))
        a = RegimeHMM(regimes = frozen, RR = Rain())
        back = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(a))))
        @test back isa RegimeHMM && back.blocks == a.blocks
        @test back.regimes.path == frozen.path && back.regimes.dates == frozen.dates
        # a user additional_loss function cannot be written, before anything is
        loss(phi, θ, p) = 0.0
        @test_throws ArgumentError SWGC.to_plain(RegimeHMM(regimes = Regimes(additional_loss = loss)))
        @test_throws ArgumentError SWGC.to_plain(RegimeHMM(TX = Temperature(additional_loss = loss)))
        # a saved file that lacks a field
        tree = SWGC.to_plain(RegimeHMM(RR = Rain()))
        delete!(tree["fields"], "preset")
        err = try SWGC.from_plain(tree) catch e e end
        @test err isa ArgumentError && occursin("preset", err.msg)
        # a preset this version does not know
        tree = SWGC.to_plain(RegimeHMM(RR = Rain()))
        tree["fields"]["preset"] = SWGC.to_plain(:modern)
        @test_throws ArgumentError SWGC.from_plain(tree)
    end
end
