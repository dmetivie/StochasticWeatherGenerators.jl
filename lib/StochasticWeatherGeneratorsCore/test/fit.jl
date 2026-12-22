@testset "fit and the class protocol" begin
    t = station_table(; dates = Date(2000):Day(1):Date(2001, 12, 31))
    data = WeatherData(t; verbose = false)
    w = Date(2001):Date(2001, 12, 31)
    g = fit(SeasonalClimatology(), t; window = w, seed = 1, verbose = false)

    @testset "fitted generator" begin
        @test g isa FittedGenerator{SeasonalClimatology}
        @test spec(g).window == 15 && spec(g).K == 0 && isempty(spec(g).joint)   # the spec given to `fit`
        @test dates(g) == collect(w) && stations(g) == [10, 20, 30] && variables(g) == [:TX, :TN, :RR]
        info = fitinfo(g)
        @test info.seed === UInt64(1) && info.rng_derivation == SWGC.RNG_DERIVATION
        @test info.solver == "default" && info.names == [:TX, :TN, :RR]
        @test haskey(info.versions, "julia") && haskey(info.versions, "StochasticWeatherGeneratorsCore")
        @test info.distances ≈ distances(data) && coords(g) == coords(data)
        @test SWGC.sites(g) == SWGC.sites(data) && SWGC.calendar(g) == Leap366()
        @test distances(g) === info.distances && distances(g; metric = (p, q) -> 2.0)[1, 2] == 2.0
        @test info.history.seed === UInt64(1)
        # days before the window reach the class as `past` only
        @test info.history.past_days == 366 && info.history.past_last == Date(2000, 12, 31)
        g0 = fit(SeasonalClimatology(), t; seed = 1, verbose = false)
        @test fitinfo(g0).history.past_days == 0 && dates(g0) == dates(data)
        @test fit(SeasonalClimatology(), data; window = w, seed = 1).params.components[1].μ == g.params.components[1].μ
        @test fitinfo(fit(SeasonalClimatology(), t; window = w, verbose = false)).seed isa UInt64
        @test fitinfo(fit(SeasonalClimatology(), t; window = w, seed = -1, verbose = false)).seed == typemax(UInt64)
        @test_throws "Bool" fit(SeasonalClimatology(), t; seed = true, verbose = false)
        @test sprint(show, MIME"text/plain"(), g) isa String && occursin("SeasonalClimatology", sprint(show, g))
        @test_throws "outside the data" fit(SeasonalClimatology(), t; window = Date(1999):Date(2000, 12, 31))
        @test_throws "window must be ≥ 0" fit(SeasonalClimatology(window = -1), t; verbose = false)
        @test_throws "joint variable QQ" fit(SeasonalClimatology(joint = ((:TX, :QQ),)), t; verbose = false)
    end

    @testset "likelihood statistics" begin
        ll, k, n = loglikelihood(g), dof(g), nobs(g)
        @test isfinite(ll) && k == 3 * 3 * 733 && n == 3 * 365 * 3
        @test bic(g) ≈ -2ll + k * log(n) && aic(g) ≈ -2ll + 2k
        @test_throws "AICc needs nobs > dof + 1 (nobs = 3285, dof = 6597)" aicc(g)
        @test loglikelihood(g; by = :components) == (climatology = ll,) && loglikelihood(g; by = :climatology) == ll
        @test bic(g; by = :components) == (climatology = bic(g),) && dof(g; by = :climatology) == k
        @test_throws "no likelihood term :block; the terms are :climatology" bic(g; by = :block)
        term(ℓ, k, n; kw...) = SWGC.LikelihoodTerm(ℓ, k, n; objective = :marginal, kw...)
        mk(terms; nobs = 100) = FittedGenerator(SeasonalClimatology(), nothing, SWGC.FitInfo(data; likelihood = terms, nobs))
        ge = mk((a = term(-10, 2, 100),))
        @test aic(ge) == 24 && bic(ge) ≈ 20 + 2log(100) && aicc(ge) ≈ 24 + 12 / 97
        # two components: each counts its own n; the total adds them
        g2 = mk((a = term(-10, 2, 100), b = term(-5, 1, 50)))
        @test loglikelihood(g2) == -15 && dof(g2) == 3 && nobs(g2) == 100 && nobs(g2; by = :b) == 50
        @test bic(g2) ≈ (20 + 2log(100)) + (10 + log(50)) && bic(g2; by = :b) ≈ 10 + log(50)
        # different objectives: no total, the components stay
        gx = mk((a = term(-10, 2, 100), b = term(-5, 1, 50; objective = :conditional)))
        @test_throws "different objectives (a: :marginal, b: :conditional); use `by = :components`" loglikelihood(gx)
        @test_throws "use `by = :components`" bic(gx)
        @test loglikelihood(gx; by = :components) == (a = -10.0, b = -5.0) && dof(gx) == 3
        @test bic(gx; by = :components) == (a = bic(gx; by = :a), b = bic(gx; by = :b))
        # a penalized component: its likelihood is reported, its criteria refused, the others stay
        gp = mk((a = term(-10, 2, 100; penalized = true), b = term(-5, 1, 50)))
        @test loglikelihood(gp) == -15 && aic(gp; by = :b) == 12
        @test_throws "penalized fit of a" bic(gp)
        @test_throws "penalized fit of a" aic(gp; by = :a)
        @test_throws "penalized fit of a" bic(gp; by = :components)
        @test occursin("loglikelihood a: -10.0 (marginal, penalized)", sprint(show, MIME"text/plain"(), gp))
        gc = fit(CompositeToy(), t; window = w, verbose = false)
        @test_throws "CLIC is not implemented" bic(gc)
        @test_throws "CLIC is not implemented" aic(gc)
        @test loglikelihood(gc) == ll                                   # reported, not usable for AIC/BIC
        gm = fit(MissingTolerantToy(), t; verbose = false)
        @test_throws "do not report a log-likelihood" bic(gm)
        @test_throws "do not report a log-likelihood" loglikelihood(gm)
        @test_throws "do not report a log-likelihood" dof(gm)
        @test_throws "do not report a log-likelihood" nobs(gm; by = :components)
        @test_throws "`icl` is not available for SeasonalClimatology" icl(g)
        # the terms check what they hold
        @test_throws "objective must be one of" SWGC.LikelihoodTerm(0, 1, 1; objective = :plugin)
        @test_throws "numerics must be one of" SWGC.LikelihoodTerm(0, 1, 1; objective = :marginal, numerics = :noisy)
        @test_throws "dof must be nonnegative" term(0, -1, 1)
        @test_throws "nobs must be positive" term(0, 1, 0)
        @test_throws "NamedTuple of LikelihoodTerm" SWGC.FitInfo(data; likelihood = (a = -1.0,))
        @test term(-1, 2, 3) == term(-1, 2, 3) != term(-1, 2, 3; numerics = :mc)
        @test hash(term(-1, 2, 3)) == hash(term(-1, 2, 3))
        @test repr(term(-1, 2, 3; numerics = :mc, penalized = true)) ==
              "LikelihoodTerm(-1.0, 2, 3; objective = :marginal, numerics = :mc, penalized = true)"
        tiny = fit(SeasonalClimatology(), rows(t, findall(<=(Date(2000, 1, 3)), t.DATE)); verbose = false)
        @test_throws "AICc needs nobs > dof + 1" aicc(tiny)
    end

    @testset "the algorithm" begin
        @test fitalgorithm(g) === ToyFit() && SWGC.default_algorithm(SeasonalClimatology()) === ToyFit()
        ga = fit(SeasonalClimatology(), t, ToyFit(); window = w, seed = 1, verbose = false)
        @test ga.params.components[1].μ == g.params.components[1].μ && fitalgorithm(ga) === ToyFit()
        @test fitalgorithm(FittedGenerator(SeasonalClimatology(), nothing, SWGC.FitInfo(data))) === nothing
        # an algorithm the class does not take
        @test_throws "with a Chain" fit(SeasonalClimatology(), t, Chain(ToyFit()); verbose = false)
        # Chain: stages run in turn
        c = Chain(ToyFit(), :second)
        @test SWGC.stages(c) == (ToyFit(), :second) && SWGC.stages(ToyFit()) == (ToyFit(),)
        @test c == Chain(ToyFit(), :second) != Chain(:second, ToyFit()) && hash(c) == hash(Chain(ToyFit(), :second))
        @test repr(c) == "Chain($(repr(ToyFit())), :second)"
        @test_throws "at least one stage" Chain()
        @test_throws "not another Chain" Chain(ToyFit(), Chain(ToyFit()))
        @test SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(c)))) == c
    end

    @testset "class hooks and errors" begin
        @test_throws "only daily" fit(WeeklyToy(), t)
        @test_throws r"returned a .*NamedTuple" fit(BrokenToy(:wrongtype), t; verbose = false)
        @test_throws "NoFitToy does not define `default_algorithm`" fit(NoFitToy(), t; verbose = false)
        @test_throws "NoFitToy does not implement `fit_generator(gen::NoFitToy, data, alg; kw...)` with a ToyFit" fit(
            NoFitToy(), t, ToyFit(); verbose = false)
        @test_throws "returned a Symbol" fit(BadResolveToy(), t; verbose = false)
        # requested_variables: the class sees TX only
        gp = @test_logs (:info, r"Dropping columns TN, RR: they are not in `variables`") fit(ProbeToy(), t)
        @test variables(gp) == [:TX]
        @test variables(fit(ProbeToy(), data)) == [:TX]
        @test_throws "no column for variable TX" fit(ProbeToy(), (DATE = t.DATE, STAID = t.STAID, RR = t.RR))
        @test_throws "available: RR" fit(ProbeToy(), WeatherData((DATE = t.DATE, STAID = t.STAID, RR = t.RR)))
        # declared kinds keep a column that would be dropped
        gw = fit(SeasonalClimatology(), merge(t, (WIND = abs.(t.TX),)); window = w, verbose = false)
        @test SWGC.kinds(gw).WIND === :positive
        @test SWGC.capabilities(SeasonalClimatology(K = 2)) == (regimes = true,)
        @test SWGC.capabilities(NoFitToy()) == (;)
        @test SWGC.timestep(NoFitToy()) == Day(1) && SWGC.regime_source(NoFitToy()) === nothing
        @test SWGC.requested_variables(NoFitToy()) === nothing && SWGC.declared_kinds(NoFitToy()) == (;)
        @test SWGC.nregimes(gp) === nothing && SWGC.regime_source(g) === nothing
    end

    @testset "complete data" begin
        tx = Union{Missing,Float64}[t.TX...]
        tx[(t.STAID .== 20) .& (t.DATE .== Date(2001, 6, 1))] .= missing
        tg = merge(t, (TX = tx,))
        @test_throws "TX has 1 missing day at station 20" fit(SeasonalClimatology(), tg; verbose = false)
        @test fit(SeasonalClimatology(), tg; window = Date(2001, 6, 2):Date(2001, 12, 31), verbose = false) isa FittedGenerator
        gm = fit(MissingTolerantToy(), tg; verbose = false)                 # handles_missing skips the check
        @test params(gm)[:TX][2] ≈ mean(skipmissing(tx[t.STAID .== 20]))
        late = findall(i -> !(t.STAID[i] == 20 && t.DATE[i] < Date(2000, 7, 1)), eachindex(t.DATE))
        gl = @test_logs (:info, r"starts with station 20") fit(SeasonalClimatology(), rows(t, late))
        @test first(dates(gl)) == Date(2000, 7, 1)
    end

    @testset "routing and read-outs" begin
        @test g[:TX] !== g[:TN] && g[:TX].vars == [:TX]
        gj = fit(SeasonalClimatology(joint = ((:TX, :TN),)), t; window = w, verbose = false)
        @test gj[:TX] === gj[:TN] && gj[:TX].vars == [:TX, :TN]
        @test gj[:TMAX] === gj[:TX] === gj["tasmin"]
        @test gj[:RR].vars == [:RR]
        @test_throws "available: TX, TN, RR" gj[:QQ]
        @test SWGC.simulated_variables(gj) == [:TX, :TN, :RR]
        ta = (date = t.DATE, station = t.STAID, TMAX = t.TX, PRCP = t.RR)
        ga = fit(SeasonalClimatology(), ta; window = w, verbose = false)
        @test ga[:TMAX] === ga[:TX] && ga[:PRCP] === ga[:RR]
        @test_throws "available: TMAX, PRCP" ga[:TN]
        gp = fit(ProbeToy(), t; verbose = false)
        @test_throws "do not expose components" gp[:TX]
        for f in (SWGC.transitions, SWGC.regime_model, decode)
            @test_throws "is not available for SeasonalClimatology generators" f(g)
        end
        @test_throws "`decode` is not available" decode(g, data; method = :viterbi)
        @test_throws "`correlation` is not available" correlation(g, :RR; regime = 1)
    end
end
