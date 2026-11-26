# fit: seeds, tables on the data window, the golden lowering, information criteria, amounts and persistence.

@testset "fit" begin
    wd = rr_data()
    days = dates(wd)
    cal = SWGC.calendar(wd)
    Y = Matrix{Bool}(wd[:RR] .> 0)
    n2t = SWGC.period_index.(Ref(cal), days)
    N = length(days)
    quiet(f) = @test_logs min_level = Base.CoreLogging.Error f()

    @testset "same seed, same Ω" begin
        spec = WGEN(order = 2)
        a = fit(wd, spec; seed = 7, verbose = false)
        b = fit(wd, spec; seed = 7, verbose = false)
        c = fit(wd, spec; seed = 8, verbose = false)
        @test a[:RO].occurrence.copula.estimated == b[:RO].occurrence.copula.estimated
        @test a[:RO].occurrence.copula.estimated != c[:RO].occurrence.copula.estimated
        @test a[:RO].occurrence.P == c[:RO].occurrence.P            # the tables do not depend on the seed
        @test SWGC.spec(a) == spec
    end

    @testset "no likelihood" begin
        g = fit(wd, WGEN(); seed = 1, verbose = false)
        @test SWGC.likelihood_kind(g) == :none
        @test_throws ArgumentError loglikelihood(g)
        @test_throws ArgumentError bic(g)
        @test_throws ArgumentError aic(g)
        @test SWGC.nregimes(g) === nothing
        @test !SWGC.capabilities(g).regimes
    end

    @testset "tables on the window" begin
        spec = WGEN(order = 2, copula = nothing)
        # no data before the window: the first two days only serve as lags
        g = fit(wd, spec; seed = 1, verbose = false)
        P, _ = quiet(() -> B._fit_monthly_table(Y[:, 3:end], Y[:, 1:2], ones(Int, N - 2), 1, n2t[3:end], 2, :calendar))
        @test g[:RO].occurrence.P == P
        @test g[:RO].occurrence.copula === nothing
        # data before the window: every window day is counted, with the true previous days as lags
        window = Date(2001, 3, 1):Day(1):Date(2006, 12, 31)
        g = fit(wd, spec; window, seed = 1, verbose = false)
        i0 = findfirst(==(first(window)), days)
        P, _ = quiet(() -> B._fit_monthly_table(Y[:, i0:end], Y[:, i0-2:i0-1], ones(Int, N - i0 + 1), 1, n2t[i0:end], 2, :calendar))
        @test g[:RO].occurrence.P == P
        # the legacy counting joins the days before the window to the sequences of their months
        g = fit(wd, WGEN(order = 1, counting = :legacy, copula = nothing); window, seed = 1, verbose = false)
        P, _ = quiet(() -> B._fit_monthly_table(Y[:, i0:end], Y[:, i0-1:i0-1], ones(Int, N - i0 + 1), 1, n2t[i0:end], 1, :legacy))
        @test g[:RO].occurrence.P == P
    end

    @testset "the lowered product generator gives the same tables" begin
        spec = WGEN(order = 1, copula = nothing, counting = :calendar)
        lowered = ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(memory = 1, season = Monthly(), from = :data),
            amount = nothing, copula = nothing))
        a = fit(wd, spec; seed = 1, verbose = false)
        b = fit(wd, lowered; seed = 1, verbose = false)
        @test a[:RO].occurrence.P == b[:RO].occurrence.P
        @test SWGC.simulated_variables(a) == SWGC.simulated_variables(b) == [:RO]
        @test a[:RO].occurrence.P[1, :, :, 1] ≈ b[:RO].occurrence.P[1, :, :, 1]
        # 31 December follows the previous day, so the December table counts it
        @test all(0 .<= a[:RO].occurrence.P .<= 1)
    end

    @testset "wet-day amounts" begin
        g = fit(wd, WGEN(amount = Mixture(Exponential, 2)); seed = 1, verbose = false)
        @test SWGC.simulated_variables(g) == [:RR]
        sims = simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 12, 31); nsim = 3, seed = 2)
        @test :RR in SWGC.variables(sims) && !(:RO in SWGC.variables(sims))
        R = sims[:RR]
        @test size(R) == (3, 365, 3) && all(R .>= 0) && any(R .> 0) && any(R .== 0)
    end

    @testset "simulation is reproducible and independent of the threads and members" begin
        g = fit(wd, WGEN(order = 2); seed = 1, verbose = false)
        dts = Date(2007, 1, 1):Day(1):Date(2007, 3, 31)
        full = simulate(g, dts; nsim = 5, seed = 9)
        part = simulate(g, dts; nsim = 5, seed = 9, members = 3:4)
        serial = simulate(g, dts; nsim = 5, seed = 9, threads = false)
        @test full[:RO][:, :, 3:4] == part[:RO]
        @test full[:RO] == serial[:RO]
        @test full[:RO] == simulate(g, dts; nsim = 5, seed = UInt64(9))[:RO]
        @test full[:RO] != simulate(g, dts; nsim = 5, seed = 10)[:RO]
        # the same past: the start of the ensemble continues the data
        pastdata = WeatherData((RR = Float64.(wd[:RR][:, end-3:end]),), days[end-3:end]; stations = SWGC.stations(wd))
        a = simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 1, 31); nsim = 2, seed = 4, past = pastdata)
        @test size(a[:RO]) == (3, 31, 2) && Set(a[:RO]) ⊆ Set([0.0, 1.0])
    end

    @testset "persistence" begin
        g = fit(wd, WGEN(order = 2); seed = 1, verbose = false)
        io = IOBuffer()
        SWGC.save_generator(io, g)
        h = SWGC.load_generator(IOBuffer(take!(io)))
        @test SWGC.spec(h) == SWGC.spec(g)
        @test h[:RO].occurrence.P == g[:RO].occurrence.P
        @test h[:RO].occurrence.copula.estimated == g[:RO].occurrence.copula.estimated
        dts = Date(2007, 1, 1):Day(1):Date(2007, 6, 30)
        @test simulate(h, dts; nsim = 3, seed = 3)[:RO] == simulate(g, dts; nsim = 3, seed = 3)[:RO]
    end
end
