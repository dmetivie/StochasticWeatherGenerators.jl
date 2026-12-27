# Every simulated day is a training day, and each one follows a day of the window of the previous calendar day.
function check_successors(sims, data, window; j = 1, from = 2)
    src = [sources(sims, data, l, j) for l in eachindex(dates(sims))]
    @test all(s -> length(s) == 1, src)
    n = only.(src)
    for l in from:length(n)
        prev = n[l] - 1
        @test prev >= 1
        @test circdist(pidx(dates(data)[prev]), pidx(dates(sims)[l-1])) <= window
    end
    return n
end

@testset "successors, seeds" begin
    data = station_data()
    g = fit(KNNResampler(), data)
    sims = simulate(g, Date(2030, 1, 1):Day(1):Date(2030, 12, 31); seed = 1, nsim = 3)
    for j in 1:3
        check_successors(sims, data, 30; j)
    end
    @test sims[:RR] == simulate(g, Date(2030, 1, 1):Day(1):Date(2030, 12, 31); seed = 1, nsim = 3)[:RR]
    @test sims[:RR] == simulate(g, Date(2030, 1, 1):Day(1):Date(2030, 12, 31); seed = 1, nsim = 3, threads = false)[:RR]
    @test sims[:TX] != simulate(g, Date(2030, 1, 1):Day(1):Date(2030, 12, 31); seed = 2, nsim = 3)[:TX]
    @test sims[:TX][:, :, 1] != sims[:TX][:, :, 2]
    @test_throws ArgumentError aic(g)
    @test_throws ArgumentError bic(g)
    @test StochasticWeatherGeneratorsCore.default_algorithm(KNNResampler()) == KNNFit()
    @test SWGC.capabilities(g) == (handles_missing = true,)
end

@testset "year boundary and 29 February" begin
    data = station_data(; dates = Date(2000, 1, 1):Day(1):Date(2011, 12, 31))
    g = fit(KNNResampler(window = 2), data)
    m = params(g)
    # candidates of 1 January hold days of December, and conversely
    @test any(n -> month(dates(data)[n]) == 12, m.candidates[1])
    @test any(n -> month(dates(data)[n]) == 1, m.candidates[366])
    @test all(n -> circdist(m.days[n], 1) <= 2, m.candidates[1])
    @test any(n -> day(dates(data)[n]) == 29 && month(dates(data)[n]) == 2, m.candidates[60])
    for when in (Date(2030, 12, 25):Day(1):Date(2031, 1, 8), Date(2032, 2, 24):Day(1):Date(2032, 3, 5),
            Date(2031, 2, 24):Day(1):Date(2031, 3, 5))
        sims = simulate(g, when; seed = 3, nsim = 20)
        for j in 1:20
            check_successors(sims, data, 2; j)
        end
    end
    # window = 0 without any leap year: 29 February has no candidate
    d2 = station_data(; dates = Date(2001, 1, 1):Day(1):Date(2003, 12, 31))
    g0 = fit(KNNResampler(window = 0), d2)
    err = try
        simulate(g0, Date(2032, 2, 27):Day(1):Date(2032, 3, 3); seed = 1, burnin = 0, threads = false)
    catch e
        e
    end
    @test err isa ArgumentError && occursin("window", err.msg)
    @test size(simulate(g0, Date(2031, 2, 20):Day(1):Date(2031, 3, 3); seed = 1, burnin = 0)[:TX], 2) == 12
end

@testset "missing values" begin
    data = station_data(; dates = Date(2000, 1, 1):Day(1):Date(2003, 12, 31))
    holes = 5:11:length(dates(data))
    for n in holes
        data[isodd(n) ? :RR : :TX][mod1(n, 3), n] = missing
    end
    g = fit(KNNResampler(), data)
    cands = reduce(union, params(g).candidates)
    @test isempty(intersect(cands, holes))
    @test isempty(intersect(cands, holes .- 1))
    sims = simulate(g, 2030:2033; seed = 1, nsim = 2)
    @test all(isfinite, sims[:RR]) && all(isfinite, sims[:TX])
    for j in 1:2
        check_successors(sims, data, 30; j)
    end
    # a variable never observed
    data[:TX] .= missing
    @test_throws "no candidate day" fit(KNNResampler(), data; window = Date(2000):Date(2003, 12, 31))
end

@testset "one station, one variable" begin
    data = station_data(; stations = 1, vars = (:TX,))
    g = fit(KNNResampler(), data)
    sims = simulate(g, 2030:2031; seed = 1)
    check_successors(sims, data, 30)
    # RR alone: many tied states
    rr = station_data(; stations = 1, vars = (:RR,))
    gr = fit(KNNResampler(), rr)
    s = simulate(gr, 2000:2200; seed = 1)
    @test all(in(Set(skipmissing(rr[:RR]))), s[:RR])
    @test isapprox(mean(>(0), s[:RR]), mean(>(0), rr[:RR]); atol = 0.02)
end

@testset "always dry window" begin
    data = station_data(; dates = Date(2000, 1, 1):Day(1):Date(2005, 12, 31))
    data[:RR][:, month.(dates(data)) .== 7] .= 0.0
    g = fit(KNNResampler(), data)
    @test all(>(0), params(g).scale)
    @test all(isfinite, params(g).states)
    sims = simulate(g, 2030:2031; seed = 1)
    @test all(isfinite, sims[:RR])
    # everything constant
    const_data = WeatherData((RR = zeros(1, 800),), collect(Date(2000):Day(1):Date(2000) + Day(799)))
    @test all(==(0), simulate(fit(KNNResampler(), const_data), 2030:2030; seed = 1)[:RR])
end

@testset "k" begin
    data = station_data(; dates = Date(2000, 1, 1):Day(1):Date(2005, 12, 31))
    g = fit(KNNResampler(k = 1), data)
    m = params(g)
    @test all(==(1), m.ks)
    sims = simulate(g, Date(2030, 3, 1):Day(1):Date(2030, 6, 30); seed = 1)
    n = check_successors(sims, data, 30)
    for l in 2:length(n)
        t = pidx(dates(sims)[l-1])
        rr, tx = sims[:RR][:, l-1, 1], sims[:TX][:, l-1, 1]
        # standardized with the calendar day of its source, as the resampled standardized values of the paper:
        # rain over the wet-day mean, TX centred and scaled, then the fraction of stations with at least 0.1 mm
        d = m.days[n[l-1]]
        x = [mean(rr ./ m.scale[:, d, 1]), mean((tx .- m.center[:, d, 2]) ./ m.scale[:, d, 2]), mean(rr .>= 0.1)]
        z = sqrt.([2, 1, 4]) .* x
        dist(c) = sum(abs2, z .- m.states[:, c])
        @test dist(n[l] - 1) <= minimum(dist, m.candidates[t]) + 1e-8
    end
    g0 = fit(KNNResampler(), data)
    @test params(g0).ks == min.(5, length.(params(g0).candidates))
    @test params(g0).weights == [2, 1, 4]
    @test all(==(0), params(g0).center[:, :, 1])
    big = fit(KNNResampler(k = 10^6), data)
    @test params(big).ks == length.(params(big).candidates)
    check_successors(simulate(big, 2030:2030; seed = 1), data, 30)
end

@testset "past" begin
    data = station_data()
    g = fit(KNNResampler(k = 1), data)
    when = Date(2030, 6, 1):Day(1):Date(2030, 6, 10)
    past = data[Date(2003, 5, 25):Date(2003, 5, 31)]
    pd = WeatherData((RR = past[:RR], TX = past[:TX]), collect(Date(2030, 5, 25):Day(1):Date(2030, 5, 31)))
    # the past state is that of an observed 31 May, a candidate of 31 May: the first day is 1 June 2003
    sims = simulate(g, when; seed = 1, past = pd)
    @test only(sources(sims, data, 1)) == findfirst(==(Date(2003, 6, 1)), dates(data))
    check_successors(sims, data, 30)
    @test simulate(g, when; seed = 1, past = pd)[:TX] == sims[:TX]
    # without past: burn-in by default, or a candidate of the first day with `burnin = 0`
    s0 = simulate(g, when; seed = 1, burnin = 0, nsim = 50)
    for j in 1:50
        n = only(sources(s0, data, 1, j))
        @test circdist(pidx(dates(data)[n]), pidx(first(when))) <= 30
    end
    # stations partly missing on the last day of `past` are skipped; all missing is an error
    pd[:TX][1, end] = missing
    @test all(isfinite, simulate(g, when; seed = 1, past = pd)[:TX])
    pd[:TX][:, end] .= missing
    @test_throws "missing at every station" simulate(g, when; seed = 1, past = pd, threads = false)
    onlyrr = WeatherData((RR = past[:RR],), collect(Date(2030, 5, 25):Day(1):Date(2030, 5, 31)))
    @test_throws "no variable" simulate(g, when; seed = 1, past = onlyrr, threads = false)
    pd[:TX][:, end] .= 20.0
    @test_throws "given" simulate(g, when; seed = 1, past = pd, given = (TX = zeros(3, 10),), threads = false)
end

@testset "variables" begin
    data = station_data()
    g = fit(KNNResampler(variables = :TMAX), data)
    @test variables(g) == [:TX]
    @test size(params(g).values, 3) == 1
    @test variables(fit(KNNResampler(variables = ["TX", "RR"]), data)) == [:TX, :RR]
    @test_throws "FOO" fit(KNNResampler(variables = :FOO), data)
    @test_throws "`window`" KNNResampler(window = -1)
    @test_throws "`window`" KNNResampler(window = 1.5)
    @test_throws "`k`" KNNResampler(k = 0)
    @test_throws "`k`" KNNResampler(k = nothing)
    @test_throws "`threshold`" KNNResampler(threshold = 0)
    @test_throws "`threshold`" KNNResampler(threshold = NaN)
    @test_throws "`variables`" KNNResampler(variables = Symbol[])
    short = data[Date(2000, 1, 1):Date(2000, 1, 1)]
    @test_throws "no candidate day" fit(KNNResampler(), short)
    # a table, as `fit` also takes
    t = (DATE = collect(Date(2000):Day(1):Date(2001, 12, 31)), RR = rand(Xoshiro(1), 731))
    @test all(in(t.RR), simulate(fit(KNNResampler(), t), 2030:2030; seed = 1)[:RR])
end

@testset "save and load" begin
    data = station_data()
    data[:RR][2, 40] = missing
    for gen in (KNNResampler(), KNNResampler(window = 3, k = 4, variables = [:TX]), KNNResampler(threshold = 1))
        g = fit(gen, data; seed = 1)
        io = IOBuffer()
        save_generator(io, g)
        h = load_generator(IOBuffer(take!(io)))
        @test spec(h).window == spec(g).window && spec(h).k == spec(g).k && spec(h).variables == spec(g).variables
        @test spec(h).threshold == spec(g).threshold && params(h).scale == params(g).scale
        @test fitalgorithm(h) == KNNFit()
        @test params(h).candidates == params(g).candidates
        @test params(h).states == params(g).states || isequal(params(h).states, params(g).states)
        a, b = simulate(g, 2030:2031; seed = 5, nsim = 2), simulate(h, 2030:2031; seed = 5, nsim = 2)
        @test all(a[v] == b[v] for v in variables(g))
    end
end

@testset "standardization" begin
    # the supersmoother keeps a straight line and a constant; it is cyclic over the year
    x = collect(1.0:200.0)
    @test NP.supersmoother(x, 3 .+ 0.5 .* x) ≈ 3 .+ 0.5 .* x
    @test NP.supersmoother(x, fill(2.0, 200)) ≈ fill(2.0, 200)
    @test NP.supersmoother([1.0, 2.0], [1.0, 3.0]) == [2.0, 2.0]
    s = NP._smooth_cyclic([cos(2π * d / 366) + 0.3 * sin(17.0 * d) for d in 1:366])
    @test abs(s[1] - s[366]) < 0.1
    @test maximum(abs, s .- cos.(2π .* (1:366) ./ 366)) < 0.3
    # calendar days without a statistic are interpolated
    gap = [d in 150:170 ? NaN : 1.0 + d / 366 for d in 1:366]
    @test all(isfinite, NP._smooth_cyclic(gap))
    @test all(isnan, NP._smooth_cyclic(fill(NaN, 366)))
    # rain is divided by the mean wet-day amount, which ignores amounts below `threshold`
    dts = Date(2000, 1, 1):Day(1):Date(2009, 12, 31)
    rr = [isodd(n) ? 4.0 : (iseven(n ÷ 2) ? 0.0 : 0.05) for s in 1:2, n in eachindex(dts)]
    g = fit(KNNResampler(), WeatherData((RR = rr,), collect(dts)))
    m = params(g)
    @test all(≈(4.0), m.scale)
    @test all(x -> x == 0 || x ≈ 0.0125 || x ≈ 1, m.features[1, :]) && all(in((0.0, 1.0)), m.features[2, :])
    @test m.features[2, :] == Float64.(rr[1, :] .>= 0.1)
    @test params(fit(KNNResampler(threshold = 0.01), WeatherData((RR = rr,), collect(dts)))).features[2, :] ==
          Float64.(rr[1, :] .> 0)
    # a station never wet keeps a finite scale; its rain is zero in every simulated day
    dry = vcat(rr, zeros(1, length(dts)))
    gd = fit(KNNResampler(), WeatherData((RR = dry,), collect(dts)))
    @test all(isfinite, params(gd).scale) && all(isfinite, params(gd).states)
    @test all(==(0), simulate(gd, 2030:2030; seed = 1)[:RR][3, :, :])
    # `past` must have the stations of the training data
    pd = WeatherData((RR = rr[:, 1:3],), collect(Date(2029, 12, 29):Day(1):Date(2029, 12, 31)))
    @test_throws "stations" simulate(gd, 2030:2030; seed = 1, past = pd, threads = false)
end
