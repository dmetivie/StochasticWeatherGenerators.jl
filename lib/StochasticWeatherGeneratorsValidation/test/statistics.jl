@testset "monthly station statistics" begin
    R = zeros(2, 59)           # January and February 2001
    R[1, 1:4] = [1, 0, 2, 3]
    R[1, 32] = 5
    data = wd(R)
    p = wet_probability(data)
    @test keys(p) == (:station, :month, :value) && length(p.value) == 24
    @test p.station[1:3] == [1, 2, 1] && p.month[1:3] == [1, 1, 2]
    @test at(p; station = 1, month = 1) == 3 / 31 && at(p; station = 1, month = 2) == 1 / 28
    @test at(p; station = 2, month = 1) == 0 && isnan(at(p; station = 1, month = 3))
    a = mean_wet_amount(data)
    @test at(a; station = 1, month = 1) == 2 && at(a; station = 1, month = 2) == 5
    @test isnan(at(a; station = 2, month = 1))          # all dry
    @test at(monthly_mean(data); station = 1, month = 1) == 6 / 31
    @test at(monthly_std(data); station = 1, month = 1) ≈ std(R[1, 1:31])
    @test_throws "by" wet_probability(data; by = :week)
    @test_throws Exception wet_probability(data; var = :TX)
end

@testset "DJF across years and 29 February" begin
    d = Date(2003, 12, 1):Day(1):Date(2004, 3, 1)
    R = zeros(1, length(d))
    R[1, [1, length(d) - 1, length(d)]] .= 1      # 1 December, 29 February, 1 March
    p = wet_probability(wd(R; start = first(d)); by = :season)
    @test at(p; station = 1, season = :DJF) == 2 / (31 + 31 + 29)
    @test at(p; station = 1, season = :MAM) == 1
    @test isnan(at(p; station = 1, season = :JJA))
    q = monthly_total_quantile(wd(R; start = first(d)))
    @test at(q; station = 1, month = 2) == 1 && isnan(at(q; station = 1, month = 3))   # March is incomplete
end

@testset "monthly totals over years" begin
    d = Date(2001):Day(1):Date(2003, 12, 31)
    R = zeros(1, length(d))
    for (y, v) in zip(2001:2003, (1.0, 2.0, 6.0))
        R[1, findfirst(==(Date(y, 1, 5)), collect(d))] = v
    end
    data = wd(R)
    @test at(monthly_total_quantile(data; p = 0.5); station = 1, month = 1) == 2
    @test at(monthly_total_quantile(data; p = 1); station = 1, month = 1) == 6
    @test at(monthly_total_std(data); station = 1, month = 1) ≈ std([1, 2, 6])
    @test isnan(at(monthly_total_std(data[Date(2001):Date(2001, 12, 31)]); station = 1, month = 1))
    # a month with a missing day has no total
    M = Matrix{Union{Missing,Float64}}(R)
    M[1, findfirst(==(Date(2003, 1, 1)), collect(d))] = missing
    @test at(monthly_total_quantile(wd(M); p = 1); station = 1, month = 1) == 2
    # a 29 February is not expected without leap years
    d4 = [t for t in Date(2004, 2, 1):Day(1):Date(2004, 2, 29) if day(t) < 29]
    n = WeatherData((RR = ones(1, 28),), d4; calendar = NoLeap365())
    @test at(monthly_total_quantile(n); station = 1, month = 2) == 28
end

@testset "spells" begin
    data = wd([0.0 0 1 1 1 0 2 0 0 0; 0 0 0 0 0 0 0 0 0 0])
    @test mean_spell(data).value == [2.0, 10.0]            # dry runs of station 1: 2, 1, 3
    w = mean_spell(data; wet = true)
    @test w.value[1] == 2 && isnan(w.value[2])
    s = spell_distribution(data; maxlength = 2)
    @test s.station == [1, 1, 2, 2] && s.length == [1, 2, 1, 2]
    @test s.value ≈ [1 / 3, 2 / 3, 0, 1]                    # the last length counts the longer spells
    @test all(isnan, spell_distribution(data; wet = true).value[61:end])
    # a missing day ends a spell and is not counted
    @test mean_spell(wd([0.0 0 missing 0 1])).value == [1.5]
    @test_throws "maxlength" spell_distribution(data; maxlength = 0)
end

@testset "pairs" begin
    R = [0.0 0 1 0 0; 0 1 0 0 0; 1 0 0 0 1]
    data = wd(R)
    p = pair_probability(data; by = :all)
    @test p.station1 == [1, 1, 2] && p.station2 == [2, 3, 3]
    @test p.value ≈ [3 / 5, 2 / 5, 2 / 5]
    l = pair_probability(data; lag = 1, by = :all)
    # station2 dry on days 2:5 and station1 dry the day before
    @test l.value ≈ [mean((R[j, t] == 0) & (R[i, t-1] == 0) for t in 2:5) for (i, j) in zip(l.station1, l.station2)]
    # the day before the first day of a season is outside it
    two = wd(zeros(2, 4); start = Date(2001, 2, 27))
    s = pair_probability(two; lag = 1)
    @test at(s; season = :DJF) == 1 && at(s; season = :MAM) == 1 && isnan(at(s; season = :SON))
    @test isnan(at(pair_probability(wd(zeros(2, 2); start = Date(2001, 2, 28)); lag = 1); season = :MAM))
    # missing days are skipped pair by pair
    m = pair_probability(wd([0.0 missing 1; 0 0 0]); by = :all)
    @test m.value == [0.5]
    # one station, no pair
    one = wd(zeros(1, 40))
    @test isempty(pair_probability(one).value) && isempty(amount_correlation(one).value)
    @test eltype(amount_correlation(one).station1) == Int
    @test_throws "lag" pair_probability(data; lag = -1)
end

@testset "correlations" begin
    rng = Xoshiro(1)
    x = max.(0.0, randn(rng, 200))
    y = max.(0.0, randn(rng, 200) .+ x)
    data = wd(permutedims([x y fill(0.1, 200)]); coords = (LAT = [45.0, 45.0, 45.0], LON = [0.0, 1.0, 5.0]))
    c = amount_correlation(data)
    @test c.value[1] ≈ cor(x, y) && all(isnan, c.value[2:3])          # constant series
    both = (x .> 0) .& (y .> 0)
    s = amount_correlation(data; method = :spearman_wet)
    @test s.value[1] ≈ corspearman(x[both], y[both])
    @test isnan(amount_correlation(data; method = :spearman_wet, minpairs = count(both) + 1).value[1])
    b = correlation_by_distance(data; bins = [0, 100, 200])            # pair (1,2) is 79 km apart
    @test b.n == [1, 0] && b.value[1] ≈ cor(x, y) && isnan(b.value[2])
    h = distances(data)[1, 2]
    @test correlation_by_distance(data; bins = [0, h]).n == [1]        # the last edge is in
    @test correlation_by_distance(data; bins = [0, h, 1000]).n == [0, 1]
    @test_throws "method" amount_correlation(data; method = :kendall)
    @test_throws "bins" correlation_by_distance(data; bins = [10, 0])
    @test_throws "coordinates" correlation_by_distance(wd(zeros(2, 3)))
end

@testset "share of stations" begin
    R = [0.0 1 1 0; 0 0 3 0]
    data = wd(R)
    p = region_share_pmf(data; by = :all)
    @test p.share == [0, 0.5, 1] && p.value ≈ [0.5, 0.25, 0.25]
    @test region_share_pmf(data; threshold = 1, by = :all).value ≈ [0.75, 0.25, 0]
    @test region_share_pmf(data; threshold = [0.0, 5.0], by = :all).value ≈ [0.5, 0.5, 0]
    a = region_share_autocor(data; by = :all)
    @test a.value[1] ≈ autocor([0, 0.5, 1, 0], [1])[1]
    @test isnan(region_share_autocor(data; lag = 4, by = :all).value[1])
    @test isnan(region_share_autocor(wd(zeros(2, 10)); by = :all).value[1])
    s = region_share_pmf(data)
    @test length(s.value) == 12 && all(isnan, s.value[4:end])
    # a day with a missing station has no share
    @test region_share_pmf(wd([0.0 missing 1; 0 0 1]); by = :all).value ≈ [0.5, 0, 0.5]
    @test station_quantile(data; p = 0.5) == [0.5, 0.0]
    @test station_quantile(wd([missing 1.0 3.0]); p = 0.5) == [2.0]
    @test_throws DimensionMismatch region_share_pmf(data; threshold = [1.0])
    @test_throws "NaN" region_share_pmf(data; threshold = [1.0, NaN])
end
