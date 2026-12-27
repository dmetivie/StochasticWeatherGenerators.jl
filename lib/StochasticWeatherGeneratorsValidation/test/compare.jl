@testset "compare" begin
    rng = Xoshiro(4)
    rain(D, N, M...) = max.(0.0, round.(3 .* randn(rng, D, N, M...); digits = 1))

    @testset "one member" begin
        obs, sim = wd(rain(2, 400)), ensemble(rain(2, 400, 1))
        r = compare(wet_probability, obs, sim)
        @test r.table.median == r.table.lower == r.table.upper == wet_probability(member(sim, 1)).value
        @test r.table.observed == wet_probability(obs).value
        @test keys(r.table) == (:station, :month, :observed, :median, :lower, :upper, :covered)
        @test r.score.n == 24 && r.score.crps ≈ mean(abs.(r.table.observed .- r.table.median))
        @test isnan(r.reference.crps.median)          # no other member to compare with
    end

    @testset "envelope, scores and reference" begin
        obs, sim = wd(rain(3, 120)), ensemble(rain(3, 120, 7))
        f = d -> mean_wet_amount(d; by = :all)
        r = compare(f, obs, sim; level = 0.5, reference = 3)
        y = f(obs).value
        X = reduce(hcat, [f(member(sim, m)).value for m in 1:7])
        @test r.table.lower ≈ [quantile(X[i, :], 0.25) for i in 1:3]
        @test r.table.covered == (r.table.lower .<= y .<= r.table.upper)
        @test r.score.rmse ≈ sqrt(mean(abs2, y .- r.table.median))
        @test r.score.energy ≈ energy_score(y, X) && r.score.variogram ≈ variogram_score(y, X)
        # the reference against the same scores computed member by member
        others(m) = X[:, setdiff(1:7, m)]
        for (name, g) in ((:energy, (m) -> energy_score(X[:, m], others(m))),
                (:variogram, (m) -> variogram_score(X[:, m], others(m))),
                (:crps, (m) -> mean(crps(X[i, m], others(m)[i, :]) for i in 1:3)))
            v = g.(1:3)
            @test r.reference[name].median ≈ median(v)
            @test r.reference[name].upper ≈ quantile(v, 0.75)
        end
        @test compare(f, obs, sim; reference = 100).reference.coverage.upper <= 1
        @test isnan(compare(f, obs, sim; reference = 0).reference.rmse.median)
    end

    @testset "undefined components are dropped" begin
        A = rain(3, 100, 4)
        A[3, :, 2] .= 1.0                   # a constant series in one member
        obs, sim = wd(rain(3, 100)), ensemble(A)
        r = compare(amount_correlation, obs, sim)
        @test r.score.n == 1 && r.table.station1 == [1] && r.table.station2 == [2]
        @test isfinite(r.score.energy) && isfinite(r.reference.energy.median)
        e = compare(amount_correlation, wd(rain(1, 100)), ensemble(rain(1, 100, 4)))   # no pair at all
        @test e.score.n == 0 && isempty(e.table.observed) && isnan(e.score.rmse) && isnan(e.score.energy)
        @test isnan(e.reference.variogram.median)
    end

    @testset "coverage of a member of the same law" begin
        N, M = 365 * 4, 200
        draw() = max.(0.0, randn(rng, 10, N))
        obs = wd(draw())
        sim = ensemble(cat((draw() for _ in 1:M)...; dims = 3))
        r = compare(wet_probability, obs, sim; reference = 50)
        @test 0.86 <= r.score.coverage <= 1
        @test 0.9 <= r.reference.coverage.median <= 1
        @test r.reference.coverage.lower <= r.score.coverage
    end

    @testset "arguments" begin
        obs, sim = wd(rain(2, 40)), ensemble(rain(2, 40, 2))
        @test_throws "stations" compare(wet_probability, wd(rain(3, 40)), sim)
        @test_throws "level" compare(wet_probability, obs, sim; level = 1.5)
        @test_throws "reference" compare(wet_probability, obs, sim; reference = -1)
    end
end

@testset "split_years" begin
    data = wd(zeros(2, 800); start = Date(2001, 12, 31))
    train, test = split_years(data, 2001)
    @test dates(train) == [Date(2001, 12, 31)] && first(dates(test)) == Date(2002)
    @test length(dates(train)) + length(dates(test)) == 800
    train, test = split_years(data, 2003)
    @test last(dates(train)) == Date(2003, 12, 31) && first(dates(test)) == Date(2004)
    @test_throws "last_train_year" split_years(data, 2000)
    @test_throws "last_train_year" split_years(data, year(last(dates(data))))
end
