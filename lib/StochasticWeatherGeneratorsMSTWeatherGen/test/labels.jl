# Labels of the data days: the 366-day calendar, coverage by the path, labels 1 to K, every label in every month.

@testset "labels" begin
    @testset "calendar" begin
        dts = [Date(2000, 1, 1), Date(2000, 2, 28), Date(2000, 2, 29), Date(2000, 3, 1), Date(2000, 12, 31),
            Date(2001, 1, 1), Date(2001, 2, 28), Date(2001, 3, 1), Date(2001, 12, 31)]
        lab = MST.labels(nothing, dts)
        @test lab.n2t == [1, 59, 60, 61, 366, 1, 59, 61, 366]      # 29 February is 60, 1 March always 61
        @test lab.K == 1 && lab.z == ones(Int, 9) && lab.dates == dts
        @test MST.labels(nothing, DateTime.(dts)).dates == dts
        @test_throws ArgumentError MST.labels(nothing, Date[])
    end

    @testset "the path covers the data" begin
        dts = days_of(2001:2001)
        z = [mod1(i, 3) for i in eachindex(dts)]
        # a table, a tuple, a longer and unsorted path all give the labels of the data dates
        for path in ((DATE = dts, z = z), (dts, z), (reverse([Date(2000, 12, 31); dts]), reverse([2; z])))
            lab = MST.labels(path, dts)
            @test lab.z == z && lab.K == 3
        end
        @test MST.labels((dts, z), dts[10:20]).z == z[10:20]
        # missing dates are named
        p = (dts[[1:2; 7:end]], z[[1:2; 7:end]])
        msg = message(() -> MST.labels(p, dts))
        @test occursin("no label for 4 data days", msg) && occursin("2001-01-03, 2001-01-04, 2001-01-05, 2001-01-06", msg)
        msg = message(() -> MST.labels((dts[1:300], z[1:300]), dts))
        @test occursin("no label for 65 data days", msg) && occursin("and 60 more", msg)
        # K is the largest label of the data dates; a smaller label absent from them is an error
        zz = copy(z)
        zz[1] = 4
        @test MST.labels((dts, zz), dts[2:end]).K == 3
        zz = [k == 2 ? 3 : k for k in z]
        zz[end] = 2                                                     # label 2 only on the last day
        msg = message(() -> MST.labels((dts, zz), dts[1:end-1]))
        @test occursin("1 to K = 3", msg) && occursin("2 never occur", msg)
    end

    @testset "every label in every month with a smooth season" begin
        dts = days_of(2001:2002)
        z = [month(d) in (7, 8) ? 1 : mod1(i, 2) for (i, d) in enumerate(dts)]
        @test MST.labels((dts, z), dts).K == 2                          # no smooth part: no check
        msg = message(() -> MST.labels((dts, z), dts; smooth = ["season = 1"]))
        @test occursin("season = 1", msg) && occursin("label 2 in months 7, 8", msg) && !occursin("label 1", msg)
        z[month.(dts) .== 12] .= 2
        msg = message(() -> MST.labels((dts, z), dts; smooth = ["season = 1", "TX = Parametric(Normal)"]))
        @test occursin("label 1 in month 12; label 2 in months 7, 8", msg)
        # data of half a year with one label
        msg = message(() -> MST.labels(nothing, dts[1:150]; smooth = ["season = 1"]))
        @test occursin("label 1 in months 6, 7, 8, 9, 10, 11, 12", msg)
    end

    @testset "labels of a model and its data" begin
        dts = days_of(2001:2002)
        z = [month(d) in (7, 8) ? 1 : mod1(i, 2) for (i, d) in enumerate(dts)]
        Y = (TX = randn(Xoshiro(1), 2, length(dts)),)
        data = SWGC.WeatherData(Y, dts; coords = line_coords(2))
        m = MSTWeatherGen(regimes = (dts, z), variables = (TX = Parametric(Normal),))
        @test MST.labels(m, data).z == z
        msg = message(() -> MST.labels(MSTWeatherGen(regimes = (dts, z), variables = (TX = Parametric(Normal; season = 1),)),
            data))
        @test occursin("TX = Parametric(Normal; season = 1)", msg) && occursin("label 2 in months 7, 8", msg)
        data365 = SWGC.WeatherData(Y, dts; calendar = SWGC.NoLeap365())
        @test occursin("Leap366()", message(() -> MST.labels(m, data365)))
    end
end
