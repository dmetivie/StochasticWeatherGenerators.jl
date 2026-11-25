# Precompile the data path and the persistence round trip.

@setup_workload begin
    dts = collect(Date(2000):Day(1):Date(2000, 1, 31))
    n = length(dts)
    tbl = (DATE = repeat(dts, 2), STAID = repeat([1, 2], inner = n), TX = collect(range(0.0, 10.0; length = 2n)),
        RR = zeros(2n), LAT = repeat([45.0, 46.0], inner = n), LON = repeat([2.0, 3.0], inner = n))
    plain = (a = [1.0, NaN], b = Date(2000), c = :s, d = Dict("k" => 1), e = missing, f = Float32[1, 2], g = 1:3)
    @compile_workload begin
        d = WeatherData(tbl; verbose = false)
        w = default_window(d; verbose = false)
        check_complete(d, w)
        d[Date(2000, 1, 5):Date(2000, 1, 20)][:TX]
        distances(d)
        Tables.columns(d)
        _register_core_types()
        from_plain(JSON.parse(JSON.json(to_plain(plain))))
    end
end
