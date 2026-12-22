@testset "persistence" begin
    rt(x) = SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x))))

    @testset "plain values" begin
        for x in (NaN, Inf, -Inf, -0.0, 0.0, 1.0, 5e-324, prevfloat(Inf), Float32(0.1), Float32(NaN), -0.0f0,
                1, -5, typemax(Int), typemin(Int), typemax(UInt64), Int32(-3), UInt8(7), big(2)^70, true, false,
                "NaN", "", "é", :sym, Symbol("a b"), Date(2000, 2, 29), DateTime(2000, 1, 1, 12, 30), missing,
                nothing, v"1.2.3", 3:10, Date(2000):Day(1):Date(2000, 3, 1), Date(2000):Day(7):Date(2000, 3, 1))
            y = rt(x)
            @test isequal(y, x) && typeof(y) == typeof(x)
        end
        for x in ([1.0 NaN; -Inf -0.0], Float32[1 NaN; Inf 2], rand(Xoshiro(1), 2, 3, 4), Union{Missing,Float64}[1.0, missing, NaN],
                Union{Missing,Int}[1 missing], [:a, :b], [Date(2000), Date(2001)], ["x", "y"], [true, false],
                [[1.0, 2.0], [3.0]], Any[1, "a", :b], Float64[], Vector{Symbol}(), Dict{String,Int}(),
                Dict("k" => [1, 2]), Dict(:a => 1.5, :b => NaN), (), NamedTuple(), (1, :two, 3.0, "4"))
            y = rt(x)
            @test isequal(y, x) && typeof(y) == typeof(x)
        end
        @test rt(trues(3)) == [true, true, true]
        nt = (a = (b = [1.0, NaN, -Inf], c = "x"), d = (1, :two), e = Dict("k" => (u = 1, v = missing)))
        @test isequal(rt(nt), nt)
        @test SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(Leap366())))) === Leap366()
        @test rt(SWGC.Haversine(6000.0)) == SWGC.Haversine(6000.0)
        @test_throws "functions cannot be saved" SWGC.to_plain(sin)
        @test_throws "malformed" SWGC.from_plain(JSON.parse("[1, 2]"))
        @test_throws "without `_type`" SWGC.from_plain(Dict("x" => 1))
        @test_throws "is not a number" SWGC.from_plain(Dict("_type" => "Float64", "value" => "abc"))
        @test_throws "cannot save a value of type Char" SWGC.to_plain('c')
    end

    t = station_table(; dates = Date(2000):Day(1):Date(2001, 12, 31))
    g = fit(SeasonalClimatology(K = 2, joint = ((:TX, :TN),)), t; seed = 3, verbose = false)
    io = IOBuffer()
    save_generator(io, g)
    s = String(take!(io))

    @testset "fitted generators" begin
        g2 = load_generator(IOBuffer(s))
        @test g2 isa FittedGenerator{SeasonalClimatology} && spec(g2).joint == [[:TX, :TN]]
        i1, i2 = fitinfo(g), fitinfo(g2)
        for f in fieldnames(SWGC.FitInfo)
            @test isequal(getfield(i2, f), getfield(i1, f))
        end
        @test typeof(i2) == typeof(i1) && typeof(params(g2)) == typeof(params(g))
        @test i2.distances == distances(g) && SWGC.sites(g2) == SWGC.sites(g)
        @test g2[:TX] === g2[:TN] && g2[:TX].μ == g[:TX].μ && g2[:RR].φ == g[:RR].φ
        @test loglikelihood(g2) == loglikelihood(g) && bic(g2) == bic(g) && fitalgorithm(g2) === fitalgorithm(g)
        sd = Date(2002):Date(2002, 2, 28)
        a, b = simulate(g, sd; nsim = 3, seed = 9), simulate(g2, sd; nsim = 3, seed = 9)
        @test a[:TX] == b[:TX] && a[:RR] == b[:RR] && a[:regime] == b[:regime]
        root = JSON.parse(s)
        @test root["format"] == "StochasticWeatherGenerators.FittedGenerator" && root["format_version"] == 2
        @test root["rng_derivation"] == SWGC.RNG_DERIVATION && haskey(root["versions"], "julia")
        @test root["generator"]["_type"] == "StochasticWeatherGeneratorsCore.FittedGenerator"
        mktempdir() do dir
            path = joinpath(dir, "g.swg.json")
            save_generator(path, g)
            @test load_generator(path)[:TX].σ == g[:TX].σ
        end
        @test SWGC.register_type(SeasonalClimatology) == "ToyGenerators.SeasonalClimatology"   # re-registering is harmless
        # a generator without coordinates
        gn = fit(SeasonalClimatology(), station_table(; coords = false, dates = Date(2000):Date(2000, 12, 31)); verbose = false)
        io2 = IOBuffer(); save_generator(io2, gn)
        gn2 = load_generator(IOBuffer(take!(io2)))
        @test fitinfo(gn2).distances === nothing && coords(gn2) === nothing
    end

    @testset "load errors" begin
        unknown = replace(s, "\"ToyGenerators.SeasonalClimatology\"" => "\"OtherPkg.SeasonalClimatology\"",
            "\"_package\":\"ToyGenerators\"" => "\"_package\":\"OtherPkg\"")
        @test_throws "load package OtherPkg first (`using OtherPkg`)" load_generator(IOBuffer(unknown))
        @test_throws "update StochasticWeatherGeneratorsCore" load_generator(IOBuffer(replace(s, "\"format_version\":2" => "\"format_version\":3")))
        @test_throws "written before StochasticWeatherGenerators 2.0; refit" load_generator(
            IOBuffer(replace(s, "\"format_version\":2" => "\"format_version\":1")))
        @test_throws "saved by ToyGenerators v9.0.0 but v0.0.0 is loaded; update ToyGenerators" load_generator(
            IOBuffer(replace(s, "\"_version\":\"0.0.0\"" => "\"_version\":\"9.0.0\"")))
        g3 = @test_logs (:warn, r"RNG derivation 2") load_generator(IOBuffer(replace(s, "\"rng_derivation\":1" => "\"rng_derivation\":2"; count = 1)))
        @test g3 isa FittedGenerator
        @test_throws "not a generator file" load_generator(IOBuffer("{\"a\": 1}"))
        p = SWGC.to_plain(SeasonalClimatology())
        fields = Dict{String,Any}(k => v for (k, v) in p["fields"] if k != "K")
        @test_throws "lacks fields K" SWGC.from_plain(merge(Dict{String,Any}(p), Dict{String,Any}("fields" => fields)))
        @test_throws "register_type(MissingTolerantToy)" save_generator(IOBuffer(), fit(MissingTolerantToy(), t; verbose = false))
        mktempdir() do dir                                                               # a failed save keeps the file
            path = joinpath(dir, "g.swg.json")
            save_generator(path, g)
            before = read(path)
            @test_throws "register_type(MissingTolerantToy)" save_generator(path, fit(MissingTolerantToy(), t; verbose = false))
            @test read(path) == before && load_generator(path)[:TX].σ == g[:TX].σ
            missing_path = joinpath(dir, "absent.json")
            @test_throws "register_type(MissingTolerantToy)" save_generator(missing_path, fit(MissingTolerantToy(), t; verbose = false))
            @test !isfile(missing_path)
        end
        src = read(joinpath(pkgdir(SWGC), "src", "persistence.jl"), String)
        @test !occursin(r"\beval\(|Meta\.parse|include_string", src)                       # never eval
    end
end
