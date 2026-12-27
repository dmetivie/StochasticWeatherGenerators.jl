using StochasticWeatherGenerators
using Test

using CSV, DataFrames, Dates, Distributions, JSON, Random, Statistics
import SmoothPeriodicStatsModels
import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
import Makie # loads the plot functions (MakieExt); no backend is needed to build the plots

const SWG = StochasticWeatherGenerators
const SPSM = SmoothPeriodicStatsModels

const WEATHER = joinpath(pkgdir(SWG), "weather_files")
const INRAE_FILE = joinpath(@__DIR__, "data", "INRAE_STATION_TEST.csv")
const PRETRAINED_IDS = [32, 33, 39, 203, 737, 755, 758, 793, 11244, 11249]

message(f) =
    try
        f()
        ""
    catch e
        sprint(showerror, e)
    end

quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

# a synthetic ECA file of the layout `read_stations(ECA(), …)` expects: 20 lines of header, the column names, then the rows
function write_eca(dir, staid, rows; var = "RR")
    folder = mkpath(joinpath(dir, "ECA_blend_$(lowercase(var))"))
    open(joinpath(folder, "$(var)_STAID$(lpad(staid, 6, '0')).txt"), "w") do io
        println(io, "EUROPEAN CLIMATE ASSESSMENT & DATASET (synthetic)")
        foreach(_ -> println(io), 2:20)
        println(io, "STAID, SOUID,    DATE,   $var, Q_$var")
        for (d, v, q) in rows
            println(io, "$(lpad(staid, 6)),   101,$(Dates.format(d, "yyyymmdd")),$(lpad(v, 5)),$(lpad(q, 5))")
        end
    end
end

const EXPECTED_EXPORTS = Set([
    # Core
    :WeatherData, :WeatherSimulation, :FittedGenerator, :Leap366, :NoLeap365, :Day360,
    :fit, :simulate, :decode, :spec, :fitinfo, :params, :loglikelihood, :aic, :aicc, :bic, :dof, :nobs, :icl, :fitalgorithm, :Chain,
    :members, :dates, :stations, :variables, :coords, :distances, :check_complete,
    :transitions, :correlation, :regime_model, :save_generator, :load_generator,
    :longest_spell, :pmf_spell, :monthly_agg, :VCX3,
    # Blocks
    :Regimes, :NoRegimes, :Rain, :Occurrence, :Mixture, :Variable, :Temperature, :AR1, :Difference,
    :MultisiteGaussian, :PairwiseRank, :PearsonResiduals, :MomentMatching, :Monthly, :TwoStage,
    :ProductGenerator, :expand, :curve,
    :Spliced, :Seasonal, :SeasonalProbability, :LogitLeastSquares, :MaximumLikelihood, :CurveTarget, :EGPD, :Spatial,
    :NearestSites,
    # estimators
    :BaumWelch, :SpatialEM, :Viterbi, :OccurrenceFit, :MixtureEM, :AR1Fit, :Independent, :Shrink, :TailGuard,
    # classes
    :RegimeHMM, :Wilks1998,
    # nonparametric classes
    :KNNResampler, :KNNFit,
    # validation
    :wet_probability, :mean_wet_amount, :monthly_total_quantile, :monthly_total_std, :monthly_mean, :monthly_std,
    :mean_spell, :spell_distribution, :station_quantile, :pair_probability, :amount_correlation,
    :correlation_by_distance, :region_share_pmf, :region_share_autocor, :compare, :crps, :energy_score,
    :variogram_score, :split_years,
    # data
    :read_stations, :INRAE, :ECA, :MeteoFrance, :pretrained, :example_data,
    # Distributions
    :Normal, :Gamma, :Exponential, :Weibull, :LogNormal, :Uniform,
    # penalties
    :RidgePenalty, :DifferencePenalty, :CurvePenalty,
    # the direct fit that ends a Chain of the regimes
    :DirectLoglikelihood,
    # plots
    :errorline, :errorline!, :errorscatter, :errorscatter!, :errorlinehist, :errorlinehist!,
    :errorscatterhist, :errorscatterhist!, :map_with_stations,
])

const PUBLIC_UTILITIES = [:StationSource, :collect_data_ECA, :collect_data_ECA!, :collect_data_INRAE, :clean_data,
    :select_in_range_df, :isvalid_data_ECA, :shortname, :dms_to_dd, :haversine, :LLA, :distance_x_to_y,
    :distance_x_to_all_stations, :onefy, :zerofy, :vec_triu, :my_color, :whole_year, :dayofyear_Leap]

@testset "StochasticWeatherGenerators" begin

    @testset "exports and name resolution" begin
        @test Set(n for n in names(SWG) if n != nameof(SWG) && Base.isexported(SWG, n)) == EXPECTED_EXPORTS

        # every exported name resolves next to Distributions, SmoothPeriodicStatsModels and DataFrames
        M = @eval module NameCheck
        using StochasticWeatherGenerators, Distributions, SmoothPeriodicStatsModels, DataFrames
        end
        unresolved = [n for n in EXPECTED_EXPORTS if !isdefined(M, n)]
        @test unresolved == [:AR1]
        @test_broken isdefined(M, :AR1) # SPSM 4.2 exports AR1 as well, public only from SPSM 5.0

        # the same bindings as in SmoothPeriodicStatsModels and Distributions
        for (src, ns) in ((SPSM, (:curve, :fit, :params, :loglikelihood, :RidgePenalty, :DifferencePenalty, :CurvePenalty,
                                  :DirectLoglikelihood)), (Distributions, (:Normal, :Gamma, :LogNormal)))
            for n in ns
                @test getfield(M, n) === getfield(src, n)
            end
        end

        # without SmoothPeriodicStatsModels, AR1 is the block of the package
        M2 = @eval module NameCheck2
        using StochasticWeatherGenerators, Distributions, DataFrames
        end
        @test all(n -> isdefined(M2, n), EXPECTED_EXPORTS)
        @test M2.AR1 === Blocks.AR1

        # the data utilities of version 1 are public and not exported; the fitting code of version 1 is gone
        for n in PUBLIC_UTILITIES
            @test Base.ispublic(SWG, n)
            @test !Base.isexported(SWG, n)
        end
        for n in (:fit_mle_RR, :fit_mle_RO, :fit_AR1, :fit_TN, :rand_RR, :wgen, :longuest_spell)
            @test !isdefined(SWG, n)
        end
    end

    @testset "read_stations(INRAE())" begin
        df = read_stations(INRAE(), [INRAE_FILE])
        @test names(df) == ["DATE", "STAID", "RR", "TN", "TX", "QQ", "ETPP"]
        @test nrow(df) == 60
        @test df.DATE == Date(1990, 1, 1):Day(1):Date(1990, 3, 1)
        @test all(==(99999001), df.STAID)
        @test df.RR[4] == 3.5 && df.RR[1] == 0.0
        @test df.QQ[1] ≈ 5.1 # RG / 100
        @test ismissing(df.TX[10]) && count(ismissing, df.TX) == 1

        # missing values are interpolated on request
        di = read_stations(INRAE(), [INRAE_FILE]; impute = [:TX])
        @test !any(ismissing, di.TX)
        @test di.TX[10] ≈ (di.TX[9] + di.TX[11]) / 2
        @test_logs (:warn, "Missing col TX rows [10]") read_stations(INRAE(), [INRAE_FILE]; warn_missing = [:TX])

        # missing values at the ends of an imputed column: the rows outside its first and last value are dropped
        mktempdir() do dir
            lines = readlines(INRAE_FILE)
            first_row = findfirst(startswith("99999001;"), lines)
            function blank_tx(name, rows)
                out = copy(lines)
                for r in rows
                    fields = split(out[first_row+r-1], ';')
                    fields[6] = ""
                    out[first_row+r-1] = join(fields, ';')
                end
                path = joinpath(dir, name)
                write(path, join(out, "\n"))
                return path
            end
            trailing = read_stations(INRAE(), [blank_tx("trailing.csv", 58:60)]; impute = [:TX])
            @test nrow(trailing) == 57 && trailing.DATE[end] == Date(1990, 2, 26) && !any(ismissing, trailing.TX)
            @test trailing.TX[10] ≈ (trailing.TX[9] + trailing.TX[11]) / 2
            both = read_stations(INRAE(), [blank_tx("both.csv", [1, 2, 60])]; impute = [:TX])
            @test nrow(both) == 57 && both.DATE[1] == Date(1990, 1, 3) && both.DATE[end] == Date(1990, 2, 28)
            @test !any(ismissing, both.TX) && both.QQ == df.QQ[3:59]
            untouched = read_stations(INRAE(), [blank_tx("trailing.csv", 60)])   # without `impute` nothing is dropped
            @test nrow(untouched) == 60 && ismissing(untouched.TX[end])
            @test occursin("all its values are missing", message(() -> read_stations(INRAE(), [blank_tx("none.csv", 1:60)]; impute = [:TX])))
        end

        # several files are stacked, in the order given
        mktempdir() do dir
            second = joinpath(dir, "INRAE_STATION_SECOND.csv")
            write(second, replace(read(INRAE_FILE, String), "99999001;" => "99999002;"))
            two = read_stations(INRAE(), [second, INRAE_FILE])
            @test nrow(two) == 120
            @test unique(two.STAID) == [99999002, 99999001]
            @test isequal(two[61:120, :], df) # TX has a missing value
        end

        # edges
        @test occursin("not found", message(() -> read_stations(INRAE(), [joinpath(@__DIR__, "data", "missing.csv")])))
        @test_throws ArgumentError read_stations(INRAE(), String[])
        @test_throws ArgumentError quietly(() -> read_stations(INRAE(), [joinpath(WEATHER, "stations.txt")])) # not an INRAE file
    end

    @testset "read_stations(ECA())" begin
        # reference: the file read by hand
        raw(id) = CSV.read(joinpath(WEATHER, "ECA_blend_rr", "RR_STAID$(lpad(id, 6, '0')).txt"), DataFrame;
            header = 21, skipto = 22, normalizenames = true, types = Dict(:DATE => Date), dateformat = "yyyymmdd")

        df = @test_logs (:warn, "STAID 32: 26 missing values of RR") (:warn, "STAID 33: 31 missing values of RR") read_stations(ECA(), [32, 33], WEATHER)
        @test names(df) == ["DATE", "STAID", "RR"]
        @test unique(df.STAID) == [32, 33]
        r32 = raw(32)
        d32 = df[df.STAID.==32, :]
        @test d32.DATE == r32.DATE
        @test sum(r32.Q_RR .== 9) > 0 # the whole file has missing days, flagged 9
        @test ismissing.(d32.RR) == (r32.Q_RR .== 9)
        @test collect(skipmissing(d32.RR)) ≈ 0.1 .* r32.RR[r32.Q_RR.!=9] # millimetres

        # the days kept, the scale, and the coordinates in decimal degrees
        dates = (Date(1956, 1, 1), Date(1956, 12, 31))
        s = read_stations(ECA(), [33, 32], WEATHER; dates, scale = 1, stations_file = joinpath(WEATHER, "stations.txt"))
        @test names(s) == ["DATE", "STAID", "RR", "LAT", "LON"]
        @test unique(s.STAID) == [33, 32] # the order given
        @test nrow(s) == 2 * 366
        @test extrema(s.DATE) == dates
        @test s[s.STAID.==32, :RR] == r32[dates[1].<=r32.DATE.<=dates[2], :RR]
        @test all(≈(47 + 3 / 60 + 33 / 3600), s[s.STAID.==32, :LAT]) # BOURGES +47:03:33
        @test all(≈(2 + 21 / 60 + 34 / 3600), s[s.STAID.==32, :LON]) # +002:21:34
        @test all(≈(1 + 22 / 60 + 44 / 3600), s[s.STAID.==33, :LON]) # TOULOUSE +001:22:44

        # values flagged missing are `missing`, the others are scaled
        mktempdir() do dir
            days = Date(2000, 1, 1):Day(1):Date(2000, 1, 10)
            write_eca(dir, 777, [(d, i == 4 ? -9999 : 10i, i == 4 ? 9 : 0) for (i, d) in enumerate(days)])
            m = @test_logs (:warn, "STAID 777: 1 missing values of RR") read_stations(ECA(), [777], dir)
            @test ismissing(m.RR[4])
            @test collect(skipmissing(m.RR)) ≈ [1, 2, 3, 5, 6, 7, 8, 9, 10]
            @test nrow(m) == 10

            # edges on the synthetic file
            @test occursin("no data between", message(() -> read_stations(ECA(), [777], dir; dates = (Date(2005), Date(2006)))))
            @test occursin("not in the stations file", message(() -> read_stations(ECA(), [777], dir; stations_file = joinpath(WEATHER, "stations.txt"))))
        end

        # edges
        for (ids, dir, kw) in (([99999, 32], WEATHER, (;)), ([32], WEATHER, (var = "TX",)), ([32], joinpath(WEATHER, "nowhere"), (;)),
                               ([32], WEATHER, (stations_file = joinpath(WEATHER, "nowhere.txt"),)))
            @test occursin("not found", message(() -> read_stations(ECA(), ids, dir; kw...)))
        end
        for (ids, kw) in ((Int[], (;)), ([32, 32], (;)), ([32], (dates = (Date(2000), Date(1999)),)),
                          ([32], (dates = [Date(1999), Date(2000)],)))
            @test_throws ArgumentError read_stations(ECA(), ids, WEATHER; kw...)
        end
        @test occursin("header", message(() -> quietly(() -> read_stations(ECA(), [32], WEATHER; header = 18, skipto = 19))))
    end

    @testset "read_stations(ECA()): flat folder and detected header" begin
        mktempdir() do dir
            days = Date(2000, 1, 1):Day(1):Date(2000, 1, 5)
            # no STAID column, the column names after a preamble of any length
            function write_flat(id, npreamble; columns = " SOUID,    DATE,   RR, Q_RR")
                open(joinpath(dir, "RR_STAID$(lpad(id, 6, '0')).txt"), "w") do io
                    println(io, "01-06 SOUID: Source identifier")
                    foreach(i -> println(io, isodd(i) ? "" : "free text, with commas (STAID: $id)"), 1:npreamble)
                    println(io, columns)
                    for (i, d) in enumerate(days)
                        println(io, "104894,$(Dates.format(d, "yyyymmdd")),$(lpad(i == 2 ? -9999 : 10i, 5)),$(lpad(i == 2 ? 9 : i == 3 ? 1 : 0, 5))")
                    end
                end
            end
            write_flat(31, 3)
            write_flat(32, 40)
            stations = joinpath(dir, "stations.txt")
            write(stations, """
                Station list

                01-05 STAID  : Station identifier

                STAID,STANAME                                 ,CN,      LAT,       LON,HGHT

                   31,MARSEILLE                               ,FR,+43:18:18,+005:23:48,  75
                   32,BORDEAUX                                ,FR,+44:49:50,-000:41:29,  47
                """)

            df = quietly(() -> read_stations(ECA(), [31, 32], dir; stations_file = stations))
            @test names(df) == ["DATE", "STAID", "RR", "LAT", "LON"]
            @test df.STAID == repeat([31, 32]; inner = 5)
            @test df.DATE == repeat(days; outer = 2)
            @test isequal(df.RR[1:5], [1.0, missing, 3.0, 4.0, 5.0]) # only Q = 9 is missing
            @test df.LON[end] ≈ -(41 / 60 + 29 / 3600)
            @test df.LAT[1] ≈ 43 + 18 / 60 + 18 / 3600

            # the lines given by hand: 1 + 3 lines of preamble, the column names on line 5
            @test isequal(quietly(() -> read_stations(ECA(), [31], dir; header = 5, skipto = 6)), df[1:5, 1:3])
            @test nrow(quietly(() -> read_stations(ECA(), [31], dir; skipto = 7))) == 4
            @test isequal(quietly(() -> read_stations(ECA(), [31], dir; header = 5)), df[1:5, 1:3])

            msg = message(() -> read_stations(ECA(), [33], dir))
            @test occursin("not found", msg) && occursin(joinpath(dir, "ECA_blend_rr", "RR_STAID000033.txt"), msg) &&
                  occursin(joinpath(dir, "RR_STAID000033.txt"), msg)
            write_flat(34, 2; columns = "no column names")
            @test occursin("no line of column names", message(() -> read_stations(ECA(), [34], dir)))
            write(stations, "nothing here\n")
            @test occursin("no line of column names", message(() -> read_stations(ECA(), [31], dir; stations_file = stations)))

            # the subfolder of the variable comes first
            mkdir(joinpath(dir, "ECA_blend_rr"))
            @test occursin("not found", message(() -> read_stations(ECA(), [31], dir)))
        end

        # the maximum temperatures shipped flat in `weather_files`
        tx = quietly(() -> read_stations(ECA(), [31], WEATHER; var = "TX", dates = (Date(1897), Date(1897, 1, 3))))
        @test tx.STAID == [31, 31, 31] && tx.TX ≈ [11.6, 12.3, 13.0]
    end

    @testset "read_stations(MeteoFrance())" begin
        msg = message(() -> read_stations(MeteoFrance(), [1, 2], "path"; var = "RR"))
        @test occursin("disabled", msg) && occursin("2024", msg)
        @test_throws ArgumentError read_stations(MeteoFrance())
        @test INRAE() isa SWG.StationSource && ECA() isa SWG.StationSource && MeteoFrance() isa SWG.StationSource
        @test_throws MethodError read_stations(SWG.INRAE(), 32)
    end

    @testset "pretrained" begin
        @test pretrained() == [:france10_K4_d1_m1]
        fr = pretrained(:france10_K4_d1_m1)
        @test fr isa Blocks.FrozenRegimes
        @test fr.name === :france10_K4_d1_m1
        @test !fr.external
        @test fr.hmm isa SPSM.SmoothARPeriodicHMM
        @test fr.dates == Date(1956, 1, 1):Day(1):Date(2019, 12, 31)
        @test length(fr.path) == length(fr.dates) == 23376
        @test fr.stations == string.(PRETRAINED_IDS)
        @test keys(fr.coords) == (:LAT, :LON)
        @test length(fr.coords.LAT) == length(fr.coords.LON) == 10
        @test fr.coords.LAT[1] ≈ 47 + 3 / 60 + 33 / 3600 # BOURGES
        @test fr.coords.LON[8] ≈ -(1 + 56 / 60 + 22 / 3600) # PTE DE LA HAGUE
        @test size(curve(fr.hmm, :A)) == (4, 4, 366)
        @test size(curve(fr.hmm, :p)) == (4, 10, 2, 366)
        @test Regimes(fr) === fr

        # the regime path is the one shipped with the tutorials
        z = CSV.read(joinpath(pkgdir(SWG), "assets", "tuto_1", "z_hat_K_4_d_1_m_1.csv"), DataFrame)
        @test z.DATE == fr.dates && z.z == fr.path

        # the curves follow the stated conventions: basis [1, cos, sin], logistic, softmax with regime K as reference
        raw = JSON.parsefile(joinpath(pkgdir(SWG), "assets", "pretrained", "france10_K4_d1_m1.json"); dicttype = Dict{String,Any})
        θᴮ, θᴬ = raw["model"]["theta_B"], raw["model"]["theta_A"]
        for t in (1, 60, 183, 366), (k, j, h) in ((1, 1, 1), (2, 5, 2), (4, 10, 2))
            x = [1, cos(2π * t / 366), sin(2π * t / 366)]
            @test curve(fr.hmm, :p)[k, j, h, t] ≈ 1 / (1 + exp(-sum(x .* θᴮ[k][j][h]))) rtol = 1e-12
        end
        for t in (1, 60, 183, 366), k in 1:4
            x = [1, cos(2π * t / 366), sin(2π * t / 366)]
            e = [exp(sum(x .* θᴬ[k][l])) for l in 1:3]
            @test curve(fr.hmm, :A)[k, :, t] ≈ [e ./ (1 + sum(e)); 1 / (1 + sum(e))] rtol = 1e-12
        end

        # each call reads the file again
        pretrained(:france10_K4_d1_m1).path[1] = 0
        @test pretrained(:france10_K4_d1_m1).path[1] == fr.path[1]

        # an unknown name lists the available ones
        msg = message(() -> pretrained(:france10_K5))
        @test occursin("unknown pretrained model :france10_K5", msg) && occursin(":france10_K4_d1_m1", msg)
        @test_throws ArgumentError pretrained(Symbol("../Project"))
    end

    @testset "malformed pretrained files" begin
        file = joinpath(pkgdir(SWG), "assets", "pretrained", "france10_K4_d1_m1.json")
        raw = JSON.parsefile(file; dicttype = Dict{String,Any})
        bad(f!) = (r = deepcopy(raw); f!(r); r)
        load(r) = SWG._frozen_from_dict(r)

        @test load(raw) isa Blocks.FrozenRegimes
        @test load(raw).path == pretrained(:france10_K4_d1_m1).path
        @test load(raw).name === :france10_K4_d1_m1 # the name stored in the file

        θᴮ₁(r) = r["model"]["theta_B"][1][1][1]
        for f! in (r -> r["format"] = "other", r -> r["format_version"] = 2, r -> delete!(r, "stations"),
                   r -> delete!(r, "check"), r -> delete!(r["model"], "theta_A"), r -> pop!(r["model"]["a"]),
                   r -> pop!(r["model"]["theta_B"][2][3][1]), r -> θᴮ₁(r)[1] = "x", r -> θᴮ₁(r)[1] = Inf, r -> θᴮ₁(r)[1] = true,
                   r -> r["model"]["T"] = 365, r -> r["model"]["K"] = 3, r -> r["model"]["K"] = "4",
                   r -> r["model"]["calendar"] = "noleap", r -> pop!(r["regime_path"]["z"]), r -> r["regime_path"]["z"][1] = 5,
                   r -> r["regime_path"]["first_date"] = 1956, r -> r["regime_path"]["last_date"] = "2019-13-45",
                   r -> pop!(r["stations"]["LAT"]), r -> r["stations"]["STAID"][1] = "32", r -> r["stations"]["LON"][2] = nothing,
                   r -> r["model"] = [1, 2],
                   # a malformed check block
                   r -> r["check"]["t"][1] = 400, r -> pop!(r["check"]["t"]), r -> delete!(r["check"], "p_wet"))
            @test_throws ArgumentError load(bad(f!))
        end

        # the check block catches a changed coefficient
        for f! in (r -> θᴮ₁(r)[1] += 1e-6, r -> r["check"]["A"][2][1][1] += 1e-6, r -> r["check"]["p_wet"][4][4][10][2] += 1e-6)
            @test occursin("check failed", message(() -> load(bad(f!))))
        end
        @test load(bad(r -> r["check"]["A"][1][1][1] += 1e-14)) isa Blocks.FrozenRegimes # within 1e-12

        # files
        mktempdir() do dir
            good = joinpath(dir, "good.json")
            write(good, JSON.json(raw))
            @test SWG._load_pretrained(good, :mine).name === :mine
            @test SWG._load_pretrained(good).path == pretrained(:france10_K4_d1_m1).path

            broken = joinpath(dir, "broken.json")
            write(broken, "{\"format\": ")
            @test occursin("not valid JSON", message(() -> SWG._load_pretrained(broken)))
            array = joinpath(dir, "array.json")
            write(array, "[1, 2, 3]")
            @test occursin("JSON object", message(() -> SWG._load_pretrained(array)))
            changed = joinpath(dir, "changed.json")
            write(changed, JSON.json(bad(r -> r["format"] = "other")))
            @test occursin("format is other", message(() -> SWG._load_pretrained(changed)))
            @test occursin("not found", message(() -> SWG._load_pretrained(joinpath(dir, "absent.json"))))
        end
    end

    @testset "example_data" begin
        @test example_data() == [:france10_rr]
        msg = message(() -> example_data(:france10_tx))
        @test occursin("unknown example dataset :france10_tx", msg) && occursin(":france10_rr", msg)

        df = example_data(:france10_rr)
        days = Date(1955, 12, 31):Day(1):Date(2019, 12, 31)
        @test names(df) == ["DATE", "STAID", "RR", "LAT", "LON"]
        @test nrow(df) == 10 * length(days)
        @test unique(df.STAID) == PRETRAINED_IDS # the stations of the pretrained model, in its order
        @test all(g -> g.DATE == days, groupby(df, :STAID))
        @test eltype(df.RR) == Float64 && all(>=(0), df.RR)
        @test 0.0 < mean(df.RR .> 0) < 1

        # coordinates of the pretrained model, rain in mm
        fr = pretrained(:france10_K4_d1_m1)
        coords = combine(groupby(df, :STAID), :LAT => only ∘ unique => :LAT, :LON => only ∘ unique => :LON)
        @test coords.LAT ≈ fr.coords.LAT && coords.LON ≈ fr.coords.LON
        raw = CSV.read(joinpath(WEATHER, "ECA_blend_rr", "RR_STAID000203.txt"), DataFrame;
            header = 21, skipto = 22, normalizenames = true, types = Dict(:DATE => Date), dateformat = "yyyymmdd")
        raw = raw[days[1].<=raw.DATE.<=days[end], :]
        @test df[df.STAID.==203, :RR] ≈ 0.1 .* raw.RR
    end

    @testset "T0: the pretrained regimes on three stations" begin
        obs = example_data(:france10_rr)
        obs = obs[obs.STAID.∈Ref(PRETRAINED_IDS[1:3]).&&Date(1980).<=obs.DATE.<=Date(2009, 12, 31), :]
        g = fit(RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1))), obs; seed = 1, verbose = false)
        sims = simulate(g, Date(2000):Day(1):Date(2000, 12, 31); nsim = 3, seed = 2)
        out = DataFrame(sims)

        @test names(out) == ["member", "DATE", "STAID", "RR", "regime"]
        @test nrow(out) == 3 * 3 * 366
        @test unique(out.member) == 1:3 && unique(out.STAID) == PRETRAINED_IDS[1:3]
        @test extrema(out.DATE) == (Date(2000, 1, 1), Date(2000, 12, 31))
        @test all(>=(0), out.RR) && 0.2 < mean(out.RR .> 0) < 0.6
        @test issubset(unique(out.regime), 1:4) && length(unique(out.regime)) > 1

        # the resolved class, the regimes of the file and an occurrence refitted on the three stations
        @test spec(g) == RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1)), RR = Rain())
        @test SWGC.nregimes(g) == 4 && SWGC.stations(g) == PRETRAINED_IDS[1:3]
        @test !g[:RR].occurrence.reused
        fr, d = pretrained(:france10_K4_d1_m1), SWGC.decode(g)
        @test d.regime == fr.path[Dates.value.(d.DATE .- fr.dates[1]) .+ 1] # the frozen path on the days of the fit
    end

    @testset "paper data: pretrained regimes and rain" begin
        fr = pretrained(:france10_K4_d1_m1)
        data = example_data(:france10_rr)
        window = Date(1956):Date(2019, 12, 31)
        g = fit(RegimeHMM(regimes = Regimes(fr), RR = Rain()), data; window, seed = 1, verbose = false)

        # the emission of the regimes is the occurrence model of the rain block
        occ = g[:RR].occurrence
        @test occ isa Blocks.PeriodicOccurrenceParams && occ.reused && occ.dof == 0
        @test SWGC.stations(g) == PRETRAINED_IDS
        @test SWGC.nregimes(g) == 4 && SWGC.nobs(g) == length(window)
        @test Regimes(g) == fr

        # the curves are those of the file: its `check` block is compared with the model at load
        P = curve(fr.hmm, :p)
        for (j, id) in enumerate(PRETRAINED_IDS), h in 1:2
            @test curve(g, :RR, :p; station = id, h) ≈ P[:, j, h, :] rtol = 1e-12
        end

        # the regime path is the one shipped with the tutorials, over all 23 376 days
        z = CSV.read(joinpath(pkgdir(SWG), "assets", "tuto_1", "z_hat_K_4_d_1_m_1.csv"), DataFrame)
        @test SWGC.decode(g).regime == z.z && SWGC.decode(g).DATE == z.DATE
        decoded = SWGC.decode(g, data)
        @test decoded.regime == z.z && decoded.DATE == z.DATE

        # a simulation from the last observed week reproduces the wet frequency and the wet-day amounts
        lastweek = data[Date(2019, 12, 25).<=data.DATE.<=Date(2019, 12, 31), :]
        sims = simulate(g, Date(2020):Day(1):Date(2024, 12, 31); nsim = 3, seed = 3, past = lastweek)
        out = DataFrame(sims)
        @test names(out) == ["member", "DATE", "STAID", "RR", "regime"]
        @test nrow(out) == 3 * 10 * 1827 && unique(out.STAID) == PRETRAINED_IDS
        @test issubset(unique(out.regime), 1:4) && all(>=(0), out.RR)
        fit_days = data[window[1].<=data.DATE.<=window[end], :]
        for id in PRETRAINED_IDS
            o, s = fit_days[fit_days.STAID.==id, :RR], out[out.STAID.==id, :RR]
            @test mean(s .> 0) ≈ mean(o .> 0) atol = 0.03
            @test mean(s[s.>0]) ≈ mean(o[o.>0]) rtol = 0.15
        end

        # the generator is saved with its regimes; `past` holds observations, never a date
        mktempdir() do dir
            file = joinpath(dir, "g.json")
            save_generator(file, g)
            g2 = load_generator(file)
            @test Regimes(g2) == fr && SWGC.decode(g2).regime == z.z
            @test curve(g2, :RR, :p; station = 32, regime = 2) == curve(g, :RR, :p; station = 32, regime = 2)
            past = data[Date(2019, 12, 30).<=data.DATE.<=Date(2019, 12, 31), :]
            when = Date(2020):Day(1):Date(2020, 12, 31)
            @test isequal(DataFrame(simulate(g2, when; nsim = 2, seed = 4, past)), DataFrame(simulate(g, when; nsim = 2, seed = 4, past)))
            @test occursin("not a date", message(() -> simulate(g2, when; nsim = 1, seed = 4, past = Date(2019, 12, 31))))
        end
    end

    @testset "legacy data utilities" begin
        U = SWG
        @test U.onefy(0.0) == 0 && U.onefy(2.5) == 1 && ismissing(U.onefy(missing))
        @test U.onefy(0.3, 0.5) == 0 && U.onefy(0.6, 0.5) == 1
        @test U.zerofy(0.4) == 0.0 && U.zerofy(2.0) == 2.0 && U.zerofy(2.0, 3.0) == 0.0
        @test U.vec_triu([1 2 3; 4 5 6; 7 8 9]) == [4, 7, 8]
        @test U.whole_year(2000) == Date(2000):Day(1):Date(2000, 12, 31)
        @test U.dayofyear_Leap(Date(2000, 3, 1)) == U.dayofyear_Leap(Date(2001, 3, 1)) == 61 # 29 February is day 60
        @test U.dayofyear_Leap(Date(2001, 12, 31)) == 366
        @test U.my_color.(1:4, 4) == [1, 3, 4, 2]
        @test U.shortname("TOULOUSE-BLAGNAC") == "TOULOUSE" && U.shortname("PTE DE LA HAGUE") == "LA HAGUE"

        @test U.dms_to_dd("+47:03:33") ≈ 47.059166666666666
        @test U.dms_to_dd("-001:56:22") ≈ -1.9394444444444445
        @test U.dms_to_dd("+000:30:00") ≈ 0.5 # zero degrees keep their minutes
        @test U.dms_to_dd("-000:09:18") ≈ -(9 / 60 + 18 / 3600) # and their sign
        @test U.dms_to_dd(" +047:03:33") ≈ 47 + 3 / 60 + 33 / 3600

        # distances in km: Paris to London
        @test U.haversine(48.8566, 2.3522, 51.5074, -0.1278; round_Int = false) ≈ 343.6 atol = 0.5
        @test U.haversine(48.8566, 2.3522, 48.8566, 2.3522) == 0
        paris, london = (LAT = 48.8566, LON = 2.3522), (LAT = 51.5074, LON = -0.1278)
        @test U.distance_x_to_y(paris, london) == U.distance_x_to_y(london, paris) == U.haversine(paris.LAT, paris.LON, london.LAT, london.LON)
        # the longitude of the second station is used: same latitude, different longitudes
        @test U.distance_x_to_y((LAT = 45.0, LON = 0.0), (LAT = 45.0, LON = 3.0)) == U.haversine(45.0, 0.0, 45.0, 3.0) > 0
        stations = DataFrame(LAT = [48.8566, 51.5074, 45.0], LON = [2.3522, -0.1278, 3.0])
        @test U.distance_x_to_all_stations(stations[1, :], stations) == [0, U.distance_x_to_y(paris, london), U.distance_x_to_y(paris, (LAT = 45.0, LON = 3.0))]
        @test U.LLA("+47:03:33", "+002:21:34", 161) == U.LLA(47 + 3 / 60 + 33 / 3600, 2 + 21 / 60 + 34 / 3600, 161.0)

        # the data of the bundled stations, by date and quality
        d = U.collect_data_ECA(32, Date(1956), Date(1956, 12, 31), WEATHER, "RR"; skipto = 22, header = 21)
        @test d isa DataFrame && nrow(d) == 366
        @test U.select_in_range_df([d], Date(1956), Day(300)) == [1]
        @test U.select_in_range_df([d], Date(1950), Day(300)) == Int[]
        @test_logs (:warn, r"does not exists") @test U.collect_data_ECA(32, Date(1956), Date(1956, 12, 31), joinpath(WEATHER, "nowhere"), "RR"; skipto = 22, header = 21) === nothing
        @test U.isvalid_data_ECA(32, Date(1956), Date(1956, 12, 31), WEATHER, "RR"; skipto = 22, header = 21)
        @test_logs (:warn, "Starting date of data is 1945-03-01") @test !U.isvalid_data_ECA(32, Date(1900), Date(1956, 12, 31), WEATHER, "RR"; skipto = 22, header = 21)
    end

    include("migration.jl")

    @testset "Makie extension: errorline and errorlinehist" begin
        @test !isnothing(Base.get_extension(SWG, :MakieExt))
        error_message = message

        # one row per x value; NaN are skipped and an all-NaN row gives NaN
        y = [1.0 2.0 3.0; 4.0 NaN 6.0; NaN NaN NaN]
        _, _, p = errorline(1:3, y; errortype = :percentile, percentiles = [0, 100], centertype = :median)
        @test p.y_center[][1:2] == [2.0, 5.0]
        @test p.y_lower[][1:2] == [1.0, 4.0]
        @test p.y_upper[][1:2] == [3.0, 6.0]
        @test all(isnan, (p.y_center[][3], p.y_lower[][3], p.y_upper[][3]))

        _, _, p = errorscatter(y[1:2, :]; errortype = :sem) # x defaults to 1:size(y, 1)
        @test p.x[] == 1:2
        @test p.y_upper[] - p.y_center[] ≈ [std([1, 2, 3]) / sqrt(3), std([4, 6]) / sqrt(2)]
        p.y[] = y[1:2, :] .+ 10 # the plot follows its data
        @test p.y_center[] ≈ [12.0, 15.0]

        # the samples share the bins; each column is the histogram of one sample
        _, _, h = errorlinehist([[1, 1, 2], [2, 3, 3, 3]]; bins = 1:4, normalization = :probability)
        @test h.bin_x[] == [1, 2, 3]
        @test h.bin_y[] ≈ [2/3 0; 1/3 1/4; 0 3/4] atol = 1e-12
        rng = MersenneTwister(1)
        _, _, h = errorlinehist([randn(rng, 100) for _ in 1:3]; bins = 10) # the bins cover every value
        bin_width = h.bin_x[][2] - h.bin_x[][1]
        @test size(h.bin_y[]) == (10, 3)
        @test vec(sum(h.bin_y[]; dims = 1)) * bin_width ≈ ones(3) rtol = 1e-9

        @test occursin("one row per x value", error_message(() -> errorline(1:3, rand(2, 4))))
        @test occursin("errortype", error_message(() -> errorline(1:3, rand(3, 2); errortype = :foo)))
        @test occursin("errorstyle", error_message(() -> errorline(1:3, rand(3, 2); errorstyle = :foo)))
        @test occursin("sorted", error_message(() -> errorlinehist([rand(5)]; bins = [0, 2, 1])))
    end

    @testset "codepaper names next to SpaceTime" begin
        # the umbrella, SpaceTime, Distributions and SmoothPeriodicStatsModels loaded together: each new name has one binding
        M = @eval module NameCheckSpaceTime
        using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime, Distributions, SmoothPeriodicStatsModels
        end
        ST = M.StochasticWeatherGeneratorsSpaceTime
        blocks_names = (:Spliced, :Seasonal, :SeasonalProbability, :LogitLeastSquares, :MaximumLikelihood, :CurveTarget, :EGPD, :Spatial)
        spacetime_names = (:ConditionalField, :PairwiseCensored, :GneitingMatern)

        for n in blocks_names    # exported: see EXPECTED_EXPORTS
            @test getfield(M, n) === getfield(Blocks, n)
        end
        @test M.Uniform === Distributions.Uniform

        # SpaceTime is not a dependency of the umbrella: its names are not re-exported
        for n in spacetime_names
            @test getfield(M, n) === getfield(ST, n)
            @test !isdefined(SWG, n)
        end
        @test !occursin("SpaceTime", read(joinpath(pkgdir(SWG), "Project.toml"), String))
    end

end
