# Scores of simulations of the test years against the observations, appended to `validation.csv`.
#
#     julia -t 4 --project=benchmark benchmark/validation.jl
#
# `VALIDATION_DATASETS` (default `france10,codepaper37`), `VALIDATION_MODELS` (default all) and `VALIDATION_NSIM`
# (default 100) restrict the run. `codepaper37` reads the ECA&D files of the folder `SWG_CODEPAPER_DATA` and keeps
# the stations without missing values; it is skipped when the variable is unset.
# The paper model runs with the reduced settings of the fast tutorial, as in `baseline.jl`.
# Each model is fitted once, so the first dataset includes compilation; `simulate` is warmed up by one member.

using CSV, DataFrames, Dates, Logging
using Distributions: Exponential, Uniform
using OptimizationOptimJL: NelderMead, LBFGS
using LineSearches: BackTracking
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime
using StochasticWeatherGeneratorsCore: WeatherData, dates, stations
using StochasticWeatherGeneratorsNonParametrics, StochasticWeatherGeneratorsValidation

const NSIM = parse(Int, get(ENV, "VALIDATION_NSIM", "100"))
const DATASETS = split(get(ENV, "VALIDATION_DATASETS", "france10,codepaper37"), ",")
const OUT = joinpath(@__DIR__, "validation.csv")
const COMMIT = try
    readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
catch
    "unknown"
end

# `(data, last_train_year)`, or `nothing` when the data are not available
function load_dataset(name)
    if name == "france10"
        return example_data(:france10_rr), 1999
    elseif name == "codepaper37"
        dir = get(ENV, "SWG_CODEPAPER_DATA", "")
        if isempty(dir)
            println("skipping codepaper37: SWG_CODEPAPER_DATA is not set")
            return nothing
        end
        ids = sort([parse(Int, m[1]) for f in readdir(dir) for m in [match(r"^RR_STAID0*(\d+)\.txt$", f)] if m !== nothing])
        span = (Date(1973), Date(2023, 12, 31))
        raw = with_logger(NullLogger()) do
            read_stations(ECA(), ids, dir; var = "RR", dates = span, stations_file = joinpath(dir, "stations.txt"))
        end
        n = length(span[1]:Day(1):span[2])
        complete = combine(groupby(raw, :STAID), :RR => (r -> length(r) == n && !any(ismissing, r)) => :complete)
        keep = Set(complete.STAID[complete.complete])
        println("codepaper37: $(length(keep)) of $(length(ids)) stations have no missing value")
        df = raw[in.(raw.STAID, Ref(keep)), :]
        disallowmissing!(df, :RR)
        return df, 2007
    end
    throw(ArgumentError("unknown dataset $name"))
end

margins() = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2); at = 1.0, weight = SeasonalProbability(season = 2))
tail() = MaximumLikelihood(init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 2000,
    pooled_maxiters = 1000, additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1))

field() = ConditionalField(GneitingMatern; lag = 10, ties = :jitter, resolution = 0.1)

# each model with the algorithm that fits it (`nothing`: its default)
const MODELS = [
    "regimehmm" => () -> (RegimeHMM(K = 4, RR = Rain(occurrence = Occurrence(memory = 1, season = 1),
        dependence = MultisiteGaussian(by = :regime))), nothing),
    "wilks1998" => () -> (Wilks1998(amount = Mixture(Exponential, 2)), nothing),
    "knn" => () -> (KNNResampler(), nothing),
    "paper_reduced" => () -> (RegimeHMM(regimes = Regimes(K = 4, emission = Spatial(range0 = 500)),
            RR = Rain(amount = margins(), dependence = field())),
        TwoStage(regimes = SpatialEM(QMC_m = 30, pair_fraction = 0.3, maxiter = 3, maxiters_R = 100),
            RR = (amount = (tail = tail(),), dependence = PairwiseCensored(maxdist = 2 // 3, maxlag = 10, maxiters = 20)))),
]

const RUN_MODELS = split(get(ENV, "VALIDATION_MODELS", join(first.(MODELS), ",")), ",")

const SOLVER = LBFGS(linesearch = BackTracking())

# the statistics, `test` giving the observed thresholds
function statistics(test)
    q = station_quantile(test; p = 0.95)
    return [
        "wet_probability" => wet_probability,
        "mean_wet_amount" => mean_wet_amount,
        "monthly_total_q90" => d -> monthly_total_quantile(d; p = 0.9),
        "monthly_total_std" => monthly_total_std,
        "mean_dry_spell" => d -> mean_spell(d; wet = false),
        "mean_wet_spell" => d -> mean_spell(d; wet = true),
        "dry_spell_distribution" => d -> spell_distribution(d; wet = false),
        "pair_probability_lag0" => d -> pair_probability(d; lag = 0),
        "pair_probability_lag1" => d -> pair_probability(d; lag = 1),
        "amount_correlation" => amount_correlation,
        "region_share_pmf_wet" => d -> region_share_pmf(d; threshold = 0),
        "region_share_autocor" => region_share_autocor,
        "region_share_pmf_q95" => d -> region_share_pmf(d; threshold = q),
    ]
end

span(x) = "$(first(x)):$(last(x))"

function run_model(name, mname, make, data, train, test)
    # a day before 1956 is kept as the past of the training; codepaper37 starts on the first training day
    window = max(first(dates(train)), Date(1956)):last(dates(train))
    past = train[(last(window) - Day(29)):last(window)]
    testdates = first(dates(test)):last(dates(test))
    gen, alg = make()
    t_fit = @elapsed g = alg === nothing ? fit(gen, data; window, seed = 1, solver = SOLVER, verbose = false) :
                         fit(gen, data, alg; window, seed = 1, solver = SOLVER, verbose = false)
    println("$name $mname fit $(round(t_fit; digits = 1)) s")
    flush(stdout)
    simulate(g, testdates; nsim = 1, seed = 1, past)
    t_sim = @elapsed sims = simulate(g, testdates; nsim = NSIM, seed = 1, past)
    println("$name $mname simulate $(round(t_sim; digits = 1)) s")
    flush(stdout)
    rows = DataFrame()
    for (sname, f) in statistics(test)
        try
            r = compare(f, test, sims; level = 0.95, reference = 100)
            s, ref = r.score, r.reference
            push!(rows, (dataset = name, model = mname, statistic = sname, n = s.n, rmse = s.rmse,
                coverage = s.coverage, coverage_ref_median = ref.coverage.median,
                coverage_ref_lower = ref.coverage.lower, coverage_ref_upper = ref.coverage.upper, crps = s.crps,
                crps_ref_median = ref.crps.median, energy = s.energy, variogram = s.variogram, fit_seconds = t_fit,
                simulate_seconds = t_sim, nsim = NSIM, D = length(stations(test)), train = span(window),
                test = span(testdates), threads = Threads.nthreads(), julia = string(VERSION), commit = COMMIT,
                date = string(today())))
        catch e
            println("FAILED $name $mname $sname: ", sprint(showerror, e, catch_backtrace()))
        end
    end
    nrow(rows) > 0 && CSV.write(OUT, rows; append = isfile(OUT))
    return rows
end

# statistic × model, each cell the RMSE and the coverage, with the reference interval of the coverage
function print_table(name, rows)
    models = unique(rows.model)
    cell(r) = string(round(r.rmse; sigdigits = 3), "  ", round(r.coverage; digits = 2), " [",
        round(r.coverage_ref_lower; digits = 2), ", ", round(r.coverage_ref_upper; digits = 2), "]")
    println("\n$name: rmse  coverage [reference interval]")
    println(rpad("statistic", 26), join(rpad.(models, 30)))
    for s in unique(rows.statistic)
        cells = map(models) do m
            i = findfirst((rows.statistic .== s) .& (rows.model .== m))
            i === nothing ? "-" : cell(rows[i, :])
        end
        println(rpad(s, 26), join(rpad.(cells, 30)))
    end
    for m in models
        r = rows[findfirst(==(m), rows.model), :]
        println("$m: fit $(round(r.fit_seconds; digits = 1)) s, simulate $(round(r.simulate_seconds; digits = 1)) s")
    end
    return nothing
end

for name in DATASETS
    loaded = load_dataset(name)
    loaded === nothing && continue
    df, last_train_year = loaded
    data = WeatherData(df; verbose = false)
    train, test = split_years(data, last_train_year)
    rows = DataFrame()
    for (mname, make) in MODELS
        mname in RUN_MODELS || continue
        try
            append!(rows, run_model(name, mname, make, data, train, test))
        catch e
            println("FAILED $name $mname: ", sprint(showerror, e, catch_backtrace()))
        end
        flush(stdout)
    end
    nrow(rows) > 0 && print_table(name, rows)
    flush(stdout)
end
