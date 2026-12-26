# Wall-clock times of loading, fitting and simulating the launch models, appended to `baseline.csv`.
#
#     julia -t 4 --project=benchmark benchmark/baseline.jl
#
# `BASELINE_DATASETS=france10` restricts the run to the 10 stations of `example_data(:france10_rr)` (1990-2019);
# the default also times the ECA&D stations of `weather_files/ECA_blend_rr` (1973-2023, at most 50 missing days).
# The paper model runs with the reduced settings of the fast tutorial (one start, 3 spatial EM iterations), so its
# times are a lower bound of the full fit. Each model is fitted once, so the first dataset includes compilation;
# `simulate` is warmed up by one member before it is timed.

t_load = @elapsed begin
    using CSV, DataFrames, Dates, Logging
    using Distributions: Uniform
    using OptimizationOptimJL: NelderMead, LBFGS
    using LineSearches: BackTracking
    using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime
end

const NSIM = parse(Int, get(ENV, "BASELINE_NSIM", "100"))
const DATASETS = split(get(ENV, "BASELINE_DATASETS", "france10,eca"), ",")
const OUT = joinpath(@__DIR__, "baseline.csv")
const COMMIT = try
    readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
catch
    "unknown"
end

function load_dataset(name)
    files = pkgdir(StochasticWeatherGenerators, "weather_files")
    if name == "france10"
        df = example_data(:france10_rr)
        return df[Date(1990) .<= df.DATE .<= Date(2019, 12, 31), :]
    elseif name == "eca"
        ids = sort(parse.(Int, [m.captures[1] for f in readdir(joinpath(files, "ECA_blend_rr"))
                                for m in [match(r"^RR_STAID0*(\d+)\.txt$", f)] if m !== nothing]))
        raw = with_logger(NullLogger()) do
            read_stations(ECA(), ids, files; var = "RR", dates = (Date(1973), Date(2023, 12, 31)),
                stations_file = joinpath(files, "stations.txt"))
        end
        nmiss = combine(groupby(raw, :STAID), :RR => (r -> count(ismissing, r)) => :missing)
        keep = nmiss.STAID[nmiss.missing .<= 50]
        return transform(raw[raw.STAID .∈ Ref(keep), :], :RR => ByRow(x -> coalesce(x, 0.0)) => :RR)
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
    "wgen" => () -> (Wilks1998(), nothing),
    "paper_reduced" => () -> (RegimeHMM(regimes = Regimes(K = 4, emission = Spatial(range0 = 500)),
            RR = Rain(amount = margins(), dependence = field())),
        TwoStage(regimes = SpatialEM(QMC_m = 30, pair_fraction = 0.3, maxiter = 3, maxiters_R = 100),
            RR = (amount = (tail = tail(),), dependence = PairwiseCensored(maxdist = 2 // 3, maxlag = 10, maxiters = 20)))),
]

const SOLVER = LBFGS(linesearch = BackTracking())

rows = DataFrame(dataset = String[], model = String[], stage = String[], seconds = Float64[], D = Int[], N = Int[],
    nsim = Int[], threads = Int[], julia = String[], commit = String[], date = String[])

record!(dataset, model, stage, s, D, N, nsim) = (push!(rows, (dataset, model, stage, s, D, N, nsim,
    Threads.nthreads(), string(VERSION), COMMIT, string(today()))); println(rpad("$dataset $model $stage", 36), round(s; digits = 2), " s"))

record!("-", "-", "load", t_load, 0, 0, 0)

for name in DATASETS
    obs = load_dataset(name)
    days = sort(unique(obs.DATE))
    window = (first(days) + Day(1)):last(days)
    past = obs[obs.DATE .== first(days), :]
    D, N = length(unique(obs.STAID)), length(window)
    for (mname, make) in MODELS
        gen, alg = make()
        t_fit = @elapsed g = alg === nothing ? fit(gen, obs; window, seed = 1, solver = SOLVER, verbose = false) :
                             fit(gen, obs, alg; window, seed = 1, solver = SOLVER, verbose = false)
        record!(name, mname, "fit", t_fit, D, N, 1)
        simulate(g, window; nsim = 1, seed = 1, past)
        t_sim = @elapsed simulate(g, window; nsim = NSIM, seed = 1, past)
        record!(name, mname, "simulate", t_sim, D, N, NSIM)
    end
end

CSV.write(OUT, rows; append = isfile(OUT))
println("appended $(nrow(rows)) rows to $OUT")
