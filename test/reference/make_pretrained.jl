# Convert the regime HMM of the paper tutorial (`assets/tuto_1`) into a plain JSON file,
# `assets/pretrained/france10_K4_d1_m1.json`.
#
#   julia --project=test/reference test/reference/make_pretrained.jl
#
# No network: the stations come from `weather_files/stations.txt` and the Viterbi check reads
# `weather_files/ECA_blend_rr`.

using StochasticWeatherGenerators
using SmoothPeriodicStatsModels
using SmoothPeriodicStatsModels: ARPeriodicHMM, SmoothARPeriodicHMM, viterbi
using CSV, DataFrames, DataFramesMeta, Dates, Distributions
using JLD, JSON, SHA, TOML

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const NAME = "france10_K4_d1_m1"
const SRC = (
    jld="assets/tuto_1/hmm_fit_K_4_d_1_m_1.jld",
    path="assets/tuto_1/z_hat_K_4_d_1_m_1.csv",
    stations="weather_files/stations.txt",
)
const OUT = joinpath(ROOT, "assets", "pretrained", "$NAME.json")
const STAID_EXPECTED = [32, 33, 39, 203, 737, 755, 758, 793, 11244, 11249]
const CHECK_T = [1, 60, 183, 366]
const TOL = 1e-12

src(f) = joinpath(ROOT, f)
git(args...) = readchomp(Cmd(`git -C $ROOT $args`))

# # The model

hmm = JLD.load(src(SRC.jld), "hmm")
θᴬ = JLD.load(src(SRC.jld), "Q_param")
θᴮ = JLD.load(src(SRC.jld), "Y_param")
a, A, B = getfield(hmm, :a), getfield(hmm, :A), getfield(hmm, :B)
K, T, D, nh = size(B)
memory = Int(log2(nh))
degree = (size(θᴮ, 4) - 1) ÷ 2
@assert (K, D, T, memory, degree) == (4, 10, 366, 1, 1)
@assert size(θᴬ) == (K, K - 1, 2degree + 1) && size(θᴮ) == (K, D, nh, 2degree + 1)

# which sign of θᴮ gives the stored success probabilities: SPSM ≥ 4 uses logistic(+P)
p_stored = succprob.(B)
err(θB) = (m = ARPeriodicHMM(a, θᴬ, θB, T);
    (A=maximum(abs, m.A - A), B=maximum(abs, succprob.(m.B) - p_stored)))
err_plus, err_minus = err(θᴮ), err(-θᴮ)
@assert err_plus.A ≤ TOL "θᴬ does not give the stored transitions: $(err_plus.A)"
if err_plus.B ≤ TOL
    θB, sign_note = θᴮ, "as stored: logistic(+X θᴮ) gives succprob.(hmm.B)"
elseif err_minus.B ≤ TOL
    θB, sign_note = -θᴮ, "negated: logistic(-X θᴮ) gave succprob.(hmm.B)"
else
    error("neither sign of θᴮ gives the stored emissions: $(err_plus.B), $(err_minus.B)")
end
println("θᴮ sign: ", sign_note, "; max errors + ", err_plus, ", - ", err_minus)

# # Stations, selected as in tuto_paper.jl

station_all = CSV.read(src(SRC.stations), DataFrame, header=18, normalizenames=true, ignoreemptyrows=true)
station = @chain station_all begin
    @transform(:CN = rstrip.(:CN), :NAME = rstrip.(:STANAME))
    @subset(:STAID .∈ tuple(STAID_EXPECTED))
    @transform(:SHORT = shortname.(:NAME))
end
@assert station.STAID == STAID_EXPECTED
@assert station.SHORT == ["BOURGES", "TOULOUSE", "MARIGNANE", "LUXEMBOURG", "LILLE", "EMBRUN",
    "BASTIA", "LA HAGUE", "CHASSIRON", "ORLY"]

# # The regime path, and Viterbi on the ECA rain files

path = CSV.read(src(SRC.path), DataFrame)
dates = path.DATE
@assert dates == Date(1956, 1, 1):Day(1):Date(2019, 12, 31)
@assert all(in(1:K), path.z)

data = collect_data_ECA.(STAID_EXPECTED, first(dates) - Day(memory), last(dates), joinpath(ROOT, "weather_files"), "RR";
    portion_valid_data=1, skipto=22, header=21)
@assert all(df -> df isa DataFrame && df.DATE == first(dates)-Day(memory):Day(1):last(dates), data)
Yall = BitMatrix(stack([onefy.(df.RR) for df in data]; dims=1))   # D × N
Y_past, Y = Yall[:, 1:memory], Yall[:, 1+memory:end]
ẑ = viterbi(hmm, Y, Y_past; n2t=dayofyear_Leap.(dates))
agreement = sum(ẑ .== path.z) / length(ẑ)
println("Viterbi agreement with the shipped path: ", agreement)

# # The file

nest(x::AbstractVector) = collect(x)
nest(x::AbstractArray) = [nest(selectdim(x, 1, i)) for i in axes(x, 1)]
m = ARPeriodicHMM(a, θᴬ, θB, T)
blob(f) = git("hash-object", f)
last_commit(f) = git("log", "-1", "--format=%H", "--", f)
manifest = TOML.parsefile(joinpath(@__DIR__, "Manifest.toml"))

out = (
    format="StochasticWeatherGenerators.pretrained.regime_hmm",
    format_version=1,
    name=NAME,
    description="Seasonal autoregressive regime HMM of rain occurrence over 10 ECA&D stations in " *
                "France and Luxembourg, fitted on 1956-2019 in the paper tutorial (tuto_paper.jl).",
    model=(
        K=K, T=T, D=D, memory=memory, degree=degree,
        calendar="dayofyear_Leap",
        conventions=(
            t="t = dayofyear_Leap(date) ∈ 1:366; 29 February is t = 60, 1 March is t = 61 in every year",
            basis="X(t) = [1, cos(2πt/T), sin(2πt/T)] (degree 1)",
            A="A[k, l, t] = P(z[n+1] = l | z[n] = k) for a day n of index t: softmax over l of X(t)·theta_A[k][l], with X(t)·theta_A[k][K] = 0",
            B="P(wet at site j | z = k, h) = logistic(X(t)·theta_B[k][j][h]), h = 1 + (site j wet the previous day)",
            a="initial regime distribution",
        ),
        a=a,
        theta_A=nest(θᴬ),
        theta_B=nest(θB),
    ),
    stations=(
        STAID=station.STAID,
        name=station.NAME,
        short_name=station.SHORT,
        country=station.CN,
        LAT=dms_to_dd.(station.LAT),
        LON=dms_to_dd.(station.LON),
        LAT_dms=strip.(station.LAT),
        LON_dms=strip.(station.LON),
        HGHT=station.HGHT,
    ),
    regime_path=(
        first_date=first(dates),
        last_date=last(dates),
        z=path.z,
        note="the Viterbi path shipped with the tutorials (z_hat_K_4_d_1_m_1.csv)",
    ),
    check=(
        t=CHECK_T,
        A=[nest(m.A[:, :, t]) for t in CHECK_T],
        p_wet=[nest(succprob.(m.B[:, t, :, :])) for t in CHECK_T],
        layout="A[i][k][l] = A[k, l, t[i]]; p_wet[i][k][j][h]",
    ),
    source=(
        files=SRC,
        git_blob=map(blob, SRC),
        last_commit=map(last_commit, SRC),
        jld_sha256=bytes2hex(open(sha256, src(SRC.jld))),
        jld_written_by="SmoothPeriodicStatsModels 4 (tuto_paper.jl, keys hmm, hist, Q_param, Y_param)",
        read_with="SmoothPeriodicStatsModels $(only(manifest["deps"]["SmoothPeriodicStatsModels"])["version"])",
        theta_B_sign=sign_note,
        max_abs_error=(A=err_plus.A, p_wet=min(err_plus.B, err_minus.B)),
        viterbi_check="viterbi(hmm, Y, Y_past; n2t) on weather_files/ECA_blend_rr, RR > 0 is wet, Y_past = $(first(dates) - Day(memory))",
        viterbi_agreement=agreement,
        converter="test/reference/make_pretrained.jl",
    ),
)
if agreement < 1
    out = merge(out, (regime_path_redecoded=(first_date=first(dates), last_date=last(dates), z=ẑ),))
end
mkpath(dirname(OUT))
open(OUT, "w") do io
    JSON.json(io, out; pretty=2, inline_limit=100_000)
    println(io)
end
println("wrote ", OUT)
