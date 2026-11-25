# Check `assets/pretrained/france10_K4_d1_m1.json` against the `.jld` model it was converted from.
#
#   julia --project=test/reference test/reference/check_pretrained.jl

import Distributions, SmoothPeriodicStatsModels   # JLD finds the stored types by module name
using SmoothPeriodicStatsModels: SmoothARPeriodicHMM, ARPeriodicHMM
using Distributions: succprob
using Dates, JLD, JSON, Test

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const FILE = joinpath(ROOT, "assets", "pretrained", "france10_K4_d1_m1.json")
const JLD_FILE = joinpath(ROOT, "assets", "tuto_1", "hmm_fit_K_4_d_1_m_1.jld")
const FORMAT = "StochasticWeatherGenerators.pretrained.regime_hmm"

dayofyear_Leap(d) = dayofyear(d) + (!isleapyear(d) && month(d) > 2)

# nested vectors, first index outermost, into an array of size `dims`
function dense(v, dims, name)
    A = Array{Float64}(undef, dims)
    _fill!(A, v, (), name)
    return A
end
function _fill!(A, v, idx, name)
    d = length(idx) + 1
    v isa AbstractVector && length(v) == size(A, d) ||
        throw(ArgumentError("`$name` must have size $(size(A)), first index outermost; got a bad length along dimension $d"))
    for (i, vᵢ) in enumerate(v)
        if d == ndims(A)
            vᵢ isa Real || throw(ArgumentError("`$name` holds a non-number along dimension $d"))
            A[idx..., i] = vᵢ
        else
            _fill!(A, vᵢ, (idx..., i), name)
        end
    end
    return A
end

function need(x, keys...)
    for k in keys
        haskey(x, k) || throw(ArgumentError("missing key `$k`"))
    end
end

"""
    load_pretrained(file)

Read a pretrained regime HMM file and check its format, version and shapes.
"""
function load_pretrained(x::AbstractDict)
    need(x, "format", "format_version", "model", "stations", "regime_path")
    x["format"] == FORMAT || throw(ArgumentError("format is $(x["format"]), not $FORMAT"))
    x["format_version"] == 1 || throw(ArgumentError("format_version $(x["format_version"]) is not supported"))
    m = x["model"]
    need(m, "K", "T", "D", "memory", "degree", "a", "theta_A", "theta_B")
    K, T, D, memory, degree = m["K"], m["T"], m["D"], m["memory"], m["degree"]
    a = dense(m["a"], (K,), "a")
    θᴬ = dense(m["theta_A"], (K, K - 1, 2degree + 1), "theta_A")
    θᴮ = dense(m["theta_B"], (K, D, 2^memory, 2degree + 1), "theta_B")
    s = x["stations"]
    need(s, "STAID", "LAT", "LON")
    all(length(s[k]) == D for k in ("STAID", "LAT", "LON")) || throw(ArgumentError("stations must list D = $D sites"))
    p = x["regime_path"]
    need(p, "first_date", "last_date", "z")
    dates = Date(p["first_date"]):Day(1):Date(p["last_date"])
    length(p["z"]) == length(dates) || throw(ArgumentError("the regime path has $(length(p["z"])) days, its dates $(length(dates))"))
    all(in(1:K), p["z"]) || throw(ArgumentError("the regime path has labels outside 1:$K"))
    maximum(dayofyear_Leap, dates) ≤ T || throw(ArgumentError("T = $T does not cover the days of the regime path"))
    return (; K, T, D, memory, degree, a, θᴬ, θᴮ, STAID=Int.(s["STAID"]), dates, z=Int.(p["z"]))
end
load_pretrained(file::AbstractString) = load_pretrained(JSON.parsefile(file; dicttype=Dict{String,Any}))

@testset "pretrained france10_K4_d1_m1" begin
    raw = JSON.parsefile(FILE; dicttype=Dict{String,Any})
    p = load_pretrained(raw)
    @test (p.K, p.T, p.D, p.memory, p.degree) == (4, 366, 10, 1, 1)
    @test p.STAID == [32, 33, 39, 203, 737, 755, 758, 793, 11244, 11249]
    @test p.dates == Date(1956, 1, 1):Day(1):Date(2019, 12, 31)

    # the SPSM 4.1 model rebuilt from the file is the `.jld` model
    jld = JLD.load(JLD_FILE, "hmm")
    @test jld isa ARPeriodicHMM
    m = ARPeriodicHMM(SmoothARPeriodicHMM(p.a, p.θᴬ, p.θᴮ, p.T))
    @test maximum(abs, m.a - jld.a) ≤ 1e-12
    @test maximum(abs, m.A - jld.A) ≤ 1e-12
    @test size(m.B) == size(jld.B) == (4, 366, 10, 2)
    @test maximum(abs, succprob.(m.B) - succprob.(jld.B)) ≤ 1e-12

    # the check block of the file
    c = raw["check"]
    for (i, t) in enumerate(c["t"])
        @test maximum(abs, dense(c["A"][i], (4, 4), "A") - m.A[:, :, t]) ≤ 1e-12
        @test maximum(abs, dense(c["p_wet"][i], (4, 10, 2), "p_wet") - succprob.(m.B[:, t, :, :])) ≤ 1e-12
    end

    # malformed files
    bad(f!) = (r = deepcopy(raw); f!(r); r)
    @test_throws ArgumentError load_pretrained(bad(r -> r["format"] = "other"))
    @test_throws ArgumentError load_pretrained(bad(r -> r["format_version"] = 2))
    @test_throws ArgumentError load_pretrained(bad(r -> delete!(r, "stations")))
    @test_throws ArgumentError load_pretrained(bad(r -> delete!(r["model"], "theta_A")))
    @test_throws ArgumentError load_pretrained(bad(r -> pop!(r["model"]["a"])))
    @test_throws ArgumentError load_pretrained(bad(r -> pop!(r["model"]["theta_B"][2][3][1])))
    @test_throws ArgumentError load_pretrained(bad(r -> r["model"]["theta_B"][1][1][1][1] = "x"))
    @test_throws ArgumentError load_pretrained(bad(r -> r["model"]["T"] = 365))
    @test_throws ArgumentError load_pretrained(bad(r -> pop!(r["regime_path"]["z"])))
    @test_throws ArgumentError load_pretrained(bad(r -> r["regime_path"]["z"][1] = 5))
    @test_throws ArgumentError load_pretrained(bad(r -> pop!(r["stations"]["LAT"])))
end
