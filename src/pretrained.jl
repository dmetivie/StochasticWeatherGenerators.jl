# Pretrained regime models shipped in `assets/pretrained`, returned as frozen regimes.

const PRETRAINED_FORMAT = "StochasticWeatherGenerators.pretrained.regime_hmm"
const PRETRAINED_NAMES = (:france10_K4_d1_m1,)

"""
    pretrained()
    pretrained(name::Symbol) -> FrozenRegimes

The names of the pretrained regime models, or the model `name` as frozen regimes: its HMM, regime path, stations and coordinates.

`Regimes(pretrained(:france10_K4_d1_m1))` is the regime source of a generator fitted with these regimes.
"""
pretrained() = collect(PRETRAINED_NAMES)

function pretrained(name::Symbol)
    name in PRETRAINED_NAMES || throw(ArgumentError(
        "unknown pretrained model :$name; available: $(join(repr.(PRETRAINED_NAMES), ", "))"))
    return _load_pretrained(pkgdir(@__MODULE__, "assets", "pretrained", "$name.json"), name)
end

function _load_pretrained(file::AbstractString, name::Union{Nothing,Symbol} = nothing)
    isfile(file) || throw(ArgumentError("pretrained file not found: $file"))
    raw = try
        JSON.parsefile(file; dicttype = Dict{String,Any})
    catch e
        e isa ArgumentError || rethrow()
        throw(ArgumentError("pretrained file $file is not valid JSON: $(first(split(e.msg, '\n')))"))
    end
    return _frozen_from_dict(raw, name)
end

function _need(x, keys...)
    x isa AbstractDict || throw(ArgumentError("expected a JSON object, got a $(typeof(x))"))
    for k in keys
        haskey(x, k) || throw(ArgumentError("missing key `$k`"))
    end
end

_isint(k) = k isa Integer && !(k isa Bool)

# nested vectors, first index outermost, into an array of size `dims`
function _dense(v, dims, name)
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
            vᵢ isa Real && !(vᵢ isa Bool) && isfinite(vᵢ) || throw(ArgumentError("`$name` holds a non-finite or non-numeric value along dimension $d"))
            A[idx..., i] = vᵢ
        else
            _fill!(A, vᵢ, (idx..., i), name)
        end
    end
    return A
end

# the file as arrays, after checking its format, version, shapes and path
function _parse_pretrained(x)
    _need(x, "format", "format_version", "model", "stations", "regime_path")
    x["format"] == PRETRAINED_FORMAT || throw(ArgumentError("format is $(x["format"]), not $PRETRAINED_FORMAT"))
    x["format_version"] == 1 || throw(ArgumentError("format_version $(x["format_version"]) is not supported"))
    m = x["model"]
    _need(m, "K", "T", "D", "memory", "degree", "a", "theta_A", "theta_B")
    dims = (m["K"], m["T"], m["D"], m["memory"], m["degree"])
    all(_isint, dims) || throw(ArgumentError("K, T, D, memory and degree must be integers"))
    K, T, D, memory, degree = dims
    (K >= 2 && D >= 1 && memory >= 0 && degree >= 1) ||
        throw(ArgumentError("K must be at least 2, D at least 1, memory at least 0 and degree at least 1"))
    T == 366 || throw(ArgumentError("T = $T is not supported: pretrained models use the 366 days of `dayofyear_Leap`"))
    get(m, "calendar", "dayofyear_Leap") == "dayofyear_Leap" ||
        throw(ArgumentError("calendar $(m["calendar"]) is not supported, only dayofyear_Leap"))
    a = _dense(m["a"], (K,), "a")
    θᴬ = _dense(m["theta_A"], (K, K - 1, 2degree + 1), "theta_A")
    θᴮ = _dense(m["theta_B"], (K, D, 2^memory, 2degree + 1), "theta_B")
    s = x["stations"]
    _need(s, "STAID", "LAT", "LON")
    all(length(s[k]) == D for k in ("STAID", "LAT", "LON")) || throw(ArgumentError("stations must list D = $D sites"))
    all(_isint, s["STAID"]) || throw(ArgumentError("station ids must be integers"))
    all(c -> c isa Real && !(c isa Bool), s["LAT"]) && all(c -> c isa Real && !(c isa Bool), s["LON"]) ||
        throw(ArgumentError("station coordinates must be numbers"))
    p = x["regime_path"]
    _need(p, "first_date", "last_date", "z")
    p["first_date"] isa AbstractString && p["last_date"] isa AbstractString ||
        throw(ArgumentError("first_date and last_date must be date strings"))
    dts = Date(p["first_date"]):Day(1):Date(p["last_date"])
    length(p["z"]) == length(dts) ||
        throw(ArgumentError("the regime path has $(length(p["z"])) days, its dates $(length(dts))"))
    all(k -> _isint(k) && 1 <= k <= K, p["z"]) || throw(ArgumentError("the regime path has labels outside 1:$K"))
    maximum(dayofyear_Leap, dts) <= T || throw(ArgumentError("T = $T does not cover the days of the regime path"))
    return (; K, T, D, memory, degree, a, θᴬ, θᴮ, STAID = Int.(s["STAID"]), LAT = Float64.(s["LAT"]),
        LON = Float64.(s["LON"]), dates = collect(dts), z = Int.(p["z"]))
end

# the frozen regimes of a parsed file, after comparing its `check` block with the curves of the model
function _frozen_from_dict(x, name::Union{Nothing,Symbol} = nothing)
    p = _parse_pretrained(x)
    hmm = SPSM.SmoothARPeriodicHMM(p.a, p.θᴬ, p.θᴮ, p.T)
    _check_pretrained(x, p, hmm)
    label = name !== nothing ? name : haskey(x, "name") ? Symbol(x["name"]) : nothing
    return Blocks.FrozenRegimes(hmm, p.z, p.dates, string.(p.STAID), (LAT = p.LAT, LON = p.LON), label, false)
end

# `A` and the success probabilities at the days of the `check` block, to 1e-12 relative
function _check_pretrained(x, p, hmm)
    _need(x, "check")
    c = x["check"]
    _need(c, "t", "A", "p_wet")
    ts = c["t"]
    ts isa AbstractVector && length(c["A"]) == length(c["p_wet"]) == length(ts) ||
        throw(ArgumentError("the check block needs `t`, `A` and `p_wet` of the same length"))
    all(t -> _isint(t) && 1 <= t <= p.T, ts) || throw(ArgumentError("the check days must lie in 1:$(p.T)"))
    days = Int[t for t in ts]
    A, P = SPSM.curve(hmm, :A, days), SPSM.curve(hmm, :p, days)
    for (i, t) in enumerate(ts)
        isapprox(_dense(c["A"][i], (p.K, p.K), "check A"), A[:, :, i]; rtol = 1e-12) ||
            throw(ArgumentError("check failed: A at t = $t"))
        isapprox(_dense(c["p_wet"][i], (p.K, p.D, 2^p.memory), "check p_wet"), P[:, :, :, i]; rtol = 1e-12) ||
            throw(ArgumentError("check failed: P(wet) at t = $t"))
    end
    return nothing
end
