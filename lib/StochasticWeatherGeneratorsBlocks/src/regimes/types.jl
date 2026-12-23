# Regime sources: none, learned by Baum-Welch, or frozen from a fitted HMM and its path.

"""
    NoRegimes()

The regime source of a generator without regimes (one regime).
"""
struct NoRegimes <: SWGC.AbstractRegimeSource end

"""
    TwoStage(; regimes = nothing, decode = Viterbi(), blocks...)

The algorithm of the product generators: it fits the regimes first, decodes their path, then fits each block given
the path.

`decode = Posterior()` fits the blocks with the posterior probability of each regime on each day as weights, in place
of the Viterbi path; it takes the rain occurrence of the regimes and a `Spliced` amount, without a dependence.
Experimental: may change in minor releases.

`regimes` is the estimator of the regimes ([`BaumWelch`](@ref), [`SpatialEM`](@ref) or a `Chain` of them), and each
block is given by name, as in `RR = (amount = MixtureEM(maxiter = 100),)`: an estimator or a NamedTuple of the
estimators of its parts (`occurrence`, `amount` and `dependence` for a `Rain`; `tail` and `weight` for a `Spliced`
amount; `dynamics` and `dependence` for a `Variable`). What is not given takes its default when the fit starts.
"""
struct TwoStage{R,D,B<:NamedTuple} <: SWGC.AbstractFitAlgorithm
    regimes::R
    decode::D
    blocks::B
end
function TwoStage(; regimes = nothing, decode = Viterbi(), blocks...)
    decode isa Union{Viterbi,Posterior} || throw(ArgumentError("decode must be Viterbi() or Posterior(), got $(repr(decode))"))
    return TwoStage(regimes, decode, NamedTuple(blocks))
end

# ---------------------------------------------------------------- learned regimes

"""
    AbstractRegimeEmission

The law of the observations given the regime, from which [`Regimes`](@ref) learns the regimes: [`Independent`](@ref)
or [`Spatial`](@ref).
"""
abstract type AbstractRegimeEmission end

"""
    Independent()

The emission of [`Regimes`](@ref) whose stations are independent given the regime.
"""
struct Independent <: AbstractRegimeEmission end

"""
    emission_variables(E::AbstractRegimeEmission)

Return the derived quantities that a block must produce for the emission `E` to learn the regimes from it.
"""
emission_variables(::AbstractRegimeEmission) = (:occurrence,)

# the names of the blocks of `p` that produce what the emission of its regimes learns from
function _emission_blocks(p)
    E = p.regimes isa Regimes ? p.regimes.emission : Independent()
    qs = emission_variables(E)
    return [name for (name, b) in pairs(p.blocks) if all(q -> q in derived_quantities(b), qs)]
end

"""
    Regimes(; K = 4, season = 1, order_by = :wetness, ref_station = 1, emission = Independent())
    Regimes(hmm, path; stations = nothing)
    Regimes(frozen::FrozenRegimes)
    Regimes(g::FittedGenerator)

Regime source learned from the rain occurrence by a periodic HMM with `K` regimes, whose transitions have
trigonometric degree `season`.

`emission = Independent()` makes the stations independent given the regime, and a [`Spatial`](@ref) ties them by a
latent Gaussian field. The regimes are sorted from the wettest (`order_by = :wetness`), and `ref_station` is the station that
orders the starts of the fit. `Regimes(hmm, path)` freezes the SmoothPeriodicStatsModels HMM `hmm` and its regime path
(a table with a date and a `z` column, or `(dates, z)`); `Regimes(g)` freezes the regimes of a fitted generator.
"""
struct Regimes{S} <: SWGC.AbstractRegimeSource
    K::Int
    season::Int
    order_by::Symbol
    ref_station::Int
    emission::S
end

function Regimes(; K = 4, season = 1, order_by = :wetness, ref_station = 1, emission = Independent())
    (K isa Integer && !(K isa Bool)) || throw(ArgumentError(
        "K must be an integer of at least 2, got $(repr(K)); compare several K by fitting each one"))
    K >= 2 || throw(ArgumentError("K must be at least 2 (use NoRegimes() for one regime), got $K"))
    season = _check_season(season, "Regimes")
    emission isa AbstractRegimeEmission || throw(ArgumentError(
        "emission must be Independent() or Spatial(…), got a $(typeof(emission))"))
    order_by in (:wetness, :none) ||
        throw(ArgumentError("order_by must be :wetness or :none, got $(repr(order_by))"))
    (ref_station isa Integer && ref_station >= 1) ||
        throw(ArgumentError("ref_station must be a station index of at least 1, got $(repr(ref_station))"))
    return Regimes(Int(K), season, order_by, Int(ref_station), emission)
end

# ---------------------------------------------------------------- frozen regimes

"""
    FrozenRegimes

Regimes taken from a fitted emission HMM `hmm` and its regime `path` over `dates`, with the stations and coordinates it
was fitted on.

`name` is the pretrained name, and `external` tells a path given by the user from one decoded by a fit.
"""
struct FrozenRegimes{H} <: SWGC.AbstractRegimeSource
    hmm::H                                    # SmoothARPeriodicHMM | SmoothARPeriodicHMMSpatial
    path::Vector{Int}
    dates::Vector{Date}
    stations::Union{Nothing,Vector{String}}   # emission station ids as strings
    coords::Union{Nothing,NamedTuple}
    name::Union{Nothing,Symbol}               # pretrained name (printing)
    external::Bool                            # true for Regimes(hmm, path)

    function FrozenRegimes{H}(hmm, path, dates, stations, coords, name, external) where {H}
        hmm isa _SPSMHMM || throw(ArgumentError(
            "the HMM of frozen regimes must be a SmoothARPeriodicHMM or a SmoothARPeriodicHMMSpatial, got a $(typeof(hmm))"))
        length(path) == length(dates) || throw(ArgumentError(
            "frozen regimes: the path has $(length(path)) values for $(length(dates)) dates"))
        isempty(dates) && throw(ArgumentError("frozen regimes: the path is empty"))
        for i in 2:length(dates)
            dates[i] - dates[i-1] == Day(1) || throw(ArgumentError(
                "frozen regimes: dates must be consecutive days, but $(dates[i-1]) is followed by $(dates[i])"))
        end
        K = _hmm_K(hmm)
        lo, hi = extrema(path)
        (1 <= lo && hi <= K) || throw(ArgumentError(
            "frozen regimes: labels must lie in 1:$K, the number of states of the HMM, found $lo to $hi"))
        return new{H}(hmm, path, dates, stations, coords, name, external)
    end
end
FrozenRegimes(hmm::H, path, dates, stations, coords, name, external) where {H} =
    FrozenRegimes{H}(hmm, path, dates, stations, coords, name, external)

Regimes(f::FrozenRegimes) = f

# the date and regime columns of a path given as a table or as `(dates, z)`
function _path_columns(path)
    path isa Tuple && length(path) == 2 && return _path_vectors(path[1], path[2])
    names = try
        collect(Symbol, propertynames(path))
    catch
        throw(ArgumentError("the path must be a table with a date and a regime column, or (dates, z), got a $(typeof(path))"))
    end
    dcol = filter(n -> uppercase(String(n)) in ("DATE", "TIME"), names)
    zcol = filter(n -> lowercase(String(n)) in ("z", "zhat", "z_hat", "regime", "regimes"), names)
    length(dcol) == 1 || throw(ArgumentError(
        "the path table needs one date column (DATE or time); its columns are $(join(names, ", "))"))
    length(zcol) == 1 || throw(ArgumentError(
        "the path table needs one regime column (z, z_hat or regime); its columns are $(join(names, ", "))"))
    return _path_vectors(getproperty(path, only(dcol)), getproperty(path, only(zcol)))
end

function _path_vectors(dts, z)
    all(d -> d isa Dates.AbstractTime, dts) || throw(ArgumentError("the path dates must be Date values"))
    all(k -> k isa Integer && !(k isa Bool), z) || throw(ArgumentError("the path regimes must be integers"))
    return Date[Date(d) for d in dts], Int[k for k in z]
end

function Regimes(hmm, path; stations = nothing)
    dts, z = _path_columns(path)
    st = stations === nothing ? nothing : String[string(s) for s in stations]
    return FrozenRegimes(hmm, z, dts, st, nothing, nothing, true)
end

function Regimes(g::SWGC.FittedGenerator)
    alg = SWGC.spec(g)
    alg isa AbstractProductClass || throw(ArgumentError(
        "Regimes(g) needs a generator built on the product engine, got $(nameof(typeof(alg)))"))
    R = SWGC.params(g).regimes
    (R isa FittedRegimes && R.K >= 2) || throw(ArgumentError(
        "the generator has one regime; there is nothing to freeze (use NoRegimes())"))
    R.source isa FrozenRegimes && return R.source
    s = SWGC.sites(g)
    coords = haskey(s, :LAT) && haskey(s, :LON) ? (LAT = collect(s.LAT), LON = collect(s.LON)) : nothing
    return FrozenRegimes(R.hmm, R.fullpath, R.fulldates, String[string(x) for x in SWGC.stations(g)], coords, nothing, false)
end

# number of regimes of a source
_nregimes(::NoRegimes) = 1
_nregimes(r::Regimes) = r.K
_nregimes(f::FrozenRegimes) = _hmm_K(f.hmm)
