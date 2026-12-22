# Regime sources: none, learned by Baum-Welch, or frozen from a fitted HMM and its path.

"""
    NoRegimes()

The regime source of a generator without regimes (one regime).
"""
struct NoRegimes <: SWGC.AbstractRegimeSource end

"""
    BIC()

The criterion that selects the number of regimes among a range of `K`.
"""
struct BIC end

"""
    ICL()

Reserved: the integrated completed likelihood criterion.
"""
struct ICL end

"""
    BaumWelch()

The estimator of the regime HMM by the Baum-Welch algorithm.
"""
struct BaumWelch end

"""
    Viterbi()

Decode the regimes by the most likely path.
"""
struct Viterbi end

"""
    Posterior()

Reserved: decode the regimes by their posterior probabilities.
"""
struct Posterior end

"""
    TwoStage(; decode = Viterbi())

The algorithm of the product generators: it fits the regimes first, decodes their path, then fits each block given
the path.
"""
struct TwoStage{D} <: SWGC.AbstractFitAlgorithm
    decode::D
end
function TwoStage(; decode = Viterbi())
    decode isa Posterior && not_available("TwoStage(decode = Posterior())")
    decode isa Viterbi || throw(ArgumentError("decode must be Viterbi(), got $(repr(decode))"))
    return TwoStage(decode)
end

# ---------------------------------------------------------------- learned regimes

"""
    Regimes(; K = 4, season = 1, init = SliceEM(...), em = (...), order_by = :wetness, criterion = BIC(),
            estimator = BaumWelch(), ref_station = 1, additional_loss = nothing, emission = nothing, starts = 1)
    Regimes(hmm, path; stations = nothing)
    Regimes(frozen::FrozenRegimes)
    Regimes(g::FittedGenerator)

Regime source learned from the rain occurrence by a periodic HMM with `K` regimes, or a range of `K` selected by `criterion`.

`Regimes(hmm, path)` freezes the SmoothPeriodicStatsModels HMM `hmm` and its regime path (a table with a date and a
`z` column, or `(dates, z)`); `Regimes(g)` freezes the regimes of a fitted generator.
`init` is a `SliceEM`, a `SmoothARPeriodicHMM` or, with `emission = Spatial()`, a `SmoothARPeriodicHMMSpatial`, with
the sizes and seasons of the fit; `em`
holds `maxiter`, `tol` and `robust`. `emission = nothing` makes the stations independent given the regime, and a
[`Spatial`](@ref) ties them by a latent Gaussian field. With `starts > 1` and a `SliceEM` init, the HMM with independent
stations is fitted from `starts` random starts and the one of largest loglikelihood is kept.
"""
struct Regimes{KT,I,E,P,S} <: SWGC.AbstractRegimeSource
    K::KT
    season::Int
    init::I
    em::E
    order_by::Symbol
    criterion::Any
    estimator::Any
    ref_station::Int
    additional_loss::P
    emission::S
    starts::Int
end

Regimes(K, season, init, em, order_by, criterion, estimator, ref_station, additional_loss) =
    Regimes(K, season, init, em, order_by, criterion, estimator, ref_station, additional_loss, nothing, 1)
Regimes(K, season, init, em, order_by, criterion, estimator, ref_station, additional_loss, emission) =
    Regimes(K, season, init, em, order_by, criterion, estimator, ref_station, additional_loss, emission, 1)

const _EM_DEFAULT = (maxiter = 10_000, tol = 1e-3, robust = true)

function _check_K(K)
    if K isa Integer && !(K isa Bool)
        K >= 2 || throw(ArgumentError("K must be at least 2 (use NoRegimes() for one regime), got $K"))
        return Int(K)
    elseif K isa AbstractUnitRange{<:Integer}
        (!isempty(K) && first(K) >= 2) ||
            throw(ArgumentError("a range of K must be non-empty and start at 2 or more, got $K"))
        return Int(first(K)):Int(last(K))
    end
    throw(ArgumentError("K must be an integer of at least 2 or a range such as 2:6, got $(repr(K))"))
end

function _check_em(em, default = _EM_DEFAULT)
    em isa NamedTuple || throw(ArgumentError("em must be a NamedTuple such as $(default), got $(repr(em))"))
    for k in keys(em)
        k in keys(default) || throw(ArgumentError("unknown em option $k; the options are maxiter, tol and robust"))
    end
    e = merge(default, em)
    (e.maxiter isa Integer && e.maxiter >= 1) || throw(ArgumentError("em.maxiter must be a positive integer, got $(repr(e.maxiter))"))
    (e.tol isa Real && e.tol > 0) || throw(ArgumentError("em.tol must be positive, got $(repr(e.tol))"))
    e.robust isa Bool || throw(ArgumentError("em.robust must be true or false, got $(repr(e.robust))"))
    return (maxiter = Int(e.maxiter), tol = Float64(e.tol), robust = e.robust)
end

function Regimes(; K = 4, season = 1, init = _default_init(), em = _EM_DEFAULT, order_by = :wetness,
        criterion = BIC(), estimator = BaumWelch(), ref_station = 1, additional_loss = nothing, emission = nothing,
        starts = 1)
    K = _check_K(K)
    season = _check_season(season, "Regimes")
    (emission === nothing || emission isa Spatial) || throw(ArgumentError(
        "emission must be nothing or Spatial(…), got a $(typeof(emission))"))
    emission isa Spatial && !(K isa Integer) && not_available("Regimes(K = $K, emission = Spatial()): a range of K")
    (_is_sliceem(init) || init isa SPSM.SmoothARPeriodicHMM || init isa SPSM.SmoothARPeriodicHMMSpatial) ||
        throw(ArgumentError(
            "init must be a SliceEM, a SmoothARPeriodicHMM or a SmoothARPeriodicHMMSpatial, got a $(typeof(init))"))
    init isa SPSM.SmoothARPeriodicHMMSpatial && !(emission isa Spatial) && throw(ArgumentError(
        "a SmoothARPeriodicHMMSpatial init needs `emission = Spatial()`"))
    order_by in (:wetness, :none) ||
        throw(ArgumentError("order_by must be :wetness or :none, got $(repr(order_by))"))
    criterion isa ICL && not_available("Regimes(criterion = ICL())")
    criterion isa BIC || throw(ArgumentError("criterion must be BIC(), got $(repr(criterion))"))
    estimator isa BaumWelch || not_available("Regimes(estimator = $(repr(estimator)))")
    (ref_station isa Integer && ref_station >= 1) ||
        throw(ArgumentError("ref_station must be a station index of at least 1, got $(repr(ref_station))"))
    (starts isa Integer && !(starts isa Bool) && starts >= 1) ||
        throw(ArgumentError("starts must be an integer of at least 1, got $(repr(starts))"))
    starts > 1 && !_is_sliceem(init) && throw(ArgumentError(
        "starts = $starts needs a SliceEM init: a given $(nameof(typeof(init))) is a single start"))
    return Regimes(K, season, init, _check_em(em), order_by, criterion, estimator, Int(ref_station), additional_loss,
        emission, Int(starts))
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

# number of regimes of a source: an Int, or `nothing` for a range of candidates
_nregimes(::NoRegimes) = 1
_nregimes(r::Regimes) = r.K isa Integer ? r.K : nothing
_nregimes(f::FrozenRegimes) = _hmm_K(f.hmm)
