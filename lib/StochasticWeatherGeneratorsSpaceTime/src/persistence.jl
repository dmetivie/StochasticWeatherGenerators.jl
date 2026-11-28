# Persistence: the specs and the fitted field are written field by field through Core's `to_plain`. Solvers and
# differentiation backends are not data: they are written as `Unsaved` placeholders, and a loaded generator simulates as
# usual but refits only once the solver is passed again.

# the fields of a saved spec, with the error of a file that lacks some
function _saved_fields(::Type{T}, fields::NamedTuple, version::VersionNumber, names = fieldnames(T)) where {T}
    absent = [n for n in names if !haskey(fields, n)]
    isempty(absent) || throw(ArgumentError(
        "the saved $(nameof(T)) (v$version) lacks fields $(join(absent, ", ")); update its package or refit"))
    return fields
end

# a fraction of the largest distance as `(rational = (num, den))` or a number
_encode_maxdist(x::Rational) = (rational = (x.num, x.den),)
_encode_maxdist(x::Real) = x
_decode_maxdist(x::NamedTuple) = x.rational[1] // x.rational[2]
_decode_maxdist(x) = x

function SWGC.to_plain(x::PairwiseCensored)
    return SWGC.to_plain(x, (maxdist=_encode_maxdist(x.maxdist), maxlag=x.maxlag, start=x.start, lower=x.lower, upper=x.upper,
        σ²=x.σ², threshold_clamp=x.threshold_clamp, maxiters=x.maxiters, nchunks=x.nchunks,
        solver=Blocks.encode_solver(x.solver), adtype=Blocks.encode_solver(x.adtype), given=x.given))
end

function SWGC.from_plain(::Type{PairwiseCensored}, fields::NamedTuple, version::VersionNumber)
    f = _saved_fields(PairwiseCensored, fields, version)
    return PairwiseCensored(; maxdist=_decode_maxdist(f.maxdist), maxlag=f.maxlag, start=f.start, lower=f.lower, upper=f.upper,
        σ²=f.σ², threshold_clamp=f.threshold_clamp, maxiters=f.maxiters, nchunks=f.nchunks,
        solver=Blocks.decode_field(f.solver), adtype=Blocks.decode_field(f.adtype), given=f.given)
end

function SWGC.to_plain(x::ConditionalField)
    return SWGC.to_plain(x, (structure=x.structure isa Type ? Blocks.encode_field(x.structure) : x.structure, lag=x.lag,
        estimator=x.estimator, threshold=x.threshold, ties=x.ties, resolution=x.resolution, clamp=x.clamp,
        distances=x.distances))
end

function SWGC.from_plain(::Type{ConditionalField}, fields::NamedTuple, version::VersionNumber)
    f = _saved_fields(ConditionalField, fields, version)
    return ConditionalField(Blocks.decode_field(f.structure); lag=f.lag, estimator=f.estimator, threshold=f.threshold,
        ties=f.ties, resolution=f.resolution, clamp=f.clamp, distances=f.distances)
end

function SWGC.to_plain(x::ConditionalFieldParams)
    return SWGC.to_plain(x, (structure=x.structure, distances=x.distances, lag=x.lag, loglik=x.loglik,
        converged=x.converged, iterations=x.iterations, npairs=x.npairs, start=x.start))
end

function SWGC.from_plain(::Type{ConditionalFieldParams}, fields::NamedTuple, version::VersionNumber)
    f = _saved_fields(ConditionalFieldParams, fields, version,
        (:structure, :distances, :lag, :loglik, :converged, :iterations, :npairs, :start))
    return ConditionalFieldParams(f.structure, Matrix{Float64}(f.distances), Int(f.lag); loglik=f.loglik,
        converged=f.converged, iterations=Int(f.iterations), npairs=f.npairs, start=Vector{Float64}(f.start))
end

function _register_types()
    for T in (GneitingMatern, PairwiseCensored, ConditionalField, ConditionalFieldParams)
        SWGC.register_type(T)
    end
    Blocks.register_family(GneitingMatern)
    return nothing
end
