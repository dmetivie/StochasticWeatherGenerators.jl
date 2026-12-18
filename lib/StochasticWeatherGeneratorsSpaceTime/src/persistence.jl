# Persistence: the specs and the fitted field are written field by field through Core's `to_plain`. Solvers and
# differentiation backends are not data: they are written as `Unsaved` placeholders, and a loaded generator simulates as
# usual but refits only once the solver is passed again.

# the fields of a saved spec, with the error of a file that lacks some; `added` are the fields that later versions added, with
# the values that give the behaviour of the versions without them
function _saved_fields(::Type{T}, fields::NamedTuple, version::VersionNumber, names = fieldnames(T); added = (;)) where {T}
    absent = [n for n in names if !haskey(fields, n) && !haskey(added, n)]
    isempty(absent) || throw(ArgumentError(
        "the saved $(nameof(T)) (v$version) lacks fields $(join(absent, ", ")); update its package or refit"))
    return merge(added, fields)
end

# a fraction of the largest distance as `(rational = (num, den))` or a number
_encode_maxdist(x::Rational) = (rational = (x.num, x.den),)
_encode_maxdist(x::Real) = x
_decode_maxdist(x::NamedTuple) = x.rational[1] // x.rational[2]
_decode_maxdist(x) = x

function SWGC.to_plain(x::PairwiseCensored)
    return SWGC.to_plain(x, (maxdist=_encode_maxdist(x.maxdist), pairs=x.pairs, maxlag=x.maxlag, start=x.start, lower=x.lower,
        upper=x.upper, σ²=x.σ², threshold_clamp=x.threshold_clamp, maxiters=x.maxiters, reltol=x.reltol, nchunks=x.nchunks,
        solver=Blocks.encode_solver(x.solver), adtype=Blocks.encode_solver(x.adtype), given=x.given,
        bivariate_cdf=x.bivariate_cdf, schedule=x.schedule))
end

function SWGC.from_plain(::Type{PairwiseCensored}, fields::NamedTuple, version::VersionNumber)
    f = _saved_fields(PairwiseCensored, fields, version; added=(reltol=nothing, pairs=nothing, bivariate_cdf=nothing,
        schedule=nothing))
    if !haskey(fields, :pairs)
        # a file written before `pairs`, when the defaults of the settings were the codepaper's values and not `nothing`
        f = merge(f, (start=_unless(f.start, COV_START), lower=_unless(f.lower, COV_LOWER), upper=_unless(f.upper, COV_UPPER),
            given=_unless(f.given, :occurrence)))
    end
    return PairwiseCensored(; maxdist=_decode_maxdist(f.maxdist), pairs=f.pairs, maxlag=f.maxlag, start=f.start,
        lower=f.lower, upper=f.upper, σ²=f.σ², threshold_clamp=f.threshold_clamp, maxiters=f.maxiters, reltol=f.reltol,
        nchunks=f.nchunks, solver=Blocks.decode_field(f.solver), adtype=Blocks.decode_field(f.adtype), given=f.given,
        bivariate_cdf=f.bivariate_cdf, schedule=f.schedule)
end

# `nothing` for a value equal to the default
_unless(x, default) = x == default ? nothing : x

SWGC.to_plain(x::AllPairs) = SWGC.to_plain(x, (maxdist=_encode_maxdist(x.maxdist),))
SWGC.from_plain(::Type{AllPairs}, fields::NamedTuple, version::VersionNumber) =
    AllPairs(; maxdist=_decode_maxdist(_saved_fields(AllPairs, fields, version).maxdist))

function SWGC.from_plain(::Type{SampledPairs}, fields::NamedTuple, version::VersionNumber)
    f = _saved_fields(SampledPairs, fields, version; added=(nstart=1,))
    return SampledPairs(; ncenters=f.ncenters, npartners=f.npartners, scale=f.scale, nstart=f.nstart)
end

function SWGC.to_plain(x::ConditionalField)
    return SWGC.to_plain(x, (structure=x.structure isa Type ? Blocks.encode_field(x.structure) : x.structure, lag=x.lag,
        sampler=x.sampler, season=x.season, by=x.by, switch=x.switch, estimator=x.estimator, threshold=x.threshold,
        ties=x.ties, resolution=x.resolution, clamp=x.clamp, distances=x.distances))
end

function SWGC.from_plain(::Type{ConditionalField}, fields::NamedTuple, version::VersionNumber)
    f = _saved_fields(ConditionalField, fields, version;
        added=(sampler=ForwardSampler(), season=0, by=:pooled, switch=:carryover))
    return ConditionalField(Blocks.decode_field(f.structure); lag=f.lag, sampler=f.sampler, season=f.season, by=f.by,
        switch=f.switch, estimator=f.estimator, threshold=f.threshold, ties=f.ties, resolution=f.resolution, clamp=f.clamp,
        distances=f.distances)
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

SWGC.to_plain(x::SeasonalFieldParams) =
    SWGC.to_plain(x, NamedTuple{_SEASONAL_FIELDS}(map(n -> getfield(x, n), _SEASONAL_FIELDS)))

function SWGC.from_plain(::Type{SeasonalFieldParams}, fields::NamedTuple, version::VersionNumber)
    f = _saved_fields(SeasonalFieldParams, fields, version, _SEASONAL_FIELDS)
    return SeasonalFieldParams(f.season, f.by, f.lower, f.upper, f.β, f.distances, f.lag; loglik=f.loglik,
        converged=f.converged, iterations=f.iterations, days=f.days, npairs=f.npairs, stationary=f.stationary)
end

function _register_types()
    for T in (GneitingMatern, PairwiseCensored, ForwardSampler, GibbsSampler, ConditionalField, ConditionalFieldParams,
        SeasonalFieldParams, MultivariateGneitingMatern, AllPairs, SampledPairs)
        SWGC.register_type(T)
    end
    Blocks.register_family(GneitingMatern)
    Blocks.register_family(MultivariateGneitingMatern)
    return nothing
end
