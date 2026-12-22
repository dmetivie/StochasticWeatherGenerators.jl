# Persistence: spec types are written field by field through Core's `to_plain`; fitted parameters follow in B6.

"""
    encode_field(x)

Return the plain form of a field value of a spec type: a family as `(family = "Gamma",)`, an `additional_loss` helper or
a `SliceEM` as a tagged NamedTuple, tuples and NamedTuples elementwise.
"""
function encode_field end

"""
    decode_field(x)

Return the value that [`encode_field`](@ref) encoded as `x`.
"""
function decode_field end

_encode(x) = x
_encode(T::Type) = begin
    tag = _family_tag(T)
    tag === nothing && throw(ArgumentError(
        "the family $(nameof(T)) cannot be saved: register it with `register_family($(nameof(T)))`"))
    (family = tag,)
end
_encode(t::Tuple) = map(_encode, t)
_encode(nt::NamedTuple) = map(_encode, nt)
_encode(s::SPSM.SliceEM) = (sliceem = _sliceem_fields(s),)
_encode(::Function) = throw(ArgumentError("a function cannot be saved; refit after loading"))
function _encode(m::SPSM.SmoothARPeriodicHMM)
    c = _hmm_coefs(m)
    return (hmm = (a = _hmm_a(m), A = c.A, B = c.B, T = m.nT, degrees = _hmm_degrees(m)),)
end
function _encode(m::SPSM.SmoothARPeriodicHMMSpatial)
    c = _spatial_parts(m)
    deg = _hmm_degrees(m)
    return (hmmspatial = (a = c.a, A = c.A, B = c.B, R = c.R, T = m.nT,
        degrees = (A = deg.A, B = deg.B, R = _hmm_degree_R(m)), h = c.h, QMC_m = c.QMC_m),)
end

# a distribution of a registered family as its tag and parameters
function _encode(d::UnivariateDistribution)
    tag = _family_tag(Base.typename(typeof(d)).wrapper)
    tag === nothing && throw(ArgumentError(
        "the distribution $(nameof(typeof(d))) cannot be saved: register its family with `register_family`"))
    return (distribution = tag, params = collect(Float64, params(d)))
end

function _spatial_hmm_from_plain(p)
    T = Int(p.T)
    return _new_spatial_hmm(Float64.(p.a), p.A, p.B, p.R, T, p.h; QMC_m = Int(p.QMC_m), basis_A = _trig(T, p.degrees.A),
        basis_B = _trig(T, p.degrees.B), basis_R = _trig(T, p.degrees.R))
end

function _hmm_from_plain(p)
    return _hmm_build(Float64.(p.a), p.A, p.B, Int(p.T); basis_A = _trig(Int(p.T), p.degrees.A),
        basis_B = _trig(Int(p.T), p.degrees.B))
end

# the `additional_loss` field: a helper as a tagged NamedTuple; anything else cannot be saved (D32)
_encode_loss(::Nothing) = nothing
_encode_loss(c::CurveTarget) = (additional_loss = "CurveTarget", name = c.name, target = c.target, scale = c.scale,
    weights = c.weights)
_encode(c::CurveTarget) = _encode_loss(c)
function _encode_loss(f)
    _helper_name(f) === nothing && throw(ArgumentError(
        "a user additional_loss function cannot be saved; refit after loading, " *
        "or use RidgePenalty/DifferencePenalty/CurvePenalty"))
    return _helper_fields(f)
end

_decode(x) = x
_decode(t::Tuple) = map(_decode, t)
function _decode(nt::NamedTuple)
    ks = keys(nt)
    ks == (:family,) && return _family(nt.family)
    ks == (:hmm,) && return _hmm_from_plain(nt.hmm)
    ks == (:hmmspatial,) && return _spatial_hmm_from_plain(nt.hmmspatial)
    ks == (:distribution, :params) && return _family(nt.distribution)(nt.params...)
    ks == (:unsaved,) && return Unsaved(String(nt.unsaved))
    ks == (:sliceem,) && return _make_sliceem(nt.sliceem.window, nt.sliceem.n_random, nt.sliceem.dirichlet)
    if !isempty(ks) && first(ks) === :additional_loss
        nt.additional_loss == "CurveTarget" &&
            return CurveTarget(nt.name; target = nt.target, scale = nt.scale, weights = nt.weights)
        name = Symbol(nt.additional_loss)
        name in LOSS_HELPERS || throw(ArgumentError("unknown additional_loss helper $(repr(nt.additional_loss))"))
        name === :RidgePenalty && return _make_helper(name, nt.λ)
        name === :DifferencePenalty && return _make_helper(name, nt.λ; order = nt.order, cyclic = nt.cyclic)
        return _make_helper(name, nt.λ; order = nt.order)
    end
    return map(_decode, nt)
end

encode_field(x) = _encode(x)
decode_field(x) = _decode(x)

# spec types written field by field
const _PLAIN_SPECS = Union{Occurrence,Mixture,Rain,Variable,Difference,MultisiteGaussian,MomentMatching,Regimes,
    TwoStage,ProductGenerator,Spliced,Seasonal,SeasonalProbability,Spatial}

function _encode_fields(x)
    names = fieldnames(typeof(x))
    vals = ntuple(i -> names[i] === :additional_loss ? _encode_loss(getfield(x, i)) :
                       names[i] in _SOLVER_FIELDS ? encode_solver(getfield(x, i)) : _encode(getfield(x, i)),
        length(names))
    return NamedTuple{names}(vals)
end

SWGC.to_plain(x::_PLAIN_SPECS) = SWGC.to_plain(x, _encode_fields(x))

function _spec_from_fields(::Type{T}, fields::NamedTuple, version::VersionNumber) where {T}
    names = fieldnames(T)
    absent = [n for n in names if !haskey(fields, n)]
    isempty(absent) || throw(ArgumentError(
        "the saved $(nameof(T)) (v$version) lacks fields $(join(absent, ", ")); update its package or refit"))
    return T((_decode(fields[n]) for n in names)...)
end

SWGC.from_plain(::Type{T}, fields::NamedTuple, version::VersionNumber) where {T<:_PLAIN_SPECS} =
    _spec_from_fields(T, fields, version)

# the fields added since a spec was first saved, with the values that give the behaviour of the files without them:
# independent stations and one start for the regimes, no shrinkage and no pooling for the amounts
SWGC.from_plain(::Type{Regimes}, fields::NamedTuple, version::VersionNumber) =
    _spec_from_fields(Regimes, merge((emission = nothing, starts = 1), fields), version)
SWGC.from_plain(::Type{Seasonal}, fields::NamedTuple, version::VersionNumber) =
    _spec_from_fields(Seasonal, merge((shrinkage = 0.0, harmonic_shrinkage = (;)), fields), version)
SWGC.from_plain(::Type{SeasonalProbability}, fields::NamedTuple, version::VersionNumber) =
    _spec_from_fields(SeasonalProbability, merge((shrinkage = 0.0,), fields), version)
SWGC.from_plain(::Type{Mixture}, fields::NamedTuple, version::VersionNumber) =
    _spec_from_fields(Mixture, merge((pool = nothing,), fields), version)
SWGC.from_plain(::Type{Spatial}, fields::NamedTuple, version::VersionNumber) =
    _spec_from_fields(Spatial, merge((finish = nothing,), fields), version)
SWGC.from_plain(::Type{Spliced}, fields::NamedTuple, version::VersionNumber) =
    _spec_from_fields(Spliced, merge((pool = nothing,), fields), version)

# ---------------------------------------------------------------- fitted parameters

_hmm_plain(m) = m === nothing ? nothing : _encode(m)
_hmm_unplain(p) = p === nothing ? nothing : _decode(p)

SWGC.to_plain(x::GaussianDependenceParams) = SWGC.to_plain(x, (by = x.by, estimated = x.estimated, independent = x.independent))
SWGC.from_plain(::Type{GaussianDependenceParams}, f::NamedTuple, v::VersionNumber) =
    GaussianDependenceParams(f.by, Matrix{Float64}[Matrix{Float64}(C) for C in f.estimated], Tuple(Int.(f.independent)))

SWGC.to_plain(x::FrozenRegimes) = SWGC.to_plain(x, (hmm = _encode(x.hmm), path = x.path, dates = x.dates,
    stations = x.stations, coords = x.coords, name = x.name, external = x.external))
SWGC.from_plain(::Type{FrozenRegimes}, f::NamedTuple, v::VersionNumber) = FrozenRegimes(_decode(f.hmm), Vector{Int}(f.path),
    Vector{Date}(f.dates), f.stations, f.coords, f.name, f.external)

function SWGC.to_plain(R::FittedRegimes)
    return SWGC.to_plain(R, (source = R.source, hmm = _hmm_plain(R.hmm), K = R.K, path = R.path, pathdates = R.pathdates,
        fullpath = R.fullpath, fulldates = R.fulldates, loglikelihood = R.loglikelihood, dof = R.dof,
        selection = R.selection, owns_occurrence = R.owns_occurrence, history = R.history))
end
function SWGC.from_plain(::Type{FittedRegimes}, f::NamedTuple, v::VersionNumber)
    hmm = _hmm_unplain(f.hmm)
    K = Int(f.K)
    fullpath, fulldates = Vector{Int}(f.fullpath), Vector{Date}(f.fulldates)
    A = hmm === nothing ? ones(1, 1, 366) : Array{Float64}(_hmm_A(hmm))
    clim, freq = K == 1 || isempty(fulldates) ? (ones(K, 366) ./ K, fill(1.0 / K, K)) :
                 _climatology(fullpath, fulldates, K, 366)
    return FittedRegimes(f.source, hmm, K, A, Vector{Int}(f.path), Vector{Date}(f.pathdates), fullpath, fulldates, clim, freq,
        f.loglikelihood, Int(f.dof), f.selection, f.owns_occurrence, f.history)
end

SWGC.to_plain(p::ProductParams) = SWGC.to_plain(p, (regimes = p.regimes, blocks = p.blocks, order = p.order,
    maxmemory = p.maxmemory, training = nothing))

function SWGC.to_plain(x::OccurrenceParams)
    return SWGC.to_plain(x, (model = _hmm_plain(x.model), P = x.P, copula = x.copula, pwet = x.pwet, reused = x.reused,
        delegate = x.delegate, monthly = x.monthly, loglik = x.loglik, nobs = x.nobs, dof = x.dof))
end
function SWGC.from_plain(::Type{OccurrenceParams}, f::NamedTuple, v::VersionNumber)
    P = Array{Float64,4}(f.P)
    thresholds = f.copula === nothing ? nothing : quantile.(Normal(), P)
    return OccurrenceParams(_hmm_unplain(f.model), P, thresholds, f.copula, Vector{Float64}(f.pwet), f.reused, f.delegate,
        f.monthly, f.loglik, Int(f.nobs), Int(f.dof))
end

# the coefficients of the models of each station and state, as arrays; the models are rebuilt from the spec of the block
_coefmatrix(models) = reduce(hcat, (Array{Float64}(_coef(m)) for m in models))

# the coefficients of the spliced amounts; the models and the laws are rebuilt from the spec of the block
function SWGC.to_plain(x::SplicedParams)
    return SWGC.to_plain(x, (weight = x.weight, tailcoef = x.tailcoef, pooled = x.pooled,
        fallback = Int[i for kt in x.fallback for i in kt]))
end
function SWGC.from_plain(::Type{SplicedParams}, f::NamedTuple, v::VersionNumber)
    fb = Vector{Int}(f.fallback)
    return SplicedParams(Array{Float64,3}(f.weight), Matrix{Any}(undef, 0, 0), Array{Float64,3}(f.tailcoef),
        f.pooled === nothing ? nothing : Matrix{Float64}(f.pooled), zeros(0, 0, 0), Array{Any,3}(undef, 0, 0, 0),
        Tuple{Int,Int}[(fb[i], fb[i+1]) for i in 1:2:length(fb)])
end

function SWGC.to_plain(x::RainParams)
    spliced = x.amounts isa SplicedParams
    coefs = x.amounts === nothing ? nothing : spliced ? x.amounts :
            cat((Array{Float64}(_coef(m)) for m in x.amounts)...; dims = 2)
    shape = x.amounts === nothing || spliced ? nothing : size(x.amounts)
    return SWGC.to_plain(x, (occurrence = x.occurrence, amounts = coefs, amounts_size = shape, expmix = nothing,
        mixtures = nothing, copula = x.copula, amount_loglik = x.amount_loglik, amount_nobs = x.amount_nobs,
        amount_dof = x.amount_dof, amount_npooled = x.amount_npooled))
end
function SWGC.from_plain(::Type{RainParams}, f::NamedTuple, v::VersionNumber)
    amounts = f.amounts === nothing || f.amounts isa SplicedParams ? f.amounts :
              (coefs = f.amounts, size = Tuple(Int.(f.amounts_size)))
    # parameters saved before `amount_npooled` record no pooling
    npooled = get(f, :amount_npooled, nothing)
    return RainParams(f.occurrence, amounts, nothing, nothing, f.copula, f.amount_loglik, Int(f.amount_nobs),
        Int(f.amount_dof), npooled === nothing ? nothing : Matrix{Int}(npooled))
end

function SWGC.to_plain(x::AR1Params)
    return SWGC.to_plain(x, (coefs = _coefmatrix(x.models), K = size(x.μ, 1), init = x.init, copula = x.copula,
        clip = x.clip, loglik = x.loglik, nobs = x.nobs, dof = x.dof))
end
function SWGC.from_plain(::Type{AR1Params}, f::NamedTuple, v::VersionNumber)
    return AR1Params(Any[(coefs = f.coefs, K = Int(f.K))], zeros(0, 0, 0), zeros(0, 0, 0), zeros(0, 0, 0), Any[f.init...],
        f.copula, f.clip, f.loglik, Int(f.nobs), Int(f.dof))
end

function SWGC.to_plain(x::DifferenceParams)
    return SWGC.to_plain(x, (coefs = _coefmatrix(x.marginals), K = size(x.shape, 1), u = x.u, loglik = x.loglik,
        nobs = x.nobs, dof = x.dof))
end
function SWGC.from_plain(::Type{DifferenceParams}, f::NamedTuple, v::VersionNumber)
    return DifferenceParams(Any[(coefs = f.coefs, K = Int(f.K))], zeros(0, 0, 0), zeros(0, 0, 0), Array{Float64,3}(f.u),
        zeros(0, 0, 0), f.loglik, Int(f.nobs), Int(f.dof))
end

# the parameters decoded from a file hold coefficients only; the spec of the block rebuilds the models and the caches
_finish(b, θ) = θ

function _finish(b::Rain, θ::RainParams)
    θ.amounts === nothing && return θ
    T = 366
    if θ.amounts isa SplicedParams
        sp = θ.amounts
        tails, p, laws = _spliced_caches(b.amount, sp.weight, sp.tailcoef, T)
        return RainParams(θ.occurrence, SplicedParams(sp.weight, tails, sp.tailcoef, sp.pooled, p, laws, sp.fallback),
            nothing, nothing, θ.copula, θ.amount_loglik, θ.amount_nobs, θ.amount_dof, θ.amount_npooled)
    end
    coefs, (D, K) = θ.amounts.coefs, θ.amounts.size
    template = _mixture_start(b.amount, T)
    amounts = Matrix{Any}(undef, D, K)
    for j in 1:(D * K)
        m = deepcopy(template)
        _coef(m) .= coefs[:, j]
        amounts[j] = m
    end
    amounts = identity.(amounts)
    expmix, mixtures = _mixture_caches(amounts, b.amount.families, T)
    return RainParams(θ.occurrence, amounts, expmix, mixtures, θ.copula, θ.amount_loglik, θ.amount_nobs, θ.amount_dof,
        θ.amount_npooled)
end

function _finish(b::Variable, θ::AR1Params)
    T = 366
    p = only(θ.models)
    coefs, K = p.coefs, p.K
    D = size(coefs, 2)
    spec = _ar1_spec(b.season, T)
    μ, ρ, σ = (zeros(K, T, D) for _ in 1:3)
    models = Any[]
    for s in 1:D
        m = _ar1_model(spec, T, K, θ.init[s])
        _coef(m) .= coefs[:, s]
        push!(models, m)
        μ[:, :, s], ρ[:, :, s], σ[:, :, s] = _curve_kt(m, :μ, K), _curve_kt(m, :ρ, K), _curve_kt(m, :σ, K)
    end
    return AR1Params(models, μ, ρ, σ, θ.init, θ.copula, θ.clip, θ.loglik, θ.nobs, θ.dof)
end

function _finish(b::Difference, θ::DifferenceParams)
    T = 366
    p = only(θ.marginals)
    coefs, K = p.coefs, p.K
    D = size(coefs, 2)
    models = Any[]
    shape, scale, ρ = (zeros(K, T, D) for _ in 1:3)
    for s in 1:D
        m = _distribution_model(Gamma, T, K, b.season)
        _coef(m) .= coefs[:, s]
        push!(models, m)
        shape[:, :, s], scale[:, :, s] = _curve_kt(m, :α, K), _curve_kt(m, :θ, K)
        for k in 1:K
            ρ[k, :, s] = [_rho_t(t / T, view(θ.u, :, k, s)) for t in 1:T]
        end
    end
    return DifferenceParams(models, shape, scale, θ.u, ρ, θ.loglik, θ.nobs, θ.dof)
end

SWGC.from_plain(::Type{FittedBlock}, f::NamedTuple, v::VersionNumber) =
    FittedBlock(f.spec, _finish(f.spec, f.θ), f.loglik, Int(f.dof), Int(f.nobs))
# the types that `save_generator` may write
function _register_types()
    for D in (Uniform, EGPD, Bernoulli)
        register_family(D)
    end
    for T in (Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood, Spatial, SplicedParams, Unsaved,
            Seasons, NearestSites)
        SWGC.register_type(T)
    end
    for T in (Occurrence, Mixture, Rain, Variable, Difference, MultisiteGaussian, Monthly, AR1, Unstructured,
            PairwiseRank, PearsonResiduals, MomentMatching, NoRegimes, Regimes, FrozenRegimes, TwoStage, Viterbi, BIC,
            BaumWelch, ProductGenerator, ProductParams, FittedBlock, FittedRegimes, OccurrenceParams, RainParams,
            AR1Params, DifferenceParams, GaussianDependenceParams)
        SWGC.register_type(T)
    end
    # the finish of `Spatial`
    if HAS_DIRECT
        SWGC.register_type(SPSM.DirectLoglikelihood)
        SWGC.register_type(SPSM.FixedQMC)
    end
    return nothing
end
