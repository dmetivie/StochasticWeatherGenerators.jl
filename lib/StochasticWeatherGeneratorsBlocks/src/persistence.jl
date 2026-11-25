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
_encode(::_SPSMHMM) = _not_implemented("saving an emission HMM", "B6")

# the `additional_loss` field: a helper as a tagged NamedTuple; anything else cannot be saved (D32)
_encode_loss(::Nothing) = nothing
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
    ks == (:sliceem,) && return _make_sliceem(nt.sliceem.window, nt.sliceem.n_random, nt.sliceem.dirichlet)
    if !isempty(ks) && first(ks) === :additional_loss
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
    TwoStage,ProductGenerator}

function _encode_fields(x)
    names = fieldnames(typeof(x))
    vals = ntuple(i -> names[i] === :additional_loss ? _encode_loss(getfield(x, i)) : _encode(getfield(x, i)),
        length(names))
    return NamedTuple{names}(vals)
end

SWGC.to_plain(x::_PLAIN_SPECS) = SWGC.to_plain(x, _encode_fields(x))

function SWGC.from_plain(::Type{T}, fields::NamedTuple, version::VersionNumber) where {T<:_PLAIN_SPECS}
    names = fieldnames(T)
    absent = [n for n in names if !haskey(fields, n)]
    isempty(absent) || throw(ArgumentError(
        "the saved $(nameof(T)) (v$version) lacks fields $(join(absent, ", ")); update its package or refit"))
    return T((_decode(fields[n]) for n in names)...)
end

# fitted parameters: written in B6
const _PARAM_TYPES = Union{ProductParams,FittedBlock,FittedRegimes,OccurrenceParams,RainParams,AR1Params,
    DifferenceParams,GaussianDependenceParams,FrozenRegimes}

SWGC.to_plain(x::_PARAM_TYPES) = _not_implemented("saving $(nameof(typeof(x)))", "B6")

# the types that `save_generator` may write
function _register_types()
    for T in (Occurrence, Mixture, Rain, Variable, Difference, MultisiteGaussian, Monthly, AR1, Unstructured,
            PairwiseRank, PearsonResiduals, MomentMatching, NoRegimes, Regimes, FrozenRegimes, TwoStage, Viterbi, BIC,
            BaumWelch, ProductGenerator, ProductParams, FittedBlock, FittedRegimes, OccurrenceParams, RainParams,
            AR1Params, DifferenceParams, GaussianDependenceParams)
        SWGC.register_type(T)
    end
    return nothing
end
