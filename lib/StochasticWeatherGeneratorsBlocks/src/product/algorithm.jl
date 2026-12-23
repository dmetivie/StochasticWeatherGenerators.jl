# The algorithm of the product generators: the estimator of each part, checked against the model and completed by the
# defaults before the fit.

default_estimator(::NoRegimes) = nothing
default_estimator(::FrozenRegimes) = nothing
default_estimator(r::Regimes) = r.emission isa Spatial ? SpatialEM() : BaumWelch()
default_estimator(::AR1) = AR1Fit()

# the parts of a model whose estimators form a NamedTuple, by slot; `nothing` for a model fitted by one estimator
_parts(x) = nothing
_parts(r::Rain) = (occurrence = r.occurrence, amount = r.amount,
    dependence = r.amount === nothing ? nothing : r.dependence)
_parts(m::Spliced) = (tail = m.tail, weight = m.weight)
_parts(v::Variable) = (dynamics = v.dynamics, dependence = v.dependence)

_estname(x) = x === nothing ? "nothing" : string(nameof(typeof(x)))

# the estimators that fit `x`, for the messages
_choices(x) = _estname(default_estimator(x)) * "(…)"
_choices(::SeasonalProbability) = "MaximumLikelihood(…) or LogitLeastSquares()"

"""
    check_estimator(part, est)

Throw an `ArgumentError` when the estimator `est`, accepted by `part`, sets an option that `part` cannot use.
"""
check_estimator(part, est) = nothing

function check_estimator(occ::Occurrence, est::OccurrenceFit)
    occ.season isa Monthly && est.additional_loss !== nothing && not_available("additional_loss with Monthly() tables")
    est.dependence === nothing || occ.dependence !== nothing || throw(ArgumentError(
        "OccurrenceFit(dependence = …) fits the copula of an Occurrence, and this one has none"))
    est.dependence === nothing || est.dependence isa MomentMatching || not_available(
        "an Occurrence copula fitted by $(_estname(est.dependence)) (MomentMatching() only)")
    return nothing
end

"""
    _resolve_estimator(x, given, where, base = nothing)

Return the estimator of the part `x` from the one `given` by the algorithm, completed by `base`, the estimator of the
default algorithm of the class, and then by the defaults of the parts, or throw an `ArgumentError` that names `where`
and the valid choices.
"""
function _resolve_estimator(x, given, where::AbstractString, base = nothing)
    parts = _parts(x)
    parts === nothing && return _resolve_leaf(x, something(given, Some(base)), where)
    given = _by_part(x, parts, given, where)
    base = _by_part(x, parts, base, "the default algorithm, $where")
    return NamedTuple{keys(parts)}(Tuple(_resolve_slot(x, k, parts[k], get(given, k, nothing), "$where.$k",
                                             get(base, k, nothing)) for k in keys(parts)))
end

# the estimators given for the parts of `x` as a NamedTuple by part: a single estimator goes to the one part that takes it
function _by_part(x, parts, given, where)
    given === nothing && return (;)
    if !(given isa NamedTuple)
        slots = [k for k in keys(parts) if parts[k] !== nothing && _slot_accepts(x, k, parts[k], given)]
        length(slots) == 1 || throw(ArgumentError(
            "$where has the parts $(join(keys(parts), ", ")) and $(_estname(given)) fits " *
            (isempty(slots) ? "none of them" : "several of them") * ": give a NamedTuple such as " *
            "($(first(keys(parts))) = …,)"))
        return NamedTuple{(only(slots),)}((given,))
    end
    for k in keys(given)
        k in keys(parts) || throw(ArgumentError("$where has no part $k; its parts are $(join(keys(parts), ", "))"))
        parts[k] === nothing && given[k] !== nothing && throw(ArgumentError(
            "$where.$k is not in the model (it is `nothing`), so it takes no estimator"))
    end
    return given
end

function _resolve_leaf(x, given, where)
    if given === nothing
        est = default_estimator(x)
        est === nothing || check_estimator(x, est)
        return est
    end
    default_estimator(x) === nothing && throw(ArgumentError(
        "$where is not fitted, so it takes no estimator; got $(_estname(given))"))
    given isa NamedTuple && throw(ArgumentError(
        "$where is fitted by one estimator, $(_choices(x)), not a NamedTuple"))
    accepts_estimator(x, given) ||
        throw(ArgumentError("$where is fitted by $(_choices(x)), got $(_estname(given))"))
    check_estimator(x, given)
    return given
end

# a Gaussian dependence takes the estimator of its block: PairwiseRank in a Rain, PearsonResiduals in a Variable
function _resolve_slot(owner, k, part, given, where, base)
    part === nothing && return nothing
    if k === :dependence && part isa MultisiteGaussian
        d = default_estimator(owner)[k]
        given = something(given, Some(base))
        given === nothing && return d
        typeof(given) === typeof(d) || not_available(
            "the MultisiteGaussian of a $(nameof(typeof(owner))) fitted by $(_estname(given)) ($where takes $(_estname(d))())")
        return given
    end
    return _resolve_estimator(part, given, where, base)
end

_slot_accepts(owner, k, part, est) = k === :dependence && part isa MultisiteGaussian ?
    typeof(est) === typeof(default_estimator(owner)[k]) : accepts_estimator(part, est)

# the estimator of the regimes: BaumWelch for independent stations, SpatialEM or a Chain that ends with a direct fit
# for a spatial emission
function _resolve_regimes(src, est)
    d = default_estimator(src)
    est === nothing && return d
    d === nothing && throw(ArgumentError(
        "$(nameof(typeof(src))) regimes are not fitted, so they take no estimator; got $(_estname(est))"))
    if src.emission isa Spatial
        st = SWGC.stages(est)
        first(st) isa SpatialEM && length(st) <= 2 || throw(ArgumentError(
            "Regimes(emission = Spatial(…)) are fitted by SpatialEM(…) or Chain(SpatialEM(…), DirectLoglikelihood(…)), " *
            "got $(est isa SWGC.Chain ? repr(est) : _estname(est))"))
        length(st) == 2 && _check_finish(st[2])
        length(st) == 1 && first(st).maxiter == 0 && throw(ArgumentError(
            "SpatialEM(maxiter = 0) skips the EM: follow it by a direct fit, " *
            "Chain(SpatialEM(maxiter = 0), DirectLoglikelihood())"))
        return est
    end
    est isa BaumWelch || throw(ArgumentError(
        "Regimes with independent stations are fitted by BaumWelch(…), got $(_estname(est))" *
        (est isa SpatialEM || est isa SWGC.Chain ? "; SpatialEM and its Chain fit Regimes(emission = Spatial(…))" : "")))
    return est
end

# the algorithm `alg` completed by the algorithm `base` of the class (or `nothing`) and by the defaults of the parts
function _resolve_tree(p::ProductGenerator, alg::TwoStage, base)
    for k in keys(alg.blocks)
        haskey(p.blocks, k) || throw(ArgumentError(
            "TwoStage names the block $k, but the generator has the blocks $(join(keys(p.blocks), ", "))"))
    end
    regimes = _resolve_regimes(p.regimes, something(alg.regimes, Some(base === nothing ? nothing : base.regimes)))
    names = keys(p.blocks)
    blocks = NamedTuple{names}(Tuple(_resolve_estimator(p.blocks[n], get(alg.blocks, n, nothing), string(n),
                                                        base === nothing ? nothing : get(base.blocks, n, nothing)) for n in names))
    alg.decode isa Posterior && _check_posterior(p, blocks)
    return TwoStage(regimes, alg.decode, blocks)
end

# the blocks that a fit with posterior weights can take: a Rain whose occurrence is that of the regimes, with a Spliced
# amount without a pool and no dependence
function _check_posterior(p::ProductGenerator, blocks::NamedTuple)
    p.regimes isa NoRegimes && throw(ArgumentError("decode = Posterior() needs regimes; this generator has none"))
    for (n, b) in pairs(p.blocks)
        ok = b isa Rain && !(b.occurrence.season isa Monthly) && blocks[n].occurrence.from === :regimes &&
             (b.amount === nothing || (b.amount isa Spliced && b.amount.pool === nothing)) && b.dependence === nothing
        ok || throw(ArgumentError("decode = Posterior() fits a Rain block with a seasonal occurrence fitted by " *
                                  "OccurrenceFit(from = :regimes), a " *
                                  "Spliced amount without a pool and dependence = nothing; block $n is not one"))
    end
    return nothing
end

function SWGC.resolve_algorithm(gen::AbstractProductClass, alg::TwoStage, data)
    d = SWGC.default_algorithm(gen)
    return _resolve_tree(product(gen), alg, d isa TwoStage ? d : nothing)
end

SWGC.resolve_algorithm(gen::AbstractProductClass, alg, data) = throw(ArgumentError(
    "$(nameof(typeof(gen))) is fitted by TwoStage(…), got $(_estname(alg))"))
