# Printing: every spec type prints runnable Julia with the keywords that differ from the constructor defaults; ==, hash.

# the spec types, compared and printed field by field
const _SPECS = Union{Occurrence,Mixture,Rain,Variable,Difference,MultisiteGaussian,MomentMatching,Regimes,
    FrozenRegimes,TwoStage,ProductGenerator}

const _SINGLETONS = Union{Monthly,AR1,Unstructured,PairwiseRank,PearsonResiduals,NoRegimes,BIC,ICL,BaumWelch,Viterbi,
    Posterior}

# equality and hashing of field values (SPSM's `SliceEM` holds a vector, so `===` would not do)
_eq(a, b) = a == b
_eq(a::SPSM.SliceEM, b) = b isa SPSM.SliceEM && a.window == b.window && a.n_random == b.n_random && a.dirichlet == b.dirichlet
_eq(a, b::SPSM.SliceEM) = _eq(b, a)
_eq(a::SPSM.SliceEM, b::SPSM.SliceEM) = a.window == b.window && a.n_random == b.n_random && a.dirichlet == b.dirichlet

_hash(x, h::UInt) = hash(x, h)
_hash(x::SPSM.SliceEM, h::UInt) = hash(x.dirichlet, hash(x.n_random, hash(collect(x.window), h)))
_hash(::_SPSMHMM, h::UInt) = h

Base.:(==)(a::_SPECS, b::_SPECS) = Base.typename(typeof(a)) === Base.typename(typeof(b)) &&
    all(_eq(getfield(a, i), getfield(b, i)) for i in 1:fieldcount(typeof(a)))

function Base.hash(a::_SPECS, h::UInt)
    h = hash(nameof(typeof(a)), h)
    for i in 1:fieldcount(typeof(a))
        h = _hash(getfield(a, i), h)
    end
    return h
end

# ---------------------------------------------------------------- printing helpers

# a note printed after the arguments as a comment
struct _Comment
    text::String
end

_show_value(io::IO, v) = show(io, v)
_show_value(io::IO, T::Type) = print(io, nameof(T))
function _show_value(io::IO, t::Tuple)
    print(io, "(")
    for (i, x) in enumerate(t)
        i > 1 && print(io, ", ")
        _show_value(io, x)
    end
    print(io, length(t) == 1 ? ",)" : ")")
end
_show_value(io::IO, s::SPSM.SliceEM) = print(io, "SliceEM(", collect(s.window), ", ", s.n_random, ", ", s.dirichlet, ")")

function _show_loss(io::IO, f)
    _helper_name(f) === nothing ? print(io, "#= user function =# nothing") : print(io, _helper_code(f))
end

function _show_call(io::IO, name, args, kws)
    notes = String[kw.second.text for kw in kws if kw.second isa _Comment]
    kws = [kw for kw in kws if !(kw.second isa _Comment)]
    print(io, name, "(")
    for (i, a) in enumerate(args)
        i > 1 && print(io, ", ")
        _show_value(io, a)
    end
    if !isempty(kws)
        isempty(args) || print(io, "; ")
        for (i, (k, v)) in enumerate(kws)
            i > 1 && print(io, ", ")
            print(io, k, " = ")
            k === :additional_loss ? _show_loss(io, v) : _show_value(io, v)
        end
    end
    for n in notes
        print(io, "#= ", n, " =#")
    end
    print(io, ")")
end

# `field => value` for the fields of `x` that differ from those of the default instance `d`
function _changed(x, d, fields)
    out = Pair{Symbol,Any}[]
    for f in fields
        _eq(getfield(x, f), getfield(d, f)) || push!(out, f => getfield(x, f))
    end
    return out
end

Base.show(io::IO, x::_SINGLETONS) = print(io, nameof(typeof(x)), "()")

# ---------------------------------------------------------------- spec types

Base.show(io::IO, x::Occurrence) = _show_call(io, "Occurrence", (),
    _changed(x, Occurrence(), (:memory, :season, :from, :copula, :counting, :additional_loss)))

function Base.show(io::IO, x::Mixture)
    d = Mixture(Exponential, 1)
    kws = _changed(x, d, (:season, :em, :additional_loss))
    fam = x.families
    if all(==(first(fam)), fam)
        _show_call(io, "Mixture", (first(fam), length(fam)), kws)
    else
        _show_call(io, "Mixture", fam, kws)
    end
end

Base.show(io::IO, x::Rain) = _show_call(io, "Rain", (), _changed(x, Rain(), (:occurrence, :amount, :copula)))

function Base.show(io::IO, x::Variable)
    d = Variable(Normal)
    kws = _changed(x, d, (:dynamics, :season, :copula, :clip, :additional_loss))
    x.clip === nothing ? _show_call(io, "Temperature", (), kws) : _show_call(io, "Variable", (x.marginal,), kws)
end

function Base.show(io::IO, x::Difference)
    d = Difference(x.parent)
    args = x.marginal === Gamma ? (x.parent,) : (x.parent, x.marginal)
    _show_call(io, "Difference", args, _changed(x, d, (:season, :coupling, :coupling_season, :copula, :additional_loss)))
end

Base.show(io::IO, x::MultisiteGaussian) = _show_call(io, "MultisiteGaussian", (),
    _changed(x, MultisiteGaussian(), (:by, :structure, :estimator, :independent)))

Base.show(io::IO, x::MomentMatching) = _show_call(io, "MomentMatching", (),
    _changed(x, MomentMatching(), (:nsim, :bracket, :maxiter, :tol)))

Base.show(io::IO, x::TwoStage) = _show_call(io, "TwoStage", (), _changed(x, TwoStage(), (:decode,)))

function Base.show(io::IO, x::Regimes)
    kws = _changed(x, Regimes(), (:K, :season, :init, :em, :order_by, :criterion, :estimator, :ref_station, :additional_loss))
    kws = [kw.first === :init && !_is_sliceem(kw.second) ?
           (:init => _Comment(", init = SmoothARPeriodicHMM(K = $(_hmm_K(kw.second)))")) : kw for kw in kws]
    _show_call(io, "Regimes", (), kws)
end

function Base.show(io::IO, x::FrozenRegimes)
    if x.name !== nothing
        print(io, "Regimes(pretrained(", repr(x.name), "))")
        return
    end
    D = x.stations === nothing ? "" : "$(length(x.stations)) stations, "
    print(io, "Regimes(#= frozen: K = ", _hmm_K(x.hmm), ", ", D, first(x.dates), " … ", last(x.dates), " =#)")
end

function Base.show(io::IO, x::ProductGenerator)
    kws = Pair{Symbol,Any}[]
    x.estimation == TwoStage() || push!(kws, :estimation => x.estimation)
    for (name, b) in pairs(x.blocks)
        push!(kws, name => b)
    end
    _show_call(io, "ProductGenerator", (x.regimes,), kws)
end

# ---------------------------------------------------------------- fitted objects

Base.show(io::IO, c::FactorCache) =
    print(io, "FactorCache(", length(c.factors), " factors, ", round(Base.summarysize(c) / 1024; digits = 1), " KiB)")

Base.show(io::IO, p::GaussianDependenceParams) =
    print(io, "GaussianDependenceParams(by = ", repr(p.by), ", ", length(p.estimated), " groups of ",
        isempty(p.estimated) ? 0 : size(first(p.estimated), 1), " stations, independent = ", p.independent, ")")

Base.show(io::IO, fb::FittedBlock) = print(io, "FittedBlock{", nameof(typeof(fb.spec)), "}")

function Base.show(io::IO, ::MIME"text/plain", fb::FittedBlock)
    print(io, "FittedBlock{", nameof(typeof(fb.spec)), "}: ", fb.dof, " parameters, ", fb.nobs, " observations")
    fb.loglik === nothing || print(io, ", loglikelihood ", fb.loglik)
    print(io, "\n  spec: ")
    show(io, fb.spec)
end

Base.show(io::IO, R::FittedRegimes) =
    print(io, "FittedRegimes(", R.K, " regimes, ", length(R.path), " days, ", nameof(typeof(R.source)), ")")

# two trigonometric emission HMMs are equal when their coefficients, initial law and period are
_eq(a::SPSM.SmoothARPeriodicHMM, b::SPSM.SmoothARPeriodicHMM) =
    a.nT == b.nT && _hmm_coefs(a) == _hmm_coefs(b) && _hmm_a(a) == _hmm_a(b) && _hmm_degrees(a) == _hmm_degrees(b)
