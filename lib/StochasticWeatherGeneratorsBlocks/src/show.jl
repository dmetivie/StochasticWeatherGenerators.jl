# Printing: every spec type prints runnable Julia with the keywords that differ from the constructor defaults; ==, hash.

# the spec types, compared and printed field by field
const _SPECS = Union{Occurrence,Mixture,Rain,Variable,Difference,MultisiteGaussian,MomentMatching,Regimes,
    FrozenRegimes,TwoStage,ProductGenerator,Spliced,Seasonal,SeasonalProbability,CurveTarget,Spatial,Seasons,NearestSites,
    BaumWelch,SpatialEM,OccurrenceFit,MixtureEM,MaximumLikelihood,AR1Fit,Shrink,TailGuard}

const _SINGLETONS = Union{Monthly,AR1,Unstructured,PairwiseRank,PearsonResiduals,NoRegimes,Independent,Viterbi,Posterior,
    LogitLeastSquares}

# equality and hashing of field values (SPSM's `SliceEM` holds a vector, so `===` would not do)
_eq(a, b) = a == b
_eq(a::SPSM.SliceEM, b) = b isa SPSM.SliceEM && a.window == b.window && a.n_random == b.n_random && a.dirichlet == b.dirichlet
_eq(a, b::SPSM.SliceEM) = _eq(b, a)
_eq(a::SPSM.SliceEM, b::SPSM.SliceEM) = a.window == b.window && a.n_random == b.n_random && a.dirichlet == b.dirichlet

_hash(x, h::UInt) = hash(x, h)
_hash(x::SPSM.SliceEM, h::UInt) = hash(x.dirichlet, hash(x.n_random, hash(collect(x.window), h)))
_hash(::_SPSMHMM, h::UInt) = h

# the fields that hold a solver or an AD backend
const _SOLVER_FIELDS = (:solver, :adtype)

function Base.:(==)(a::_SPECS, b::_SPECS)
    Base.typename(typeof(a)) === Base.typename(typeof(b)) || return false
    for i in 1:fieldcount(typeof(a))
        same = fieldname(typeof(a), i) in _SOLVER_FIELDS ? _same_solver(getfield(a, i), getfield(b, i)) :
               _eq(getfield(a, i), getfield(b, i))
        same || return false
    end
    return true
end

function Base.hash(a::_SPECS, h::UInt)
    h = hash(nameof(typeof(a)), h)
    for i in 1:fieldcount(typeof(a))
        x = getfield(a, i)
        h = fieldname(typeof(a), i) in _SOLVER_FIELDS ? hash(x === nothing ? nothing : repr(x), h) : _hash(x, h)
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
_show_value(io::IO, d::Uniform) = print(io, "Uniform(", d.a, ", ", d.b, ")")
_show_value(io::IO, d::Truncated) =
    print(io, "truncated(", sprint(_show_value, d.untruncated), ", ", d.lower, ", ", d.upper, ")")
_show_value(io::IO, d::UnivariateDistribution) = print(io, nameof(typeof(d)), "(", join(params(d), ", "), ")")
# the direct fit of the regimes, as the keyword call that builds it
_show_value(io::IO, f::SPSM.DirectLoglikelihood) = _show_call(io, "DirectLoglikelihood", (),
    _changed(f, SPSM.DirectLoglikelihood(), (:maxiters, :rounds, :emission)))
# a Chain whose stages print as the keyword calls that build them
_show_value(io::IO, c::SWGC.Chain) = _show_call(io, "Chain", SWGC.stages(c), ())
_show_value(io::IO, e::SPSM.FixedQMC) = _show_call(io, "FixedQMC", (),
    [k => (k === :seed ? Int(v) : v) for (k, v) in _changed(e, SPSM.FixedQMC(), (:points, :seed))])

function _show_loss(io::IO, f)
    f isa CurveTarget && return show(io, f)
    _helper_name(f) === nothing ? print(io, "#= user function =# nothing") : print(io, _helper_code(f))
end

# a solver as `Name()` when it is the default instance of its type, else as a comment that stands for `nothing`
function _show_solver(io::IO, s)
    s === nothing && return print(io, "nothing")
    s isa Unsaved && return show(io, s)
    return _default_instance(s) ? print(io, nameof(typeof(s)), "()") :
           print(io, "#= ", nameof(typeof(s)), "(…) =# nothing")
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
            k === :additional_loss ? _show_loss(io, v) : k in _SOLVER_FIELDS ? _show_solver(io, v) : _show_value(io, v)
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

Base.show(io::IO, x::Occurrence) = _show_call(io, "Occurrence", (), _changed(x, Occurrence(), (:memory, :season, :dependence)))

function Base.show(io::IO, x::Mixture)
    d = Mixture(Exponential, 2)
    kws = _changed(x, d, (:season, :pool))
    fam = x.families
    if all(==(first(fam)), fam)
        _show_call(io, "Mixture", (first(fam), length(fam)), kws)
    else
        _show_call(io, "Mixture", fam, kws)
    end
end

Base.show(io::IO, x::Rain) = _show_call(io, "Rain", (), _changed(x, Rain(), (:occurrence, :amount, :dependence)))

function Base.show(io::IO, x::Variable)
    d = Variable(Normal)
    kws = _changed(x, d, (:dynamics, :season, :dependence, :clip))
    x.clip === nothing ? _show_call(io, "Temperature", (), kws) : _show_call(io, "Variable", (x.marginal,), kws)
end

function Base.show(io::IO, x::Difference)
    d = Difference(x.parent)
    args = x.marginal === Gamma ? (x.parent,) : (x.parent, x.marginal)
    _show_call(io, "Difference", args, _changed(x, d, (:season, :coupling, :coupling_season, :dependence)))
end

Base.show(io::IO, x::MultisiteGaussian) = _show_call(io, "MultisiteGaussian", (),
    _changed(x, MultisiteGaussian(), (:by, :structure, :independent)))

Base.show(io::IO, x::MomentMatching) = _show_call(io, "MomentMatching", (),
    _changed(x, MomentMatching(), (:nsim, :bracket, :maxiter, :tol)))

function Base.show(io::IO, x::TwoStage)
    kws = _changed(x, TwoStage(), (:regimes, :decode))
    append!(kws, pairs(x.blocks))
    _show_call(io, "TwoStage", (), kws)
end

Base.show(io::IO, x::Seasonal) = _show_call(io, "Seasonal", (x.family,), _changed(x, Seasonal(x.family), (:season,)))

Base.show(io::IO, x::SeasonalProbability) = _show_call(io, "SeasonalProbability", (),
    _changed(x, SeasonalProbability(), (:season,)))

# ---------------------------------------------------------------- estimators

function Base.show(io::IO, x::BaumWelch)
    kws = _changed(x, BaumWelch(), (:init, :starts, :maxiter, :tol, :robust, :additional_loss))
    kws = [kw.first === :init && !_is_sliceem(kw.second) ?
           (:init => _Comment(", init = $(nameof(typeof(kw.second)))(K = $(_hmm_K(kw.second)))")) : kw for kw in kws]
    _show_call(io, "BaumWelch", (), kws)
end

function Base.show(io::IO, x::SpatialEM)
    kws = _changed(x, SpatialEM(), (:init, :QMC_m, :QMC_E, :pair_fraction, :maxiter, :maxiters_R, :tol, :robust,
        :solver, :additional_loss))
    kws = [kw.first === :init && !(kw.second isa BaumWelch) ?
           (:init => _Comment(", init = $(nameof(typeof(kw.second)))(K = $(_hmm_K(kw.second)))")) : kw for kw in kws]
    _show_call(io, "SpatialEM", (), kws)
end

Base.show(io::IO, x::OccurrenceFit) = _show_call(io, "OccurrenceFit", (),
    _changed(x, OccurrenceFit(), (:from, :counting, :additional_loss, :dependence)))

Base.show(io::IO, x::MixtureEM) = _show_call(io, "MixtureEM", (),
    _changed(x, MixtureEM(), (:maxiter, :tol, :robust, :additional_loss)))

Base.show(io::IO, x::MaximumLikelihood) = _show_call(io, "MaximumLikelihood", (), _changed(x, MaximumLikelihood(),
    (:init, :solver, :adtype, :maxiters, :pooled_maxiters, :shrinkage, :tolerance_scale,
     :solve_kwargs, :additional_loss, :guard)))

Base.show(io::IO, x::Shrink) = _show_call(io, "Shrink", (x.λ,), isempty(x.extra) ? Pair{Symbol,Any}[] : [:extra => x.extra])

Base.show(io::IO, x::TailGuard) = _show_call(io, "TailGuard", (), _changed(x, TailGuard(), (:ξmax, :p, :qmax)))

Base.show(io::IO, x::AR1Fit) = _show_call(io, "AR1Fit", (), _changed(x, AR1Fit(), (:additional_loss,)))

function Base.show(io::IO, x::Spliced)
    kws = Pair{Symbol,Any}[:at => x.at]
    auto = SeasonalProbability(season = x.tail.season isa Int ? x.tail.season : 1)
    x.weight == SeasonalProbability() && x.weight == auto || push!(kws, :weight => x.weight)
    x.pool === nothing || push!(kws, :pool => x.pool)
    _show_call(io, "Spliced", (x.body, x.tail), kws)
end

Base.show(io::IO, x::CurveTarget) = _show_call(io, "CurveTarget", (x.name,),
    _changed(x, CurveTarget(x.name), (:target, :scale, :weights)))

Base.show(io::IO, x::NearestSites) = _show_call(io, "NearestSites", (),
    _changed(x, NearestSites(), (:min_values, :dry_fraction, :maxdist)))

# the months of group `g` in calendar order, from the month after the last month outside it: DJF is (12, 1, 2)
function _group_months(s::Seasons, g::Integer)
    ms = [m for m in 1:12 if s.level[m] == g]
    last_out = findlast(!=(g), collect(s.level))
    return last_out === nothing ? ms : sort(ms; by = m -> mod(m - last_out - 1, 12))
end

# a month, a range of consecutive months, or a tuple of months
function _group_value(s::Seasons, g::Integer)
    ms = _group_months(s, g)
    length(ms) == 1 && return only(ms)
    return ms == first(ms):last(ms) ? (first(ms):last(ms)) : Tuple(ms)
end

function Base.show(io::IO, x::Seasons)
    groups = NamedTuple{x.names}(Tuple(_group_value(x, g) for g in 1:length(x)))
    print(io, "Seasons", length(x) == 1 ? chop(repr(groups); tail = 2) * ")" : repr(groups))
end

Base.show(io::IO, x::Spatial) = _show_call(io, "Spatial", (),
    _changed(x, Spatial(), (:range0, :season, :distances)))

Base.show(io::IO, x::Regimes) =
    _show_call(io, "Regimes", (), _changed(x, Regimes(), (:K, :season, :order_by, :ref_station, :emission)))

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

# two spatial emission HMMs are equal when their coefficients, data, initial law and period are
_eq(a::SPSM.SmoothARPeriodicHMMSpatial, b::SPSM.SmoothARPeriodicHMMSpatial) =
    a.nT == b.nT && _spatial_parts(a) == _spatial_parts(b) && _hmm_degrees(a) == _hmm_degrees(b) &&
    _hmm_degree_R(a) == _hmm_degree_R(b)

# two trigonometric emission HMMs are equal when their coefficients, initial law and period are
_eq(a::SPSM.SmoothARPeriodicHMM, b::SPSM.SmoothARPeriodicHMM) =
    a.nT == b.nT && _hmm_coefs(a) == _hmm_coefs(b) && _hmm_a(a) == _hmm_a(b) && _hmm_degrees(a) == _hmm_degrees(b)
