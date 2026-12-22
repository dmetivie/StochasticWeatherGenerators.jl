# Likelihood terms: what each component of a fit reports, and the criteria built on them.

const OBJECTIVES = (:marginal, :conditional, :complete, :composite)
const NUMERICS = (:exact, :mc, :approx)

"""
    LikelihoodTerm(loglikelihood, dof, nobs; objective, numerics = :exact, penalized = false)

The log-likelihood that one component of a fit reports, with its degrees of freedom and observations.

- `objective` says what the value is: `:marginal` (the hidden states summed out), `:conditional` (given the
  previous days, the parents or a decoded regime path), `:complete` (with the hidden states fixed) or `:composite`
  (a product of marginal or pairwise likelihoods).
- `numerics` says how it was computed: `:exact`, `:mc` (Monte Carlo or quasi-Monte Carlo) or `:approx`.
- `penalized` is `true` when the fit maximised the log-likelihood plus a penalty.
"""
struct LikelihoodTerm
    loglikelihood::Float64
    dof::Int
    nobs::Int
    objective::Symbol
    numerics::Symbol
    penalized::Bool
    function LikelihoodTerm(loglikelihood::Real, dof::Integer, nobs::Integer, objective::Symbol, numerics::Symbol,
            penalized::Bool)
        objective in OBJECTIVES || throw(ArgumentError(
            "objective must be one of $(join(repr.(OBJECTIVES), ", ")), got $(repr(objective))"))
        numerics in NUMERICS || throw(ArgumentError(
            "numerics must be one of $(join(repr.(NUMERICS), ", ")), got $(repr(numerics))"))
        dof >= 0 || throw(ArgumentError("dof must be nonnegative, got $dof"))
        nobs >= 1 || throw(ArgumentError("nobs must be positive, got $nobs"))
        return new(Float64(loglikelihood), Int(dof), Int(nobs), objective, numerics, penalized)
    end
end

LikelihoodTerm(loglikelihood, dof, nobs; objective::Symbol, numerics::Symbol = :exact, penalized::Bool = false) =
    LikelihoodTerm(loglikelihood, dof, nobs, objective, numerics, penalized)

Base.:(==)(a::LikelihoodTerm, b::LikelihoodTerm) = all(getfield(a, f) == getfield(b, f) for f in fieldnames(LikelihoodTerm))
Base.hash(t::LikelihoodTerm, h::UInt) = hash(ntuple(i -> getfield(t, i), fieldcount(LikelihoodTerm)), h)

function Base.show(io::IO, t::LikelihoodTerm)
    print(io, "LikelihoodTerm(", t.loglikelihood, ", ", t.dof, ", ", t.nobs, "; objective = :", t.objective)
    t.numerics === :exact || print(io, ", numerics = :", t.numerics)
    t.penalized && print(io, ", penalized = true")
    print(io, ")")
end

# the terms of `g`, or an error when it reports none
function _terms(g)
    terms = g.info.likelihood
    isempty(terms) && throw(ArgumentError("$(_classname(g.spec)) generators do not report a log-likelihood"))
    return terms
end

function _term(g, name::Symbol)
    terms = _terms(g)
    haskey(terms, name) || throw(ArgumentError(
        "no likelihood term :$name; the terms are $(join(repr.(keys(terms)), ", "))"))
    return terms[name]
end

# the terms selected by `by`: all of them for `:total` and `:components`, else the one named `by`
_selected(g, by::Symbol) = by in (:total, :components) ? _terms(g) : NamedTuple{(by,)}((_term(g, by),))

function _check_total(g, what)
    terms = _terms(g)
    objs = unique(t.objective for t in values(terms))
    length(objs) == 1 || throw(ArgumentError(
        "the $what of $(_classname(g.spec)) adds terms of different objectives (" *
        join(("$k: :$(t.objective)" for (k, t) in pairs(terms)), ", ") * "); use `by = :components`"))
    return terms
end

"""
    loglikelihood(g::FittedGenerator; by = :total)

Return the log-likelihood of `g`: in total, by component (`by = :components`), or of the component named `by`.

The total adds the terms of the components and is refused when their objectives differ, e.g. a regime
likelihood with the hidden states summed out and block likelihoods given the decoded path.
"""
function StatsAPI.loglikelihood(g::FittedGenerator; by::Symbol = :total)
    by === :total && return sum(t.loglikelihood for t in values(_check_total(g, "loglikelihood")))
    by === :components && return map(t -> t.loglikelihood, _terms(g))
    return _term(g, by).loglikelihood
end

"""
    dof(g::FittedGenerator; by = :total)

Return the degrees of freedom of `g`: in total, by component (`by = :components`), or of the component named `by`.
"""
function StatsAPI.dof(g::FittedGenerator; by::Symbol = :total)
    by === :total && return sum(t.dof for t in values(_terms(g)))
    by === :components && return map(t -> t.dof, _terms(g))
    return _term(g, by).dof
end

"""
    nobs(g::FittedGenerator; by = :total)

Return the number of observations of `g` (the days of the fit), by component (`by = :components`), or of the
component named `by`.
"""
function StatsAPI.nobs(g::FittedGenerator; by::Symbol = :total)
    by === :total && return g.info.nobs
    by === :components && return map(t -> t.nobs, _terms(g))
    return _term(g, by).nobs
end

function _check_criterion(name, t::LikelihoodTerm, crit)
    t.objective === :composite && throw(ArgumentError(
        "$crit is not valid for the composite likelihood of $name (CLIC is not implemented)"))
    t.penalized && throw(ArgumentError(
        "$crit is not valid for the penalized fit of $name: its effective degrees of freedom are not computed"))
    return t
end

function _criterion(g, by, crit, f)
    terms = by === :total ? _check_total(g, crit) : _selected(g, by)
    vals = map((name, t) -> f(_check_criterion(name, t, crit)), keys(terms), values(terms))
    by === :total && return sum(vals)
    by === :components && return NamedTuple{keys(terms)}(vals)
    return only(vals)
end

_bic(t) = -2 * t.loglikelihood + t.dof * log(t.nobs)
_aic(t) = -2 * t.loglikelihood + 2 * t.dof
function _aicc(t)
    k, n = t.dof, t.nobs
    n - k - 1 > 0 || throw(ArgumentError("AICc needs nobs > dof + 1 (nobs = $n, dof = $k)"))
    return _aic(t) + 2k * (k + 1) / (n - k - 1)
end

"""
    bic(g::FittedGenerator; by = :total)
    aic(g::FittedGenerator; by = :total)
    aicc(g::FittedGenerator; by = :total)

Return the information criterion of `g`: in total, by component (`by = :components`), or of the component named `by`.

Each component counts `-2ℓ + k log n` (BIC) with its own `n`. They are refused for composite likelihoods and
penalized fits, and the total is refused when the objectives of the components differ.
"""
StatsAPI.bic(g::FittedGenerator; by::Symbol = :total) = _criterion(g, by, "BIC", _bic)
StatsAPI.aic(g::FittedGenerator; by::Symbol = :total) = _criterion(g, by, "AIC", _aic)
StatsAPI.aicc(g::FittedGenerator; by::Symbol = :total) = _criterion(g, by, "AICc", _aicc)

"""
    icl(g::FittedGenerator)

Return the integrated completed likelihood criterion of the regimes of `g`, `log p(Y, ẑ) - k log(n) / 2`, where `ẑ`
is the decoded regime path; larger is better.

Classes with regimes define it.
"""
icl(g::FittedGenerator) = _unavailable(:icl, g)
