# Fitting a product generator: regimes first, then each block in dependency order.

_maxmemory(p::ProductGenerator) = max(1, maximum(memory, values(p.blocks); init = 1))

# the last `m` columns of the days dropped from the window, appended to the past of each variable
function _extend_past(past::NamedTuple, data, ndrop::Integer, m::Integer)
    out = Pair{Symbol,Any}[]
    for v in SWGC.variables(data)
        dropped = Matrix{Float64}(data[v][:, 1:ndrop])
        old = get(past, v, nothing)
        both = old === nothing ? dropped : hcat(old, dropped)
        push!(out, v => both[:, max(1, end - m + 1):end])
    end
    return (; out...)
end

# the values of the parents of block `b` and, when asked for, their standardized innovations
function _fit_parents(p::ProductGenerator, b::AbstractBlock, data, producer, thetas, ctxs)
    out = Pair{Symbol,Any}[]
    for entry in inputs(b)
        v, need = entry isa Pair ? (first(entry), last(entry)) : (entry, nothing)
        vals = v in SWGC.variables(data) ? Matrix{Float64}(data[v]) : nothing
        pname = producer[v]
        innov, derived = nothing, (;)
        if need !== nothing
            x = fitted_quantity(p.blocks[pname], thetas[pname], need, (; v => vals), ctxs[pname])
            need === :innovations ? (innov = x) : (derived = NamedTuple{(need,)}((x,)))
        end
        push!(out, v => (values = vals, innovations = innov, derived))
    end
    return (; out...)
end

"""
    reports_likelihood(gen::AbstractProductClass)

Return `true` when the fit of `gen` reports the log-likelihoods of its regimes and blocks; a class whose blocks are
fitted by moments returns `false`.
"""
reports_likelihood(::AbstractProductClass) = true

# the log-likelihood terms of a fitted product: the regimes, then each block that reports one
function _likelihood_terms(gen, R, blocks, alg::TwoStage)
    reports_likelihood(gen) || return (;)
    names, terms = Symbol[], SWGC.LikelihoodTerm[]
    if R.loglikelihood !== nothing
        src = R.source
        numerics = src isa Regimes && src.emission isa Spatial ? :mc : :exact
        penalized = is_penalized(alg.regimes)
        push!(names, :regimes)
        push!(terms, SWGC.LikelihoodTerm(R.loglikelihood, R.dof, length(R.path); objective = :marginal, numerics,
            penalized))
    end
    for (name, fb) in pairs(blocks)
        fb.loglik === nothing && continue
        push!(names, name)
        objective = alg.decode isa Posterior ? :complete : likelihood_objective(fb.spec)
        push!(terms, SWGC.LikelihoodTerm(fb.loglik, fb.dof, fb.nobs; objective,
            penalized = is_penalized(fb.spec, alg.blocks[name])))
    end
    return NamedTuple{Tuple(names)}(Tuple(terms))
end

# the posterior probabilities of the regimes `R` on the days of `data`, from the occurrences of the rain block and the
# days of `past` before them
function _regime_posteriors(R::FittedRegimes, rain, data, past::NamedTuple, seed)
    rain === nothing && throw(ArgumentError("decode = Posterior() needs a Rain block: the regimes follow its occurrence"))
    name, m = first(rain), R.hmm
    ids = String[string(s) for s in SWGC.stations(data)]
    src = R.source
    hids = src isa FrozenRegimes && src.stations !== nothing ? src.stations : ids
    rows = Int[(i = findfirst(==(s), ids); i === nothing ?
                throw(ArgumentError("decode = Posterior(): the data has no station $s of the regimes")) : i) for s in hids]
    X = data[name]
    any(ismissing, X) && throw(ArgumentError("decode = Posterior() needs complete days of $name"))
    M = _hmm_memory(m)
    key = _rain_pastkey(past, name)
    P = key === nothing ? nothing : past[key]
    (P === nothing || size(P, 2) < M) &&
        throw(ArgumentError("decode = Posterior() needs the $M day(s) of $name before the window"))
    Y = Matrix{Bool}(Matrix{Float64}(X[rows, :]) .> 0)
    Ypast = Matrix{Bool}(P[rows, end-M+1:end] .> 0)
    cal = SWGC.calendar(data)
    n2t = Int[SWGC.period_index(cal, d) for d in SWGC.dates(data)]
    rng = _is_trig_hmm(m) ? nothing : SWGC.stream(seed, :fit, "regimes/posterior")
    return _posteriors(_hmm_a(m), _hmm_A(m), _loglikelihoods(m, Y, Ypast; n2t, rng), n2t)
end

function SWGC.fit_generator(gen::AbstractProductClass, data, alg::TwoStage; past = nothing, seed, rng = nothing,
        solver = nothing, verbose::Bool = false, kw...)
    p = _resolve_product(product(gen), data)
    order = _block_order(p)
    producer, _ = _block_graph(p)
    maxmem = _maxmemory(p)
    pastnt = _past_namedtuple(past, maxmem)
    emitters = _emission_blocks(p)
    rain = length(emitters) == 1 ? (only(emitters) => p.blocks[only(emitters)]) : nothing
    occurrence_fit = rain === nothing ? OccurrenceFit() : alg.blocks[first(rain)].occurrence
    R, idx = fit_regimes(p.regimes, alg.regimes, data, pastnt, rain; seed, solver, verbose, occurrence_fit)
    N = length(SWGC.dates(data))
    data2 = data
    if idx != 1:N
        pastnt = _extend_past(pastnt, data, first(idx) - 1, maxmem)
        d = SWGC.dates(data)
        data2 = data[d[first(idx)]:Day(1):d[last(idx)]]
    end
    W = alg.decode isa Posterior ? _regime_posteriors(R, rain, data2, pastnt, seed) : nothing
    thetas, ctxs, fitted = Dict{Symbol,Any}(), Dict{Symbol,Any}(), Dict{Symbol,FittedBlock}()
    for name in order
        b = p.blocks[name]
        parents = _fit_parents(p, b, data2, producer, thetas, ctxs)
        ctx = FitContext(data2; name, z = R.path, K = R.K, past = pastnt, maxmemory = maxmem, parents, regimes = R,
            solver, rng = SWGC.stream(seed, :fit, String(name)), verbose, estimator = alg.blocks[name], weights = W)
        θ = fit_block(b, ctx)
        thetas[name], ctxs[name] = θ, ctx
        fitted[name] = FittedBlock(b, θ, SWGC.loglikelihood(b, θ), nparams(b, θ), SWGC.nobs(b, θ))
    end
    declared = collect(keys(p.blocks))
    blocks = NamedTuple{Tuple(declared)}(Tuple(fitted[n] for n in declared))
    rh = R.history === nothing ? (converged = true, iterations = 0, loglikelihood = R.loglikelihood) : R.history
    bh = NamedTuple{Tuple(declared)}(Tuple((loglikelihood = fb.loglik, dof = fb.dof, nobs = fb.nobs) for fb in values(blocks)))
    history = (regimes = rh, blocks = bh)
    ids = SWGC.stations(data2)
    flagged = Pair{Symbol,Any}[]
    for name in declared
        f = _fit_flags(blocks[name].spec, blocks[name].θ, alg.blocks[name], ids)
        isempty(f) && continue
        push!(flagged, name => f)
        if haskey(f, :tail)
            g = alg.blocks[name].amount.tail.guard
            @warn "$name: $(length(f.tail.regime)) cells (regime, station) of the tail have ξ > $(g.ξmax) or a " *
                  "quantile of level 1 - $(g.p) above $(g.qmax); see fitinfo(g).flags.$name"
        end
    end
    info = SWGC.FitInfo(data2; likelihood = _likelihood_terms(gen, R, blocks, alg), nobs = length(SWGC.dates(data2)),
        history, flags = (; flagged...))
    return SWGC.FittedGenerator(gen, ProductParams(R, blocks, order, maxmem, data2), info)
end
