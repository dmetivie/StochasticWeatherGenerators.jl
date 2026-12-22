# Fitting a product generator: regimes first, then each block in dependency order.

_block_loss(b::AbstractBlock) = hasfield(typeof(b), :additional_loss) ? getfield(b, :additional_loss) : nothing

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
        innov = nothing
        if need === :innovations
            innov = innovations(p.blocks[pname], thetas[pname], (; v => vals), ctxs[pname])
        end
        push!(out, v => (values = vals, innovations = innov))
    end
    return (; out...)
end

# the spec with the selected number of regimes when it was a range
function _with_selected_K(gen, R)
    src = product(gen).regimes
    (src isa Regimes && !(src.K isa Integer)) || return gen
    new = Regimes(R.K, src.season, src.init, src.em, src.order_by, src.criterion, src.estimator, src.ref_station,
        src.additional_loss, src.emission, src.starts)
    return with_regimes(gen, new)
end

"""
    reports_likelihood(gen::AbstractProductClass)

Return `true` when the fit of `gen` reports the log-likelihoods of its regimes and blocks; a class whose blocks are
fitted by moments returns `false`.
"""
reports_likelihood(::AbstractProductClass) = true

# the log-likelihood terms of a fitted product: the regimes, then each block that reports one
function _likelihood_terms(gen, R, blocks)
    reports_likelihood(gen) || return (;)
    names, terms = Symbol[], SWGC.LikelihoodTerm[]
    if R.loglikelihood !== nothing
        src = R.source
        numerics = src isa Regimes && src.emission isa Spatial ? :mc : :exact
        penalized = src isa Regimes && src.additional_loss !== nothing
        push!(names, :regimes)
        push!(terms, SWGC.LikelihoodTerm(R.loglikelihood, R.dof, length(R.path); objective = :marginal, numerics,
            penalized))
    end
    for (name, fb) in pairs(blocks)
        fb.loglik === nothing && continue
        push!(names, name)
        push!(terms, SWGC.LikelihoodTerm(fb.loglik, fb.dof, fb.nobs; objective = likelihood_objective(fb.spec),
            penalized = is_penalized(fb.spec)))
    end
    return NamedTuple{Tuple(names)}(Tuple(terms))
end

function SWGC.fit_generator(gen::AbstractProductClass, data, ::TwoStage; past = nothing, seed, rng = nothing,
        solver = nothing, verbose::Bool = false, kw...)
    p = _resolve_product(product(gen), data)
    order = _block_order(p)
    producer, _ = _block_graph(p)
    maxmem = _maxmemory(p)
    pastnt = _past_namedtuple(past, maxmem)
    rains = [name => b for (name, b) in pairs(p.blocks) if b isa Rain]
    rain = length(rains) == 1 ? only(rains) : nothing
    R, idx = fit_regimes(p.regimes, data, pastnt, rain; seed, solver, verbose)
    N = length(SWGC.dates(data))
    data2 = data
    if idx != 1:N
        pastnt = _extend_past(pastnt, data, first(idx) - 1, maxmem)
        d = SWGC.dates(data)
        data2 = data[d[first(idx)]:Day(1):d[last(idx)]]
    end
    thetas, ctxs, fitted = Dict{Symbol,Any}(), Dict{Symbol,Any}(), Dict{Symbol,FittedBlock}()
    for name in order
        b = p.blocks[name]
        parents = _fit_parents(p, b, data2, producer, thetas, ctxs)
        ctx = FitContext(data2; name, z = R.path, K = R.K, past = pastnt, maxmemory = maxmem, parents, regimes = R,
            solver, rng = SWGC.stream(seed, :fit, String(name)), verbose, additional_loss = _block_loss(b))
        θ = fit_block(b, ctx)
        thetas[name], ctxs[name] = θ, ctx
        fitted[name] = FittedBlock(b, θ, SWGC.loglikelihood(b, θ), nparams(b, θ), SWGC.nobs(b, θ))
    end
    declared = collect(keys(p.blocks))
    blocks = NamedTuple{Tuple(declared)}(Tuple(fitted[n] for n in declared))
    rh = R.history === nothing ? (converged = true, iterations = 0, loglikelihood = R.loglikelihood) : R.history
    bh = NamedTuple{Tuple(declared)}(Tuple((loglikelihood = fb.loglik, dof = fb.dof, nobs = fb.nobs) for fb in values(blocks)))
    history = (regimes = rh, blocks = bh, selection = R.selection)
    info = SWGC.FitInfo(data2; likelihood = _likelihood_terms(gen, R, blocks), nobs = length(SWGC.dates(data2)),
        history)
    return SWGC.FittedGenerator(_with_selected_K(gen, R), ProductParams(R, blocks, order, maxmem, data2), info)
end
