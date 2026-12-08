# Fitting a product generator: regimes first, then each block in dependency order.

has_additional_loss(p::ProductGenerator) =
    (p.regimes isa Regimes && p.regimes.additional_loss !== nothing) || any(has_additional_loss, values(p.blocks))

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
function _with_selected_K(alg, R)
    src = product(alg).regimes
    (src isa Regimes && !(src.K isa Integer)) || return alg
    new = Regimes(R.K, src.season, src.init, src.em, src.order_by, src.criterion, src.estimator, src.ref_station,
        src.additional_loss, src.emission, src.starts)
    return with_regimes(alg, new)
end

function SWGC.fit_generator(data, alg::AbstractProductClass; past = nothing, seed, rng = nothing, solver = nothing,
        verbose::Bool = false, kw...)
    p = _resolve_product(product(alg), data)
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
    lls = Float64[fb.loglik for fb in values(blocks) if fb.loglik !== nothing]
    R.loglikelihood === nothing || pushfirst!(lls, R.loglikelihood)
    total = isempty(lls) || SWGC.likelihood_kind(alg) === :none ? nothing : sum(lls)
    dof = R.dof + sum(fb.dof for fb in values(blocks); init = 0)
    rh = R.history === nothing ? (converged = true, iterations = 0, loglikelihood = R.loglikelihood) : R.history
    bh = NamedTuple{Tuple(declared)}(Tuple((loglikelihood = fb.loglik, dof = fb.dof, nobs = fb.nobs) for fb in values(blocks)))
    history = (regimes = rh, blocks = bh, selection = R.selection, additional_loss = has_additional_loss(p))
    info = SWGC.FitInfo(data2; loglikelihood = total, dof = total === nothing ? nothing : dof,
        nobs = length(SWGC.dates(data2)), history)
    return SWGC.FittedGenerator(_with_selected_K(alg, R), ProductParams(R, blocks, order, maxmem, data2), info)
end
