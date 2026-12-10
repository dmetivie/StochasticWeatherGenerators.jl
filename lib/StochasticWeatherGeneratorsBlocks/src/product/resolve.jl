# Resolving a product generator against data: validation, the dependency order and the `independent = :last` sentinel.

# blocks that produce each variable, and the blocks each block reads, from the declared inputs
function _block_graph(p::ProductGenerator)
    producer = Dict{Symbol,Symbol}()
    for (name, b) in pairs(p.blocks), o in outputs(b, name)
        haskey(producer, o) && throw(ArgumentError(
            "the variable $o is produced by both block $(producer[o]) and block $name; outputs must be unique"))
        producer[o] = name
    end
    deps = Dict{Symbol,Vector{Symbol}}()
    for (name, b) in pairs(p.blocks)
        ds = Symbol[]
        for entry in inputs(b)
            (entry isa Symbol || (entry isa Pair && first(entry) isa Symbol && last(entry) isa Symbol)) ||
                throw(ArgumentError("the inputs of block $name must be variables or `variable => :innovations`, got $(repr(entry))"))
            v, need = entry isa Pair ? (first(entry), last(entry)) : (entry, nothing)
            haskey(producer, v) || throw(ArgumentError(
                "block $name needs $v, which no block produces; the variables of the blocks are " *
                join(repr.(sort!(collect(keys(producer)))), ", ")))
            if need !== nothing
                need === :innovations || not_available("the derived quantity $(repr(need)) as an input")
                pb = p.blocks[producer[v]]
                :innovations in derived_quantities(pb) || throw(ArgumentError(
                    "block $name needs the innovations of $v, but the $(nameof(typeof(pb))) block $(producer[v]) has none"))
            end
            push!(ds, producer[v])
        end
        deps[name] = unique(ds)
    end
    return producer, deps
end

# Kahn's algorithm, picking the first declared block among those ready
function _topological_order(names::Vector{Symbol}, deps::Dict{Symbol,Vector{Symbol}})
    remaining = copy(names)
    done = Set{Symbol}()
    order = Symbol[]
    while !isempty(remaining)
        i = findfirst(n -> all(in(done), deps[n]), remaining)
        if i === nothing
            throw(ArgumentError("the blocks form a cycle: " * join(_find_cycle(remaining, deps), " -> ")))
        end
        push!(order, remaining[i])
        push!(done, remaining[i])
        deleteat!(remaining, i)
    end
    return order
end

# a cycle among `remaining`, following the first unresolved parent of each block
function _find_cycle(remaining, deps)
    path = Symbol[first(remaining)]
    while true
        nxt = first(d for d in deps[last(path)] if d in remaining)
        j = findfirst(==(nxt), path)
        j === nothing || return vcat(path[j:end], nxt)
        push!(path, nxt)
    end
end

"""
    _block_order(p::ProductGenerator)

Return the names of the blocks of `p` in dependency order, ties in declared order.
"""
function _block_order(p::ProductGenerator)
    _, deps = _block_graph(p)
    return _topological_order(collect(keys(p.blocks)), deps)
end

# `independent = :last` as the group of the last regime, once K is known
function _last_group(K)
    K isa Integer || return :last
    return K >= 2 ? (Int(K),) : ()
end

function _with_independent(dep::MultisiteGaussian, K)
    dep.independent === :last || return dep
    return MultisiteGaussian(dep.by, dep.structure, dep.estimator, _last_group(K))
end
_with_independent(dep, K) = dep
_with_independent(::Nothing, K) = nothing
_with_independent(b::AbstractBlock, K) = b
_with_independent(b::Rain, K) = Rain(b.occurrence, b.amount, _with_independent(b.copula, K))
_with_independent(b::Variable, K) =
    Variable(b.marginal, b.dynamics, b.season, _with_independent(b.copula, K), b.clip, b.additional_loss)

"""
    _resolve_product(p::ProductGenerator, data)

Validate `p` against `data` and return it with `independent = :last` resolved to the last regime.
"""
function _resolve_product(p::ProductGenerator, data)
    isempty(p.blocks) && throw(ArgumentError("a ProductGenerator needs at least one block, e.g. `RR = Rain()`"))
    vars = SWGC.variables(data)
    for name in keys(p.blocks)
        name in vars || throw(ArgumentError(
            "no column $name in the data for block $name; the variables are $(join(string.(vars), ", "))"))
    end
    producer, deps = _block_graph(p)
    for o in keys(producer)
        (o in vars || o === :RO) || throw(ArgumentError(
            "the variable $o of block $(producer[o]) is neither a data variable nor :RO"))
    end
    _topological_order(collect(keys(p.blocks)), deps)

    rains = [name for (name, b) in pairs(p.blocks) if b isa Rain]
    K = _nregimes(p.regimes)
    if p.regimes isa Regimes
        length(rains) == 1 || throw(ArgumentError(
            "Regimes(K = …) learns the regimes from rain occurrence and needs exactly one Rain block" *
            (isempty(rains) ? ": add an RR column, or use NoRegimes() or Regimes(pretrained(...))" :
             ", found $(length(rains)): $(join(rains, ", "))")))
        p.regimes.ref_station <= length(SWGC.stations(data)) || throw(ArgumentError(
            "ref_station = $(p.regimes.ref_station) but the data has $(length(SWGC.stations(data))) stations"))
        if p.regimes.emission isa Spatial
            length(SWGC.stations(data)) >= 2 || throw(ArgumentError(
                "Regimes(emission = Spatial()) needs at least two stations, but the data has $(length(SWGC.stations(data)))"))
            _spatial_distances(p.regimes.emission, data)      # coordinates or distances of the right size
            for name in rains
                p.blocks[name].occurrence.season isa Integer || not_available(
                    "Regimes(emission = Spatial()) with Occurrence(season = Monthly())")
            end
        end
        if K === nothing && p.regimes.additional_loss !== nothing
            throw(ArgumentError("a range of K is selected by BIC, which is not available with " *
                                "Regimes(additional_loss = …); give one K"))
        end
    end
    for name in rains
        occ = p.blocks[name].occurrence
        occ.copula === nothing || K == 1 ||
            not_available("the Occurrence copula of block $name with regimes (K = $(something(K, "a range")))")
    end
    for name in rains
        b = p.blocks[name]
        b.copula === nothing || check_amount_dependence(b.copula, b, data)
    end
    blocks = map(b -> _with_independent(b, K), p.blocks)
    return ProductGenerator(p.regimes, blocks, p.estimation)
end

function SWGC.resolve(alg::AbstractProductClass, data)
    _resolve_product(product(alg), data)
    return alg
end
