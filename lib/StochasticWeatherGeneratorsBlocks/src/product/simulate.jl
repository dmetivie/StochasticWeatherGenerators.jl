# Simulating a member: the regime path, then each block in dependency order, with conditioning on `given`.

# the last `M` days of each variable of the data `pd`, in the order `stns`, as D×m matrices; a variable outside `vars`
# is left out when it has a missing value
function _past_from_data(pd::WeatherData, stns, M::Integer, vars)
    ids = SWGC.stations(pd)
    idx = Int[(i = findfirst(==(s), ids); i === nothing ? throw(ArgumentError("`past` has no data for station $s")) : i)
              for s in stns]
    dts = SWGC.dates(pd)
    n = length(dts)
    c = min(M, n)
    out = Pair{Symbol,Any}[]
    for v in SWGC.variables(pd)
        sub = pd[v][idx, n-c+1:n]
        complete = true
        for j in 1:c, s in eachindex(idx)
            if ismissing(sub[s, j])
                v in vars && throw(ArgumentError(
                    "`past` has a missing $v at station $(stns[s]) on $(dts[n-c+j]); the days before the first date must be complete"))
                complete = false
            end
        end
        complete && push!(out, v => Matrix{Float64}(sub))
    end
    return (; out...)
end

# the variables of `past` that the blocks read: the data variable of each block that remembers past days
function _past_variables(prm::ProductParams)
    vars = Symbol[]
    for (name, fb) in pairs(prm.blocks)
        memory(fb.spec) > 0 || continue
        push!(vars, name)
        append!(vars, outputs(fb.spec, name))
    end
    return unique!(vars)
end

# the past of block `name` as it reads it: a block whose outputs do not include its name finds its data variable under
# its first output, as a Rain block without amounts (output `:RO`) reads its own data variable
function _block_past(past::NamedTuple, name::Symbol, outs::Tuple)
    (name in outs || !haskey(past, name)) && return past
    return merge(past, NamedTuple{(first(outs),)}((past[name],)))
end

function _sim_past(g, ctx)
    prm = SWGC.params(g)
    pst = SWGC.past(ctx)
    pst === nothing && return (;)
    pst isa WeatherData && return _past_from_data(pst, SWGC.stations(ctx), prm.maxmemory, _past_variables(prm))
    throw(ArgumentError("`past` must be data, got a $(typeof(pst))"))
end

# the blocks that must be given when `v` is given, and the check that the parents of given blocks are given
function _check_given(prm::ProductParams, gv::NamedTuple)
    isgiven(name) = all(o -> haskey(gv, o), outputs(prm.blocks[name].spec, name))
    for (name, fb) in pairs(prm.blocks)
        outs = outputs(fb.spec, name)
        ng = count(o -> haskey(gv, o), outs)
        0 < ng < length(outs) && throw(ArgumentError(
            "conditioning needs all the outputs of block $name in `given`: $(join(outs, ", "))"))
        ng == 0 && continue
        for entry in inputs(fb.spec)
            v = entry isa Pair ? first(entry) : entry
            pname = first(n for (n, f) in pairs(prm.blocks) if v in outputs(f.spec, n))
            isgiven(pname) || throw(ArgumentError(
                "conditioning $(first(outs)) needs its parent $v in `given` (it is a child of $v)"))
        end
    end
    return nothing
end

function _simulate_product!(getbuf, z::AbstractVector{<:Integer}, g, ctx, noise)
    prm = SWGC.params(g)
    gv = SWGC.given(ctx)
    _check_given(prm, gv)
    if haskey(gv, :regime)
        copyto!(z, gv.regime)
    else
        simulate_regimes!(SWGC.stream(ctx, "regimes"), z, prm.regimes, ctx)
    end
    zc = Vector{Int}(z)
    n2t = SWGC.period_indices(ctx)
    K = prm.regimes.K
    pastnt = _sim_past(g, ctx)
    producer = Dict{Symbol,Symbol}()
    for (name, fb) in pairs(prm.blocks), o in outputs(fb.spec, name)
        producer[o] = name
    end
    done = Dict{Symbol,BlockOutput}()
    for name in prm.order
        fb = prm.blocks[name]
        b = fb.spec
        outs = outputs(b, name)
        vals = NamedTuple{outs}(map(getbuf, outs))
        parents = (; (begin
            v = entry isa Pair ? first(entry) : entry
            v => done[producer[v]]
        end for entry in inputs(b))...)
        bctx = BlockSimContext(ctx, n2t, zc, K, parents, _block_past(pastnt, name, outs),
            noise === nothing ? nothing : get(noise, name, nothing))
        if all(o -> haskey(gv, o), outs)
            for o in outs
                copyto!(vals[o], gv[o])
            end
            ε = innovations(b, fb.θ, NamedTuple{outs}(map(o -> gv[o], outs)), bctx)
            out = BlockOutput(vals, ε === nothing ? nothing : Matrix{Float64}(ε), Dict{Symbol,Any}())
        else
            out = simulate_block!(SWGC.stream(ctx, String(name)), BlockOutput(vals, nothing, Dict{Symbol,Any}()), b, fb.θ,
                bctx)
            out isa BlockOutput || throw(ErrorException(
                "simulate_block! of $(nameof(typeof(b))) must return the BlockOutput, got a $(typeof(out))"))
        end
        done[name] = out
    end
    return nothing
end

function SWGC.simulate_member!(rng, buf, g::_ProductFit, ctx)
    K = SWGC.nregimes(g)
    z = K === nothing ? ones(Int, SWGC.nsteps(ctx)) : SWGC.regimes(buf)
    _simulate_product!(v -> buf[v], z, g, ctx, nothing)
    return nothing
end

# a past given as a table, aligned later on the stations of the generator
function _noise_past(g, past)
    (past === nothing || past isa WeatherData) && return past
    past isa Dates.AbstractTime && throw(ArgumentError(
        "`past` takes the past observations, not a date: a table or a WeatherData ending the day before the first date"))
    info = SWGC.fitinfo(g)
    return WeatherData(past; calendar = info.calendar, crs = info.crs, verbose = false, algkinds = SWGC.kinds(g))
end

"""
    simulate_noise(g, dates; past = nothing, given = (;), noise = (;))

Simulate `g` over `dates` with the noise given per block, and return `(values, regimes)`; for tests.

`noise` maps block names to their noise, in the format of each block. Blocks absent from `noise` draw from
`stream(0, 1, name)`.
"""
function simulate_noise(g, dts; past = nothing, given::NamedTuple = (;), noise::NamedTuple = (;))
    info = SWGC.fitinfo(g)
    cal = info.calendar
    dv = collect(dts)
    L, D = length(dv), length(info.stations)
    ctx = SWGC.SimContext(dv, Int[SWGC.period_index(cal, d) for d in dv], 0, 1, UInt64(0), _noise_past(g, past), given,
        copy(info.stations), cal)
    vars = SWGC.simulated_variables(g)
    mats = NamedTuple{Tuple(vars)}(Tuple(fill(NaN, D, L) for _ in vars))
    z = ones(Int, L)
    _simulate_product!(v -> mats[v], z, g, ctx, noise)
    return (values = mats, regimes = SWGC.nregimes(g) === nothing ? nothing : z)
end

_nstations(θ::AR1Params) = size(θ.μ, 3)
_nstations(θ::DifferenceParams) = size(θ.shape, 3)
_nstations(θ::RainParams) = size(θ.occurrence.P, 2)
_nstations(θ) = throw(ArgumentError("pass `stations` to simulate_block_noise: the number of stations is unknown"))

"""
    simulate_block_noise(block, θ; dates, z, past = (;), parents = (;), noise = nothing, stations = nothing,
                         calendar = Leap366(), name = :y, K = maximum(z))

Simulate one block with parameters `θ` and the given noise, and return its [`BlockOutput`](@ref); for tests.

`name` is the block name that sets the output variable.
"""
function simulate_block_noise(b::AbstractBlock, θ; dates, z, past::NamedTuple = (;), parents::NamedTuple = (;),
        noise = nothing, stations = nothing, calendar = SWGC.Leap366(), name::Symbol = :y, K::Integer = maximum(z))
    D = stations === nothing ? _nstations(θ) : length(stations)
    dv = collect(dates)
    L = length(dv)
    t = Int[SWGC.period_index(calendar, d) for d in dv]
    ids = stations === nothing ? collect(1:D) : collect(stations)
    core = SWGC.SimContext(dv, t, 0, 1, UInt64(0), nothing, (;), ids, calendar)
    outs = outputs(b, name)
    vals = NamedTuple{outs}(Tuple(fill(NaN, D, L) for _ in outs))
    bctx = BlockSimContext(core, t, Vector{Int}(z), Int(K), parents, _block_past(past, name, outs), noise)
    out = simulate_block!(SWGC.stream(core, String(name)), BlockOutput(vals, nothing, Dict{Symbol,Any}()), b, θ, bctx)
    return out
end
