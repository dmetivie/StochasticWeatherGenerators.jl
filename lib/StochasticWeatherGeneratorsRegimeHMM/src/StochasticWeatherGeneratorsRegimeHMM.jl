"""
    StochasticWeatherGeneratorsRegimeHMM

The `RegimeHMM` generator: a hidden Markov model of rain occurrence gives the regimes, and the variables are
modelled given them, by default with the model of the legacy tutorial. It runs on the blocks of
`StochasticWeatherGeneratorsBlocks`.
"""
module StochasticWeatherGeneratorsRegimeHMM

import StochasticWeatherGeneratorsBlocks as Blocks
import StochasticWeatherGeneratorsCore as SWGC
using StochasticWeatherGeneratorsBlocks: Regimes, TwoStage, ProductGenerator, Rain, Temperature, Variable, Difference, AR1
using Distributions: Normal, Gamma
using Dates: Dates

export RegimeHMM

const PRESETS = (:legacy,)
const OTHERS = (:auto, :ignore)

"""
    RegimeHMM(; K = nothing, regimes = nothing, estimation = TwoStage(), kinds = (;), others = :auto,
              preset = :legacy, blocks...)
    RegimeHMM(base::RegimeHMM; overrides...)

The regime-switching generator: regimes from a rain-occurrence HMM, and one block per variable.

`K` (an integer, or a range selected by BIC) or `regimes` (`NoRegimes()`, `Regimes(...)`, `Regimes(pretrained(...))`)
sets the regimes; the default is `Regimes(K = 4)`. Blocks are given by variable, as in `RR = Rain()`; a variable
without a block gets the block of its kind: `Rain()` for rain, `Temperature()` for temperature, `Difference(:TX)`
for a lower temperature when exactly one temperature exists, and a clipped `Variable(Normal)` for the positive kinds.
`kinds` declares the kind of extra columns, as in `kinds = (WIND = :positive,)`, and `others = :ignore` fits only the
variables that have a block.

The second form copies `base`, replacing `K`, `regimes`, `estimation`, `kinds`, `others` or `preset` and merging
`blocks` by name. `fit` resolves the blocks from the columns of the data; `spec` of the fit shows them.
"""
struct RegimeHMM{R,B<:NamedTuple,E} <: Blocks.AbstractProductClass
    regimes::R
    blocks::B
    estimation::E
    kinds::NamedTuple
    others::Symbol
    preset::Symbol

    function RegimeHMM(regimes, blocks, estimation, kinds, others, preset)
        preset in PRESETS || Blocks.not_available(
            "RegimeHMM(preset = $(repr(preset))) (only $(join(repr.(PRESETS), ", ")) exists)")
        regimes isa SWGC.AbstractRegimeSource || throw(ArgumentError(
            "regimes must be NoRegimes(), Regimes(…) or Regimes(pretrained(…)), got a $(typeof(regimes))"))
        estimation isa TwoStage || throw(ArgumentError("estimation must be TwoStage(), got $(repr(estimation))"))
        blocks isa NamedTuple || throw(ArgumentError("the blocks must be a NamedTuple, got a $(typeof(blocks))"))
        for (v, b) in pairs(blocks)
            b isa Blocks.AbstractBlock || throw(ArgumentError(
                "$v must be a block such as Rain() or Temperature(), got a $(typeof(b))"))
        end
        kinds isa NamedTuple && all(k -> k isa Symbol, values(kinds)) || throw(ArgumentError(
            "kinds must be a NamedTuple of symbols such as (WIND = :positive,), got $(repr(kinds))"))
        others in OTHERS || throw(ArgumentError("others must be :auto or :ignore, got $(repr(others))"))
        others === :ignore && isempty(blocks) && throw(ArgumentError(
            "others = :ignore fits only the variables that have a block: declare one, e.g. RegimeHMM(RR = Rain(), others = :ignore)"))
        return new{typeof(regimes),typeof(blocks),typeof(estimation)}(regimes, blocks, estimation, kinds, others, preset)
    end
end

function _regimes(K, regimes, default)
    K !== nothing && regimes !== nothing && throw(ArgumentError(
        "give K or regimes, not both: K = $(repr(K)) and regimes = $(repr(regimes))"))
    regimes !== nothing && return regimes
    K !== nothing && return Regimes(K = K)
    return default
end

function RegimeHMM(; K = nothing, regimes = nothing, estimation = TwoStage(), kinds = (;), others = :auto,
        preset = :legacy, blocks...)
    return RegimeHMM(_regimes(K, regimes, Regimes()), NamedTuple(blocks), estimation, kinds, others, preset)
end

function RegimeHMM(base::RegimeHMM; K = nothing, regimes = nothing, estimation = base.estimation, kinds = base.kinds,
        others = base.others, preset = base.preset, blocks...)
    return RegimeHMM(_regimes(K, regimes, base.regimes), merge(base.blocks, NamedTuple(blocks)), estimation, kinds,
        others, preset)
end

Blocks.with_regimes(a::RegimeHMM, regimes) = RegimeHMM(a; regimes)

Blocks.product(a::RegimeHMM) = ProductGenerator(a.regimes; estimation = a.estimation, a.blocks...)

SWGC.declared_kinds(a::RegimeHMM) = a.kinds
SWGC.likelihood_kind(::Type{<:RegimeHMM}) = :plugin

# the weaker of two likelihood kinds, in the order of `SWGC.LIKELIHOOD_KINDS`
_weakest(a::Symbol, b::Symbol) = findfirst(==(a), SWGC.LIKELIHOOD_KINDS) >= findfirst(==(b), SWGC.LIKELIHOOD_KINDS) ? a : b

# the kind of an instance is at best `:plugin`, and as weak as its declared blocks and regimes make it
SWGC.likelihood_kind(a::RegimeHMM) = _weakest(:plugin, SWGC.likelihood_kind(Blocks.product(a)))

# the variable a block input names, which is either `v` or `v => :innovations`
_input(entry) = entry isa Pair ? first(entry) : entry

function SWGC.requested_variables(a::RegimeHMM)
    a.others === :auto && return nothing
    vars = collect(Symbol, keys(a.blocks))
    for b in values(a.blocks), entry in Blocks.inputs(b)
        v = _input(entry)
        v in vars || push!(vars, v)
    end
    return vars
end

# ---------------------------------------------------------------- default blocks

# the block of the preset `:legacy` for the variable `v` of kind `kind`; `temperature` lists the temperature variables
function _default_block(v::Symbol, kind::Symbol, temperature)
    kind === :rain && return Rain()
    kind === :temperature && return Temperature()
    kind === :lower_temperature &&
        return length(temperature) == 1 ? Difference(only(temperature), Gamma) : Temperature()
    kind in (:radiation, :evapotranspiration, :wind, :positive) &&
        return Variable(Normal; dynamics = AR1(), clip = 0.0)
    kind === :continuous && return Variable(Normal; dynamics = AR1())
    kind === :custom && throw(ArgumentError("declare a block: RegimeHMM($v = …)"))
    throw(ArgumentError("no default block for $v, whose kind is :$kind; declare a block: RegimeHMM($v = …)"))
end

function SWGC.resolve(a::RegimeHMM, data)
    vars = collect(Symbol, SWGC.variables(data))
    kindof = SWGC.kinds(data)
    for v in keys(a.blocks)
        v in vars && continue
        i = SWGC._varindex(vars, collect(Symbol, data.names), v)   # the key may be a column name or an alias of a variable
        i === nothing || throw(ArgumentError(
            "$v is $(vars[i]) here: name the block $(vars[i]) = …, as RegimeHMM($(vars[i]) = …); block keys are the canonical " *
            "variable names ($(join(vars, ", ")))"))
        throw(ArgumentError(
            "no column $v in the data for the block RegimeHMM($v = …); the variables are $(join(vars, ", "))"))
    end
    temperature = [v for v in vars if kindof[v] === :temperature]
    chosen = Dict{Symbol,Any}(pairs(a.blocks))
    # blocks are needed for every variable, or with others = :ignore for the blocks given and their parents
    queue = a.others === :auto ? copy(vars) : collect(Symbol, keys(a.blocks))
    while !isempty(queue)
        v = popfirst!(queue)
        v in vars || continue
        b = get!(() -> _default_block(v, kindof[v], temperature), chosen, v)
        for entry in Blocks.inputs(b)
            haskey(chosen, _input(entry)) || push!(queue, _input(entry))
        end
    end
    names = [v for v in vars if haskey(chosen, v)]
    blocks = NamedTuple{Tuple(names)}(Tuple(chosen[v] for v in names))
    resolved = RegimeHMM(a.regimes, blocks, a.estimation, a.kinds, a.others, a.preset)
    invoke(SWGC.resolve, Tuple{Blocks.AbstractProductClass,Any}, resolved, data)
    return resolved
end

# ---------------------------------------------------------------- equality and printing

Base.:(==)(a::RegimeHMM, b::RegimeHMM) = all(getfield(a, i) == getfield(b, i) for i in 1:fieldcount(RegimeHMM))
Base.hash(a::RegimeHMM, h::UInt) =
    foldl((h, i) -> hash(getfield(a, i), h), 1:fieldcount(RegimeHMM); init = hash(:RegimeHMM, h))

function Base.show(io::IO, a::RegimeHMM)
    d = RegimeHMM()
    print(io, "RegimeHMM(")
    started = false
    function keyword(name, value)
        started && print(io, ", ")
        started = true
        print(io, name, " = ")
        show(io, value)
    end
    (isempty(a.blocks) ? a.regimes != d.regimes : true) && keyword(:regimes, a.regimes)
    a.estimation != d.estimation && keyword(:estimation, a.estimation)
    a.kinds != d.kinds && keyword(:kinds, a.kinds)
    a.others !== d.others && keyword(:others, a.others)
    a.preset !== d.preset && keyword(:preset, a.preset)
    for (v, b) in pairs(a.blocks)
        keyword(v, b)
    end
    print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", a::RegimeHMM)
    show(io, a)
    isempty(a.blocks) && print(io, "  # blocks chosen from your columns at fit time")
end

# ---------------------------------------------------------------- persistence

function SWGC.to_plain(a::RegimeHMM)
    return SWGC.to_plain(a, (regimes = Blocks.encode_field(a.regimes), blocks = map(Blocks.encode_field, a.blocks),
        estimation = Blocks.encode_field(a.estimation), kinds = map(Blocks.encode_field, a.kinds), others = a.others,
        preset = a.preset))
end

function SWGC.from_plain(::Type{RegimeHMM}, f::NamedTuple, version::VersionNumber)
    absent = [n for n in fieldnames(RegimeHMM) if !haskey(f, n)]
    isempty(absent) || throw(ArgumentError(
        "the saved RegimeHMM (v$version) lacks fields $(join(absent, ", ")); update its package or refit"))
    return RegimeHMM(Blocks.decode_field(f.regimes), map(Blocks.decode_field, f.blocks),
        Blocks.decode_field(f.estimation), map(Blocks.decode_field, f.kinds), f.others, f.preset)
end

function __init__()
    SWGC.register_type(RegimeHMM)
end

end
