# The product engine: a regime source and blocks fitted in dependency order, with their fitted parameters.

"""
    AbstractProductClass <: AbstractGenerator

Supertype of the generator classes built on the product engine.

A class implements [`product`](@ref), which returns the [`ProductGenerator`](@ref) it stands for, and inherits fit,
simulation, read-outs and persistence.

Experimental: may change in minor releases.
"""
abstract type AbstractProductClass <: SWGC.AbstractGenerator end

"""
    product(alg::AbstractProductClass) -> ProductGenerator

Return the [`ProductGenerator`](@ref) that the resolved class `alg` stands for.
"""
function product end

"""
    expand(alg)

Return the [`ProductGenerator`](@ref) of the class `alg`, to read or edit its blocks.
"""
expand(alg::AbstractProductClass) = product(alg)

"""
    with_regimes(alg, regimes)

Return the class `alg` with its regime source replaced by `regimes`; classes that derive their regimes override it.
"""
with_regimes(alg::AbstractProductClass, regimes) = alg

"""
    ProductGenerator(regimes = NoRegimes(); blocks...)

The generator with a regime source and one block per variable, written as keywords: `ProductGenerator(Regimes(K = 3);
RR = Rain(), TX = Temperature())`.

Blocks are fitted given the regimes, in the order of their dependencies.
"""
struct ProductGenerator{R,B<:NamedTuple} <: AbstractProductClass
    regimes::R
    blocks::B
end

function ProductGenerator(regimes = NoRegimes(); blocks...)
    regimes isa SWGC.AbstractRegimeSource || throw(ArgumentError(
        "the first argument must be a regime source (NoRegimes(), Regimes(…)), got a $(typeof(regimes))"))
    for (name, b) in pairs(blocks)
        b isa AbstractBlock || throw(ArgumentError("$name must be a block (Rain(), Temperature(), …), got a $(typeof(b))"))
    end
    return ProductGenerator(regimes, NamedTuple(blocks))
end

product(p::ProductGenerator) = p
with_regimes(p::ProductGenerator, regimes) = ProductGenerator(regimes; p.blocks...)

# ---------------------------------------------------------------- class hooks

SWGC.capabilities(alg::AbstractProductClass) = (regimes = !(product(alg).regimes isa NoRegimes),)
SWGC.regime_source(alg::AbstractProductClass) = product(alg).regimes

SWGC.default_algorithm(::AbstractProductClass) = TwoStage()

# the data variables of the blocks, their outputs, and those of their parents
function SWGC.requested_variables(p::ProductGenerator)
    vars = Symbol[]
    for (name, b) in pairs(p.blocks)
        fitted = [o for o in outputs(b, name) if o !== :RO]
        for v in (isempty(fitted) ? [name] : fitted)
            v in vars || push!(vars, v)
        end
    end
    for (name, b) in pairs(p.blocks), entry in inputs(b)
        v = entry isa Pair ? first(entry) : entry
        v in vars || push!(vars, v)
    end
    return vars
end

# ---------------------------------------------------------------- fitted parameters

"""
    FittedBlock(spec, θ, loglik, dof, nobs)

A fitted block: its `spec`, parameters `θ` and the log-likelihood, degrees of freedom and observations of its margin.

`fb.name` reads the field `name` of the parameters `θ`, as in `swg[:TX].models`.
"""
struct FittedBlock{S,P}
    spec::S
    θ::P
    loglik::Union{Nothing,Float64}
    dof::Int
    nobs::Int
end

const _FITTEDBLOCK_FIELDS = (:spec, :θ, :loglik, :dof, :nobs)

Base.getproperty(fb::FittedBlock, s::Symbol) =
    s in _FITTEDBLOCK_FIELDS ? getfield(fb, s) : getproperty(getfield(fb, :θ), s)
Base.propertynames(fb::FittedBlock, private::Bool = false) =
    (_FITTEDBLOCK_FIELDS..., propertynames(getfield(fb, :θ))...)

"""
    FittedRegimes

The fitted regime source: its `source`, emission `hmm`, `K` regimes, transition matrices `A` (K×K×T), the `path` over
the effective window, the full path of frozen regimes, the climatological frequencies and the likelihood bookkeeping.
"""
struct FittedRegimes{S,H}
    source::S
    hmm::H
    K::Int
    A::Array{Float64,3}      # K×K×T (cache)
    path::Vector{Int}        # over the effective window
    pathdates::Vector{Date}  # dates of `path`
    fullpath::Vector{Int}    # frozen: whole frozen path; learned: = path
    fulldates::Vector{Date}
    clim::Matrix{Float64}    # K×T frequency of fullpath by period index
    freq::Vector{Float64}
    loglikelihood::Union{Nothing,Float64}
    dof::Int
    owns_occurrence::Bool    # Stage-1 emission reused as the rain occurrence
    history::Any             # (converged, iterations, loglikelihood) of the Baum-Welch fit, or nothing
end

FittedRegimes(source, hmm, K, A, path, pathdates, fullpath, fulldates, clim, freq, loglikelihood, dof,
    owns_occurrence) = FittedRegimes(source, hmm, K, A, path, pathdates, fullpath, fulldates, clim, freq,
    loglikelihood, dof, owns_occurrence, nothing)

"""
    ProductParams

The fitted parameters of a [`ProductGenerator`](@ref): the fitted `regimes`, the fitted `blocks` by name, the fit
`order`, the largest memory of the blocks and the `training` data (not persisted).
"""
struct ProductParams{R,B<:NamedTuple}
    regimes::R
    blocks::B
    order::Vector{Symbol}
    maxmemory::Int
    training::Any
end

# a fitted generator of a class on the product engine
const _ProductFit = SWGC.FittedGenerator{<:AbstractProductClass}
