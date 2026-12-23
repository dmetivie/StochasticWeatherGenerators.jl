# The block protocol: what a block implements, and the contexts it fits and simulates in.

"""
    AbstractBlock

Supertype of the blocks of a [`ProductGenerator`](@ref): the model of one variable given the regimes and its parents.

A block implements [`fit_block`](@ref), [`simulate_block!`](@ref) and [`nparams`](@ref), and optionally
[`outputs`](@ref), [`inputs`](@ref), [`memory`](@ref), [`scope`](@ref), [`innovations`](@ref),
[`derived_quantities`](@ref), [`likelihood_objective`](@ref), [`is_penalized`](@ref) and `capabilities`.

Experimental: may change in minor releases.
"""
abstract type AbstractBlock end

"""
    AbstractPart

Supertype of the parts of a block, such as [`Occurrence`](@ref) and [`Mixture`](@ref) in a [`Rain`](@ref).
"""
abstract type AbstractPart end

"""
    AbstractScope

Supertype of the scopes of a block: [`StateScope`](@ref) and [`EdgeScope`](@ref).
"""
abstract type AbstractScope end

"""
    StateScope()

The scope of a block whose parameters depend on the regime of the day.
"""
struct StateScope <: AbstractScope end

"""
    EdgeScope()

The scope of a block whose parameters depend on a regime transition.
"""
struct EdgeScope <: AbstractScope end

"""
    outputs(block, name)

Return the variables that `block` named `name` writes; the default is `(name,)`.
"""
outputs(b::AbstractBlock, name::Symbol) = (name,)

"""
    inputs(block)

Return the variables that `block` reads from other blocks, as `Symbol`s or `variable => :innovations` pairs.
"""
inputs(b::AbstractBlock) = ()

"""
    memory(block)

Return the number of past days that `block` reads; the default is 0.
"""
memory(b::AbstractBlock) = 0

"""
    scope(block)

Return the [`AbstractScope`](@ref) of `block`; the default is [`StateScope`](@ref).
"""
scope(b::AbstractBlock) = StateScope()

"""
    likelihood_objective(block)

Return the objective of the log-likelihood that `block` reports (see `LikelihoodTerm`); the default is
`:conditional`, given the regimes, the parents and the previous days.
"""
likelihood_objective(b::AbstractBlock) = :conditional
SWGC.capabilities(b::AbstractBlock) = (;)

"""
    derived_quantities(block)

Return what `block` offers to its children besides its values, such as `:innovations`.
"""
derived_quantities(b::AbstractBlock) = (:innovations,)

"""
    fitted_quantity(block, θ, q, values, ctx::FitContext)

Return the derived quantity `q` of the fitted `block` with parameters `θ` on its training `values`, for a child whose
input is `variable => q`.
"""
fitted_quantity(b::AbstractBlock, θ, q::Symbol, values, ctx) =
    q === :innovations ? innovations(b, θ, values, ctx) :
    not_available("the derived quantity $(repr(q)) of a $(nameof(typeof(b))) block at fit time")

"""
    is_penalized(estimator)
    is_penalized(block, estimator)

Return `true` when the fit maximises more than the log-likelihood: an `additional_loss`, a shrinkage, or data pooled
from other stations. An estimator is not penalized by default, and a block is as penalized as its estimator.
"""
is_penalized(est) = false
is_penalized(b::AbstractBlock, est) = is_penalized(est)

"""
    default_estimator(x)

Return the estimator of the block or part `x` when the algorithm gives none: a NamedTuple of the estimators of its
parts, a single estimator, or `nothing` for a block fitted without one.
"""
default_estimator(x) = nothing

"""
    accepts_estimator(x, est)

Return `true` when the block or part `x` can be fitted by the estimator `est`; the default accepts its
[`default_estimator`](@ref) type only.
"""
accepts_estimator(x, est) = est === nothing ? default_estimator(x) === nothing :
    Base.typename(typeof(est)) === Base.typename(typeof(default_estimator(x)))

"""
    fit_block(block, ctx::FitContext)

Fit `block` in the context `ctx` and return its parameters, which are read-only afterwards.
"""
fit_block(b::AbstractBlock, ctx) = throw(ArgumentError(
    "$(nameof(typeof(b))) does not implement `fit_block(b, ctx::FitContext)`"))

"""
    simulate_block!(rng, out::BlockOutput, block, θ, ctx::BlockSimContext)

Simulate `block` with parameters `θ` into `out` and return `out`.
"""
simulate_block!(rng, out, b::AbstractBlock, θ, ctx) = throw(ArgumentError(
    "$(nameof(typeof(b))) does not implement `simulate_block!(rng, out, b, θ, ctx::BlockSimContext)`"))

"""
    innovations(block, θ, y::NamedTuple, ctx)

Return the D×L standardized innovations of the values `y` under `block`, or `nothing` (the default).
"""
innovations(b::AbstractBlock, θ, y::NamedTuple, ctx) = nothing

"""
    nparams(block, θ)

Return the number of coefficients of `block` fitted by likelihood.
"""
nparams(b::AbstractBlock, θ) = throw(ArgumentError("$(nameof(typeof(b))) does not implement `nparams(b, θ)`"))

StatsAPI.loglikelihood(b::AbstractBlock, θ) = nothing
StatsAPI.nobs(b::AbstractBlock, θ) = 0

"""
    logdensities!(LL, block, θ, ctx)

Reserved: write the log-densities of the observations under `block` into `LL`.
"""
logdensities!(LL, b::AbstractBlock, θ, ctx) = not_available("logdensities! for $(nameof(typeof(b)))")

latent_past(b::AbstractBlock, past) = nothing

# ---------------------------------------------------------------- fit context

"""
    FitContext(data::WeatherData; name, z, K, past, maxmemory, parents, regimes, solver, rng, verbose, estimator, weights)

What a block sees when it fits: the complete window `data`, the hard regime path `z` in `1:K` and the N×K regime
`weights` (one-hot on `z` when not given), the days `past` before the window and the outputs of its `parents`. `estimator` is the estimator of the block in the algorithm of the fit.

The accessors are `hard_regimes`, `weights`, `observations`, `past_observations` and `parent_output`.
`past` is a NamedTuple of D×M matrices or a `WeatherData`, of which the last complete days are kept.
"""
struct FitContext{D<:WeatherData,W<:AbstractMatrix,R,S,G<:AbstractRNG}
    name::Symbol
    data::D
    past::NamedTuple      # var => D×M Matrix{Float64} (complete days) or nothing
    W::W
    z::Vector{Int}
    K::Int
    n2t::Vector{Int}
    T::Int
    calendar::Any
    parents::NamedTuple   # parent var => (values = D×N, innovations = D×N or nothing)
    regimes::R            # FittedRegimes or nothing
    solver::S
    rng::G
    verbose::Bool
    estimator::Any
end

# the trailing run of days complete in every station, at most `m` of them, as a Matrix{Float64}
function _trailing_complete(M::AbstractMatrix, m)
    n = size(M, 2)
    c = 0
    while c < n && (m === nothing || c < m) && !any(ismissing, view(M, :, n - c))
        c += 1
    end
    return c == 0 ? nothing : Matrix{Float64}(M[:, n-c+1:n])
end

_past_namedtuple(::Nothing, m) = (;)
_past_namedtuple(past::NamedTuple, m) = past
function _past_namedtuple(past::WeatherData, m)
    vars = variables(past)
    return NamedTuple{Tuple(vars)}(Tuple(_trailing_complete(past[v], m) for v in vars))
end

function FitContext(data::WeatherData; name::Symbol, z::AbstractVector{<:Integer} = ones(Int, length(dates(data))),
        K::Integer = maximum(z), past = nothing, maxmemory = nothing, parents::NamedTuple = (;), regimes = nothing,
        solver = nothing, rng::AbstractRNG = Random.Xoshiro(0), verbose::Bool = false, estimator = nothing,
        weights = nothing)
    length(z) == length(dates(data)) || throw(DimensionMismatch(
        "z has $(length(z)) values for $(length(dates(data))) days"))
    zi = collect(Int, z)
    W = weights === nothing ? _onehot(zi, K) : _check_weights(weights, length(zi), K)
    cal = SWGC.calendar(data)
    n2t = Int[SWGC.period_index(cal, d) for d in dates(data)]
    return FitContext(name, data, _past_namedtuple(past, maxmemory), W, zi, Int(K), n2t, SWGC.period(cal), cal,
        parents, regimes, solver, rng, verbose, estimator)
end

# soft regime weights: an N×K matrix of nonnegative numbers whose rows sum to one
function _check_weights(W::AbstractMatrix{<:Real}, N::Integer, K::Integer)
    size(W) == (N, K) || throw(DimensionMismatch("the weights are $(join(size(W), "×")), expected $N×$K"))
    all(x -> isfinite(x) && x >= 0, W) || throw(ArgumentError("the weights must be finite and nonnegative"))
    all(n -> isapprox(sum(view(W, n, :)), 1; atol = 1e-8), 1:N) ||
        throw(ArgumentError("the weights of each day must sum to one"))
    return Matrix{Float64}(W)
end
_check_weights(W, N, K) = throw(ArgumentError("the weights must be an N×K matrix, got a $(typeof(W))"))

# whether the regimes of the fit are posterior weights rather than a path
_soft(ctx::FitContext) = !(ctx.W isa SPSM.OneHot)

"""
    hard_regimes(ctx::FitContext)

Return the regime path of the window.
"""
hard_regimes(ctx::FitContext) = ctx.z

"""
    weights(ctx::FitContext)

Return the N×K regime weights of the window: `OneHot` on the regime path, or the posterior probabilities of a fit
with `decode = Posterior()`.
"""
weights(ctx::FitContext) = ctx.W

"""
    observations(ctx::FitContext, v)

Return the D×N values of variable `v` in the window as a `Matrix{Float64}`.
"""
function observations(ctx::FitContext, v::Symbol)
    M = ctx.data[v]
    any(ismissing, M) && throw(ArgumentError("$v has missing values in the fit window"))
    return Matrix{Float64}(M)
end

"""
    past_observations(ctx::FitContext, v, m)

Return the last `m` days of variable `v` before the window as a D×m matrix, or `nothing` when fewer are complete.
"""
function past_observations(ctx::FitContext, v::Symbol, m::Integer)
    M = get(ctx.past, v, nothing)
    (M === nothing || size(M, 2) < m) && return nothing
    return Matrix{Float64}(M[:, end-m+1:end])
end

"""
    parent_output(ctx::FitContext, v)

Return `(values, innovations, derived)` of the parent variable `v` of the block being fitted; `derived` holds the
quantity `q` of an input `v => q`.
"""
function parent_output(ctx::FitContext, v::Symbol)
    haskey(ctx.parents, v) || throw(ArgumentError(
        "block $(ctx.name) has no parent $v; its parents are $(join(repr.(keys(ctx.parents)), ", "))"))
    return ctx.parents[v]
end

# ---------------------------------------------------------------- simulation context

"""
    BlockSimContext

What a block sees when it simulates: the Core `SimContext`, the period index `n2t` and regime path `z` of the steps,
the outputs of its `parents`, the `past` and, for tests, its `noise`.
"""
struct BlockSimContext{C<:SWGC.SimContext}
    core::C
    n2t::Vector{Int}
    z::Vector{Int}
    K::Int
    parents::NamedTuple   # parent var => BlockOutput
    past::NamedTuple      # var => D×M Matrix{Float64} or nothing
    noise::Any            # nothing, or this block's noise
end

"""
    BlockOutput

The output of a block: writable D×L `values` per variable, the standardized `innovations`, and `derived` quantities.
"""
struct BlockOutput{V<:NamedTuple}
    values::V
    innovations::Union{Nothing,Matrix{Float64}}
    derived::Dict{Symbol,Any}
end
BlockOutput(values::NamedTuple; innovations = nothing, derived = Dict{Symbol,Any}()) =
    BlockOutput(values, innovations, derived)

"""
    noise_for(ctx::BlockSimContext, f)

Return the noise given to the block in `ctx`, or `f()` when there is none.
"""
noise_for(ctx::BlockSimContext, f) = ctx.noise === nothing ? f() : ctx.noise

# the solver of a fit, resolved when a block needs one
_solver(ctx::FitContext) = ctx.solver === nothing ? SWGC.default_solver() : ctx.solver
