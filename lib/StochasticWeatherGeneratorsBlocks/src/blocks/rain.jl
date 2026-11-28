# Rain: occurrence and amounts of precipitation given the regimes, with a dependence between stations for the amounts.

"""
    Rain(; occurrence = Occurrence(), amount = Mixture(Exponential, 2), copula = MultisiteGaussian(...))

The block of a rain variable: wet/dry [`Occurrence`](@ref), wet-day amounts from a [`Mixture`](@ref) or a
[`Spliced`](@ref) law and a `copula` between the stations for the amounts.

The `copula` is a [`MultisiteGaussian`](@ref) or any dependence `x` of the amounts with `amount_dependence(x) == true`.
With `amount = nothing` the block simulates the occurrence only, as the variable `:RO`, and `copula` is not used.
"""
struct Rain{O<:Occurrence,A,C} <: AbstractBlock
    occurrence::O
    amount::A     # Union{Nothing,Mixture,Spliced}
    copula::C     # Union{Nothing,MultisiteGaussian, a dependence of the amounts}
end

function Rain(; occurrence = Occurrence(), amount = Mixture(Exponential, 2),
        copula = MultisiteGaussian(by = :regime, estimator = PairwiseRank(), independent = :last))
    occurrence isa Occurrence || throw(ArgumentError("occurrence must be an Occurrence, got a $(typeof(occurrence))"))
    amount isa Seasonal && not_available(
        "a Seasonal as the amount of a Rain block; wrap it as Spliced(body, Seasonal(…); at = …)")
    (amount === nothing || amount isa Mixture || amount isa Spliced) ||
        throw(ArgumentError("amount must be a Mixture, a Spliced or nothing, got a $(typeof(amount))"))
    if copula !== nothing
        amount_dependence(copula) || throw(ArgumentError(
            "copula must be a MultisiteGaussian, a dependence of the amounts or nothing, got a $(typeof(copula))"))
        copula isa MultisiteGaussian && !(copula.estimator === nothing || copula.estimator isa PairwiseRank) &&
            not_available("a Rain copula with the estimator $(nameof(typeof(copula.estimator)))")
    end
    return Rain(occurrence, amount, copula)
end

outputs(r::Rain, name::Symbol) = r.amount === nothing ? (:RO,) : (name,)
memory(r::Rain) = r.occurrence.memory
SWGC.likelihood_kind(r::Rain) = _weakest(:conditional, dependence_likelihood_kind(r.copula))
SWGC.capabilities(r::Rain) = dependence_capabilities(r.copula)
derived_quantities(::Rain) = (:occurrence, :pdry)   # :pdry is reserved
has_additional_loss(r::Rain) =
    has_additional_loss(r.occurrence) || (r.amount !== nothing && has_additional_loss(r.amount))

"""
    RainParams

The fitted parameters of a [`Rain`](@ref) block.
"""
struct RainParams{A}
    occurrence::OccurrenceParams
    amounts::A                 # Matrix{SmoothSeasonalMixture} D×K, SplicedParams, or nothing
    expmix::Union{Nothing,NTuple{2,Array{Float64,4}}}   # (weights C×T×K×D, scales C×T×K×D) for exponential mixtures
    mixtures::Union{Nothing,Array{MixtureModel,3}}      # K×T×D, heterogeneous only
    copula::Any                # GaussianDependenceParams, the parameters of another dependence, or nothing
    amount_loglik::Float64
    amount_nobs::Int
    amount_dof::Int
end

# groups of days of a dependence structure: the days of each regime, of each month, or all of them
function _dependence_groups(by::Symbol, z, n2t, K::Integer)
    by === :regime && return [findall(==(k), z) for k in 1:K]
    by === :month && return [findall(==(m), month_of_index.(n2t)) for m in 1:12]
    return [collect(1:length(z))]
end

function _gaussian_params(cop::MultisiteGaussian, mats, K)
    ind = cop.independent === :last ? _last_group(K) : cop.independent
    return GaussianDependenceParams(cop.by, mats, ind)
end

function fit_block(b::Rain, ctx::FitContext)
    occ, F = _fit_occurrence(b.occurrence, ctx)
    if b.amount === nothing
        return RainParams(occ, nothing, nothing, nothing, nothing, 0.0, 0, 0)
    end
    RR = observations(ctx, ctx.name)
    amounts, ll, nobs, dof = _fit_amounts(b.amount, ctx, RR, F)
    expmix, mixtures = b.amount isa Mixture ? _mixture_caches(amounts, b.amount.families, ctx.T) : (nothing, nothing)
    cop = nothing
    if b.copula !== nothing
        b.copula isa MultisiteGaussian || _not_implemented("the amount dependence $(nameof(typeof(b.copula)))", "C4")
        est = _estimator(b.copula, PairwiseRank())
        groups = _dependence_groups(b.copula.by, ctx.z, ctx.n2t, ctx.K)
        cop = _gaussian_params(b.copula, fit_dependence(b.copula, est, RR, RR .> 0, groups; rng = ctx.rng), ctx.K)
    end
    return RainParams(occ, amounts, expmix, mixtures, cop, ll, nobs, dof)
end

SWGC.loglikelihood(::Rain, θ::RainParams) = θ.occurrence.loglik + θ.amount_loglik
SWGC.nobs(::Rain, θ::RainParams) = θ.occurrence.nobs
nparams(::Rain, θ::RainParams) = θ.occurrence.dof + θ.amount_dof

# the data variable of the occurrences of the block, among the past variables
_rain_pastkey(past::NamedTuple, out::Symbol) = haskey(past, out) ? out : (haskey(past, :RR) ? :RR : nothing)

function simulate_block!(rng, out::BlockOutput, b::Rain, θ::RainParams, ctx::BlockSimContext)
    outkey = first(keys(out.values))
    Y = out.values[outkey]
    D, L = size(Y)
    occ = b.occurrence
    M = occ.memory
    oc = θ.occurrence
    pk = _rain_pastkey(ctx.past, outkey)
    pm = pk === nothing ? nothing : ctx.past[pk]
    O = Matrix{Bool}(undef, D, M + L)
    _initial_lags!(rng, O, M, pm, oc.pwet)
    if oc.delegate
        Ypast = O[:, 1:M]
        O[:, M+1:end] = _rand_emissions(rng, oc.model, ctx.z, ctx.n2t, Ypast)
    else
        _simulate_occurrence!(rng, O, occ, oc, ctx)
    end
    if b.amount === nothing
        for n in 1:L, s in 1:D
            Y[s, n] = O[s, M+n]
        end
    else
        _simulate_amounts!(rng, Y, O, M, θ, ctx)
    end
    out.derived[:occurrence] = BitMatrix(O[:, M+1:end])
    return out
end

# the amount of station `s` in regime `k` at period index `t` at the level `u` of its law
_amount_quantile(θ::RainParams, k::Int, t::Int, s::Int, u::Real) =
    θ.expmix !== nothing ? _expmix_quantile(view(θ.expmix[1], :, t, k, s), view(θ.expmix[2], :, t, k, s), u) :
    θ.mixtures !== nothing ? _quantile(θ.mixtures[k, t, s], u) : _quantile(θ.amounts.laws[k, t, s], u)

function _simulate_amounts!(rng::AbstractRNG, RR::AbstractMatrix{Float64}, O::Matrix{Bool}, M::Int, θ::RainParams,
        ctx::BlockSimContext)
    D, L = size(RR)
    cop = θ.copula
    noise = ctx.noise === nothing ? nothing : ctx.noise.amount
    x = zeros(D)
    for n in 1:L
        k, tn = ctx.z[n], ctx.n2t[n]
        any(view(O, :, M + n)) || (RR[:, n] .= 0.0; continue)
        if noise !== nothing
            copyto!(x, view(noise, :, n))
        elseif cop !== nothing
            draw!(rng, x, cop, group_index(cop, k, tn))
        else
            randn!(rng, x)
        end
        for s in 1:D
            if O[s, M+n]
                RR[s, n] = _amount_quantile(θ, k, tn, s, cdf(Normal(), x[s]))
            else
                RR[s, n] = 0.0
            end
        end
    end
    return RR
end
