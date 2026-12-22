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
likelihood_objective(r::Rain) = dependence_objective(r.copula) === :composite ? :composite : :conditional
SWGC.capabilities(r::Rain) = dependence_capabilities(r.copula)
derived_quantities(::Rain) = (:occurrence, :pdry)   # :pdry is reserved
has_additional_loss(r::Rain) =
    has_additional_loss(r.occurrence) || (r.amount !== nothing && has_additional_loss(r.amount))
is_penalized(r::Rain) = is_penalized(r.occurrence) || (r.amount !== nothing && is_penalized(r.amount))

"""
    RainParams

The fitted parameters of a [`Rain`](@ref) block.

`amount_npooled[k, s]` is the number of stations whose amounts the cell of regime `k` and station `s` was fitted on (1
for its own only), or `nothing` when the amount part does not pool.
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
    amount_npooled::Union{Nothing,Matrix{Int}}   # K×D
end
RainParams(occurrence, amounts, expmix, mixtures, copula, ll, nobs, dof) =
    RainParams(occurrence, amounts, expmix, mixtures, copula, ll, nobs, dof, nothing)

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
    amounts, ll, nobs, dof, npooled = _fit_amounts(b.amount, ctx, RR, F)
    expmix, mixtures = b.amount isa Mixture ? _mixture_caches(amounts, b.amount.families, ctx.T) : (nothing, nothing)
    cop = nothing
    if b.copula !== nothing
        cop = fit_amount_dependence(b.copula, ctx, _amount_fit_data(b, ctx, RR, F, occ, amounts, expmix, mixtures))
    end
    return RainParams(occ, amounts, expmix, mixtures, cop, ll, nobs, dof, npooled)
end

# what a dependence of the amounts sees when it fits: the amounts, the days of the fit and, when it needs them, the dry
# probabilities of the occurrence
function _amount_fit_data(b::Rain, ctx::FitContext, RR::Matrix{Float64}, F::UnitRange{Int}, occ::OccurrenceParams, amounts,
        expmix, mixtures)
    D, N = size(RR)
    pdry = fill(NaN, D, N)
    if needs_pdry(b.copula)
        M = b.occurrence.memory
        any(isnan, occ.P) && throw(ArgumentError(
            "the dependence $(nameof(typeof(b.copula))) needs the wet probabilities of the occurrence, " *
            "which the regimes of this fit do not give"))
        Ypast, _ = _occurrence_lags(ctx, ctx.name, M)
        O = hcat(Ypast, Matrix{Bool}(RR[:, F] .> 0))
        pdry[:, F] = dry_probability(occ.P, O, M, ctx.z[F], ctx.n2t[F]; monthly = occ.monthly)
    end
    laws = amounts isa SplicedParams ? amounts.laws : nothing
    return AmountFitData(RR, BitMatrix(RR .> 0), F, pdry, ctx.z, ctx.n2t, ctx.K, ctx.T, b.amount, amounts,
        (laws = laws, expmix = expmix, mixtures = mixtures))
end

SWGC.loglikelihood(::Rain, θ::RainParams) = θ.occurrence.loglik + θ.amount_loglik
SWGC.nobs(::Rain, θ::RainParams) = θ.occurrence.nobs
nparams(::Rain, θ::RainParams) = θ.occurrence.dof + θ.amount_dof

# the data variable of the occurrences of the block, among the past variables
_rain_pastkey(past::NamedTuple, out::Symbol) = haskey(past, out) ? out : (haskey(past, :RR) ? :RR : nothing)

function simulate_block!(rng, out::BlockOutput, b::Rain, θ::RainParams, ctx::BlockSimContext)
    outkey = first(keys(out.values))
    return _simulate_rain!(rng, out, out.values[outkey], outkey, b, θ, ctx)
end

# the simulation of a Rain block into the values `Y`, a function of them so that it is compiled for their type
function _simulate_rain!(rng, out, Y, outkey, b::Rain, θ::RainParams, ctx::BlockSimContext)
    D, L = size(Y)
    occ = b.occurrence
    M = occ.memory
    oc = θ.occurrence
    pk = _rain_pastkey(ctx.past, outkey)
    pm = pk === nothing ? nothing : ctx.past[pk]
    O = Matrix{Bool}(undef, D, M + L)
    _initial_lags!(rng, O, M, pm, oc.pwet)
    occnoise = _noise_part(ctx.noise, :occurrence)
    if occnoise isa AbstractMatrix{Bool}
        size(occnoise) == (D, L) || throw(DimensionMismatch(
            "the occurrence noise is $(size(occnoise)) for $D stations and $L days"))
        O[:, M+1:end] = occnoise
    elseif oc.delegate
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
        pdry = nothing
        if needs_pdry(b.copula)
            any(isnan, oc.P) && throw(ArgumentError(
                "the dependence $(nameof(typeof(b.copula))) needs the wet probabilities of the occurrence, " *
                "which the regimes of this generator do not give"))
            pdry = dry_probability(oc.P, O, M, ctx.z, ctx.n2t; monthly = oc.monthly)
            out.derived[:pdry] = pdry
        end
        U = fill(NaN, D, L)
        simulate_amount_levels!(rng, U, b.copula, θ.copula,
            AmountSimData(O, M, pdry, ctx.z, ctx.n2t, _noise_part(ctx.noise, :amount)))
        for n in 1:L, s in 1:D
            Y[s, n] = O[s, M+n] ? _amount_quantile(θ, ctx.z[n], ctx.n2t[n], s, U[s, n]) : 0.0
        end
    end
    out.derived[:occurrence] = BitMatrix(O[:, M+1:end])
    return out
end

# the amount of station `s` in regime `k` at period index `t` at the level `u` of its law
_amount_quantile(θ::RainParams, k::Int, t::Int, s::Int, u::Real)::Float64 =
    θ.expmix !== nothing ? _expmix_quantile(view(θ.expmix[1], :, t, k, s), view(θ.expmix[2], :, t, k, s), u) :
    θ.mixtures !== nothing ? _quantile(θ.mixtures[k, t, s], u) : _quantile(θ.amounts.laws[k, t, s], u)
