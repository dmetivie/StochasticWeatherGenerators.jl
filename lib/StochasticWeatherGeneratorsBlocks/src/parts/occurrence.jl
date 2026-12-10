# Occurrence: the wet/dry part of a Rain block, a seasonal Bernoulli chain of memory `memory` given the regimes.

"""
    Occurrence(; memory = 1, season = 1, from = :regimes, copula = nothing, counting = :calendar, additional_loss = nothing)

The occurrence part of a [`Rain`](@ref): wet days follow a Bernoulli chain on the previous `memory` days, with a
trigonometric seasonal curve of degree `season` or monthly tables (`Monthly()`).

`from = :regimes` reuses the regime emission when it covers these stations, `:data` always refits.
`copula` and `counting` apply to `Monthly()` tables only.

In the simulation, the previous days of the first day come from `past`; when `past` holds fewer than `memory` days, the
earlier ones are drawn at the wet frequency of each station.
"""
struct Occurrence{S,C,P} <: AbstractPart
    memory::Int
    season::S
    from::Symbol
    copula::C
    counting::Symbol
    additional_loss::P
end

function Occurrence(; memory = 1, season = 1, from = :regimes, copula = nothing, counting = :calendar,
        additional_loss = nothing)
    (memory isa Integer && !(memory isa Bool) && memory >= 0) ||
        throw(ArgumentError("memory must be an integer of at least 0, got $(repr(memory))"))
    season = _check_season(season, "Occurrence"; monthly = true)
    from in (:regimes, :data) || throw(ArgumentError("from must be :regimes or :data, got $(repr(from))"))
    counting in (:calendar, :legacy) ||
        throw(ArgumentError("counting must be :calendar or :legacy, got $(repr(counting))"))
    if copula !== nothing
        copula isa MultisiteGaussian || throw(ArgumentError(
            "the occurrence copula must be a MultisiteGaussian or nothing, got a $(typeof(copula))"))
        (season isa Monthly && copula.by === :month && copula.estimator isa MomentMatching && isempty(copula.independent)) ||
            not_available("an Occurrence copula other than MultisiteGaussian(by = :month, estimator = MomentMatching()) " *
                          "with season = Monthly()")
    end
    season isa Monthly && additional_loss !== nothing && not_available("additional_loss with Monthly() tables")
    return Occurrence(Int(memory), season, from, copula, counting, additional_loss)
end

memory(o::Occurrence) = o.memory
has_additional_loss(o::Occurrence) = o.additional_loss !== nothing

"""
    OccurrenceParams

The fitted occurrence part of a [`Rain`](@ref): the wet probabilities `P`, their Gaussian thresholds and copula, and the
bookkeeping of the log-likelihood.
"""
struct OccurrenceParams{M}
    model::M                   # SmoothARPeriodicHMM (trig), the frozen/learned HMM (reuse), or nothing (Monthly)
    P::Array{Float64,4}        # trig: K×D×H×T = curve(model, :p); Monthly: K×D×H×12
    thresholds::Union{Nothing,Array{Float64,4}}   # quantile.(Normal(), P) when copula
    copula::Union{Nothing,GaussianDependenceParams}
    pwet::Vector{Float64}      # wet frequency per station
    reused::Bool
    delegate::Bool             # sample via SPSM (spatial emission)
    monthly::Bool
    loglik::Float64
    nobs::Int
    dof::Int
end


# index h of the memory categories of station `s` at step `n`, from the lags in `lag(s, n, i)` (newest day most significant)
@inline function _hindex(lag, s::Int, n::Int, M::Int)
    h = 1
    for i in 1:M
        h += lag(s, n, i) * (1 << (M - i))
    end
    return h
end

# log-likelihood of the occurrences Y (D×L) given the probabilities P[k, s, h, t] and the lags before the first day
function _occurrence_loglik(P::AbstractArray{<:Real,4}, Y::AbstractMatrix{Bool}, Ypast::AbstractMatrix{Bool}, z, n2t, months::Bool)
    D, L = size(Y)
    M = size(Ypast, 2)
    lag(s, n, i) = n - i >= 1 ? Y[s, n-i] : Ypast[s, M+n-i]
    ll = 0.0
    for n in 1:L, s in 1:D
        p = P[z[n], s, _hindex(lag, s, n, M), months ? month_of_index(n2t[n]) : n2t[n]]
        ll += Y[s, n] ? log(p) : log1p(-p)
    end
    return ll
end

# the HMM of the regimes when it can serve as the occurrence model: (model, delegate) or `nothing`
function _reusable_model(R, ctx::FitContext, occ::Occurrence)
    (R === nothing || R.hmm === nothing) && return nothing
    src = R.source
    if src isa Regimes
        return R.owns_occurrence ? (R.hmm, !_is_trig_hmm(R.hmm)) : nothing
    elseif src isa FrozenRegimes
        occ.from === :regimes || return nothing
        ids = String[string(s) for s in SWGC.stations(ctx.data)]
        src.stations === nothing && return nothing
        (length(src.stations) == length(ids) && Set(src.stations) == Set(ids)) || return nothing
        trig = _is_trig_hmm(src.hmm)
        if trig
            (_hmm_memory(src.hmm) == occ.memory && _hmm_degrees(src.hmm).B == occ.season) || return nothing
            return (src.hmm, false)
        end
        src.stations == ids || not_available("spatial regimes whose stations are in another order than the data")
        return (src.hmm, true)
    end
    return nothing
end

# the lags before the first day fitted, from the past or else the first `M` days, and the days fitted as an index range
function _occurrence_lags(ctx::FitContext, name::Symbol, M::Int)
    N = length(ctx.z)
    pm = past_observations(ctx, name, M)
    pm !== nothing && return Matrix{Bool}(pm .> 0), 1:N
    N > M || throw(ArgumentError("the window has $N days: it needs more than the memory $M of the occurrence"))
    return Matrix{Bool}(observations(ctx, name)[:, 1:M] .> 0), (M+1):N
end

# the part `key` of the noise given to a block, or `nothing`
_noise_part(noise, key::Symbol) = noise === nothing ? nothing : get(noise, key, nothing)

# fit of the occurrence part given the regimes in `ctx`; returns (parameters, days used as an index range)
function _fit_occurrence(occ::Occurrence, ctx::FitContext)
    name = ctx.name
    N, K, T, M = length(ctx.z), ctx.K, ctx.T, occ.memory
    Y = Matrix{Bool}(observations(ctx, name) .> 0)
    D = size(Y, 1)
    Ypast, F = _occurrence_lags(ctx, name, M)
    Yf, zf, tf = Y[:, F], ctx.z[F], ctx.n2t[F]
    pwet = vec(mean(Yf; dims = 2))
    if occ.season isa Monthly
        return _fit_occurrence_monthly(occ, ctx, Yf, Ypast, zf, tf, pwet), F
    end
    reuse = occ.from === :regimes ? _reusable_model(ctx.regimes, ctx, occ) : nothing
    if reuse === nothing && occ.from === :regimes && ctx.regimes !== nothing && ctx.regimes.source isa FrozenRegimes
        ctx.verbose && @info "The occurrence of $name is refitted given the regimes: the regime HMM does not cover " *
                             "these stations, memory and season"
    end
    owned = reuse !== nothing && ctx.regimes.owns_occurrence
    if reuse !== nothing
        model, delegate = reuse
        P = _reordered_p(model, ctx, delegate)
        ll = delegate ? 0.0 : (owned ? 0.0 : _occurrence_loglik(P, Yf, Ypast, zf, tf, false))
        return OccurrenceParams(model, P, nothing, nothing, pwet, true, delegate, false, ll, length(Yf), 0), F
    end
    Rsea = ctx.regimes !== nothing && ctx.regimes.source isa Regimes ? ctx.regimes.source.season : 1
    m0 = _new_hmm(K, D, T; memory = M, season = (A = Rsea, B = occ.season))
    model = _fit_hmm_given(m0, Yf, zf, K; n2t = tf, past = (; Y = Ypast), solver = _solver(ctx),
        additional_loss = occ.additional_loss)
    absent = [k for k in 1:K if count(==(k), zf) < 2]
    if !isempty(absent)
        @warn "Occurrence of $name: regime(s) $(join(absent, ", ")) have fewer than 2 days in the window; " *
              "the occurrence of all regimes is used for them"
        pooled = _fit_hmm_given(_new_hmm(1, D, T; memory = M, season = (A = Rsea, B = occ.season)), Yf,
            ones(Int, length(zf)), 1; n2t = tf, past = (; Y = Ypast), solver = _solver(ctx),
            additional_loss = occ.additional_loss)
        c = _hmm_coefs(model)
        Bc = copy(c.B)
        for k in absent
            Bc[k, :, :, :] = _hmm_coefs(pooled).B[1, :, :, :]
        end
        model = _hmm_build(_hmm_a(model), c.A, Bc, T; basis_A = model.basis_A, basis_B = model.basis_B)
    end
    P = Array{Float64}(_hmm_p(model))
    ll = _occurrence_loglik(P, Yf, Ypast, zf, tf, false)
    return OccurrenceParams(model, P, nothing, nothing, pwet, false, false, false, ll, length(Yf), K * D * (1 << M) * (2occ.season + 1)), F
end

# the probabilities of the HMM, with its stations in the order of the data
function _reordered_p(model, ctx::FitContext, delegate::Bool)
    P = try
        Array{Float64}(_hmm_p(model))
    catch
        delegate ? fill(NaN, _hmm_size(model)[1], _hmm_size(model)[2], 1 << _hmm_memory(model), ctx.T) : rethrow()
    end
    src = ctx.regimes.source
    if src isa FrozenRegimes && src.stations !== nothing && !delegate
        ids = String[string(s) for s in SWGC.stations(ctx.data)]
        perm = Int[findfirst(==(s), src.stations) for s in ids]
        P = P[:, perm, :, :]
    end
    return P
end

# occurrence given the regimes, drawn with the probabilities of `θ`; `O` is D×(M+L) and holds the lags first
function _simulate_occurrence!(rng::AbstractRNG, O::Matrix{Bool}, occ::Occurrence, θ::OccurrenceParams, ctx::BlockSimContext)
    return _occ_kernel!(rng, O, occ.memory, θ, θ.copula, ctx.z, ctx.n2t, _noise_part(ctx.noise, :occurrence))
end

# the draws of `_simulate_occurrence!`; a function of its arguments so that it is compiled for their types
function _occ_kernel!(rng, O::Matrix{Bool}, M::Int, θ::OccurrenceParams, cop, z, t, noise)
    D, ML = size(O)
    L = ML - M
    x = zeros(D)
    buf = zeros(D)
    lag(s, n, i) = O[s, M+n-i]
    for n in 1:L
        k, tn = z[n], t[n]
        tt = θ.monthly ? month_of_index(tn) : tn
        kk = k
        if cop !== nothing
            if noise === nothing
                _draw!(rng, x, buf, cop, group_index(cop, k, tn))
            else
                copyto!(x, view(noise, :, n))
            end
            for s in 1:D
                O[s, M+n] = x[s] <= θ.thresholds[kk, s, _hindex(lag, s, n, M), tt]
            end
        else
            for s in 1:D
                u = noise === nothing ? rand(rng) : noise[s, n]
                O[s, M+n] = u <= θ.P[kk, s, _hindex(lag, s, n, M), tt]
            end
        end
    end
    return O
end

# the lags before the first day: from the past, with missing ones drawn as wet with the station frequency (D18)
function _initial_lags!(rng::AbstractRNG, O::Matrix{Bool}, M::Int, pm, pwet::AbstractVector)
    D = size(O, 1)
    have = pm === nothing ? 0 : min(size(pm, 2), M)
    for s in 1:D, j in 1:(M-have)
        O[s, j] = pm === nothing ? false : rand(rng) < pwet[s]
    end
    have > 0 && (O[:, M-have+1:M] .= pm[:, end-have+1:end] .> 0)
    return O
end

# monthly tables (WP-W) and, with a copula, the latent Gaussian correlations by month
function _fit_occurrence_monthly(occ::Occurrence, ctx::FitContext, Yf, Ypast, zf, tf, pwet)
    K = ctx.K
    P, total = _fit_monthly_table(Yf, Ypast, zf, K, tf, occ.memory, occ.counting)
    cop = thresholds = nothing
    if occ.copula !== nothing
        Ω = fit_dependence(occ.copula, _estimator(occ.copula, MomentMatching()), Yf, P, month_of_index.(tf), occ.memory;
            rng = ctx.rng)
        cop = GaussianDependenceParams(:month, Ω, ())
        thresholds = quantile.(Normal(), P)
    end
    ll, dof = _monthly_loglik(P, total)
    return OccurrenceParams(nothing, Array{Float64}(P), thresholds, cop, pwet, false, false, true, ll, length(Yf), dof)
end
