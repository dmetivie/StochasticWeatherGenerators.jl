# Mixture: the amount part of a Rain block, a seasonal mixture of positive distributions per regime.

# families with a defined starting point
const MIXTURE_FAMILIES = (Exponential, Gamma, Weibull, LogNormal)

"""
    Mixture(D::Type{<:Distribution}, n; season = 1, em = (...), additional_loss = nothing, pool = nothing)
    Mixture(Ds::Type{<:Distribution}...; season = 1, em = (...), additional_loss = nothing, pool = nothing)

The amount part of a [`Rain`](@ref): a mixture of `n` components of family `D`, or one component per family of `Ds`,
with seasonal weights and parameters of degree `season`, fitted by EM.

`pool = NearestSites(…)` fits a dry (regime, station) cell on its wet amounts and those of its nearest stations on the
same days ([`NearestSites`](@ref)); the loglikelihood counts the station's own amounts only.
"""
struct Mixture{F<:Tuple,E,P} <: AbstractPart
    families::F
    season::Int
    em::E
    additional_loss::P
    pool::Union{Nothing,NearestSites}
end

const _MIXTURE_EM = (maxiter = 5000, tol = 2e-4, robust = true)

function Mixture(D::Type{<:Distribution}, n::Integer; kw...)
    n >= 2 || throw(ArgumentError("the number of components must be at least 2, got $n"))
    return Mixture(ntuple(_ -> D, n)...; kw...)
end

function Mixture(Ds::Type{<:Distribution}...; season = 1, em = _MIXTURE_EM, additional_loss = nothing, pool = nothing)
    length(Ds) >= 2 || throw(ArgumentError("a Mixture needs at least two component families, got $(length(Ds))"))
    for D in Ds
        any(F -> D <: F, MIXTURE_FAMILIES) ||
            not_available("Mixture with the family $(nameof(D)) (available: Exponential, Gamma, Weibull, LogNormal)")
    end
    return Mixture(Ds, _check_season(season, "Mixture"), _check_em(em, _MIXTURE_EM), additional_loss,
        _check_pool(pool, "Mixture"))
end

has_additional_loss(m::Mixture) = m.additional_loss !== nothing

# quantile of an amount law at probability `u`, with `u` kept inside (0, 1)
_quantile(d::UnivariateDistribution, u::Real) = quantile(d, clamp(u, nextfloat(0.0), prevfloat(1.0)))

# quantile of a mixture of exponentials with weights `w` and scales `θ`: safeguarded Newton-bisection (D34)
function _expmix_quantile(w::AbstractVector{<:Real}, θ::AbstractVector{<:Real}, u::Real)
    u = clamp(float(u), nextfloat(0.0), prevfloat(1.0))
    upper = u > 0.5
    q = upper ? 1 - u : u
    θmin, θmax = extrema(θ)
    lo, hi = upper ? (-θmin * log(q), -θmax * log(q)) : (-θmin * log1p(-q), -θmax * log1p(-q))
    lo > hi && ((lo, hi) = (hi, lo))
    x = (lo + hi) / 2
    for _ in 1:200
        g = dg = 0.0
        for c in eachindex(w)
            e = exp(-x / θ[c])
            dg += w[c] / θ[c] * e
            g += upper ? -w[c] * e : w[c] * -expm1(-x / θ[c])
        end
        g += upper ? q : -q
        g > 0 ? (hi = x) : (lo = x)
        xn = x - g / dg
        (lo < xn < hi) || (xn = (lo + hi) / 2)
        done = abs(xn - x) <= 1e-13 * xn || hi - lo <= 1e-13 * hi
        x = xn
        done && break
    end
    return x
end

_quantile(d::MixtureModel{Univariate,Continuous,<:Exponential}, u::Real) =
    _expmix_quantile(probs(d), scale.(components(d)), u)

# starting mixture of the amount fits: the legacy two exponentials, else one start per family
function _mixture_start(m::Mixture, T::Integer)
    fam = m.families
    length(fam) >= 2 || throw(ArgumentError("a Mixture needs at least two components, got $(length(fam))"))
    return fam == (Exponential, Exponential) ? _mix_ini(T, m.season) : _mixture_hetero(fam, m.season, T)
end

# fit of the amount part: the mixture of each station and regime on the wet days of `F`, with those of the nearest
# stations for a dry cell when `m.pool` is given, and the cached laws
function _fit_amounts(m::Mixture, ctx::FitContext, RR::Matrix{Float64}, F::AbstractUnitRange)
    D, K, T = size(RR, 1), ctx.K, ctx.T
    solver = _solver(ctx)
    mix0 = _mixture_start(m, T)
    C = length(m.families)
    fit1(v, from) = _fit_mixture(mix0, v; n2t = ctx.n2t[from], maxiter = m.em.maxiter, tol = m.em.tol,
        robust = m.em.robust, solver, additional_loss = m.additional_loss)
    # the loglikelihood of the amounts on the days `idx` of station `s` under the mixture `mk`
    function ownll(mk, s, idx)
        isempty(idx) && return 0.0
        mix = _mixtures(mk)
        return sum(n -> logpdf(mix[ctx.n2t[n]], RR[s, n]), idx; init = 0.0)
    end
    days = m.pool === nothing ? nothing : [Int[n for n in F if ctx.z[n] == k] for k in 1:K]
    dist = m.pool === nothing ? nothing : _site_distances(ctx.data)
    npooled = m.pool === nothing ? nothing : ones(Int, K, D)
    # the cells in order: what each fits (its values and days) and how it is scored; the fits, which are independent, run
    # on threads, then the warnings, likelihoods and counts are added in the order of the cells, whatever the threads
    stations = SWGC.stations(ctx.data)
    cells = NamedTuple[]
    wets = Vector{Vector{Int}}(undef, D)
    for s in 1:D
        wets[s] = Int[n for n in F if RR[s, n] > 0]
        for k in 1:K
            idx = Int[n for n in wets[s] if ctx.z[n] == k]
            v, from, _, ns = days === nothing ? (RR[s, idx], idx, length(idx), 1) :
                             pooled_values(m.pool, RR, s, days[k], >(0.0), dist)
            npooled === nothing || length(v) < 2 || (npooled[k, s] = ns)
            if length(v) < 2
                @warn "Rain $(ctx.name): regime $k has $(length(idx)) wet day(s) at station $(stations[s]); " *
                      "the amounts of all regimes are used for it"
                length(wets[s]) >= 2 || throw(ArgumentError(
                    "station $(stations[s]) has $(length(wets[s])) wet day(s): too few to fit amounts"))
                push!(cells, (; s, k, kind = :all, idx, v = Float64[], from = Int[]))
            else
                push!(cells, (; s, k, kind = length(v) > length(idx) ? :own : :fit, idx, v, from))
            end
        end
    end
    # the jobs: the cells that fit their values, and the fit of all the wet days of each station that has a cell using it
    jobs = Tuple[]
    jobof = zeros(Int, length(cells))
    pooledjob = zeros(Int, D)
    for (c, cell) in enumerate(cells)
        if cell.kind === :all
            if pooledjob[cell.s] == 0
                push!(jobs, (RR[cell.s, wets[cell.s]], wets[cell.s]))
                pooledjob[cell.s] = length(jobs)
            end
            jobof[c] = pooledjob[cell.s]
        else
            push!(jobs, (cell.v, cell.from))
            jobof[c] = length(jobs)
        end
    end
    results = Vector{Any}(undef, length(jobs))
    Threads.@threads for j in eachindex(jobs)
        results[j] = try
            fit1(jobs[j]...)
        catch e
            e isa InterruptException && rethrow()
            e
        end
    end
    for r in results
        r isa Exception && throw(r)
    end
    fits = Matrix{Any}(undef, D, K)
    ll, nobs, dof = 0.0, 0, 0
    for (c, cell) in enumerate(cells)
        mk, h = results[jobof[c]]
        if cell.kind === :fit
            ll += _loglik_history(h)
        else
            # a cell with the amounts of other stations, or with those of all regimes, counts its own in the loglikelihood
            ll += ownll(mk, cell.s, cell.idx)
        end
        nobs += length(cell.idx)
        fits[cell.s, cell.k] = mk
        dof += length(_coef(mk))
    end
    return identity.(fits), ll, nobs, dof, npooled
end

# the laws of the fitted mixtures by period index: exponential mixtures as arrays of weights and scales, else as laws
function _mixture_caches(amounts::AbstractMatrix, families::Tuple, T::Integer)
    D, K = size(amounts)
    C = length(families)
    mixes = Array{MixtureModel}(undef, K, T, D)
    for s in 1:D, k in 1:K
        mixes[k, :, s] = _mixtures(amounts[s, k])
    end
    all(==(Exponential), families) || return nothing, mixes
    weights = Array{Float64}(undef, C, T, K, D)
    scales = Array{Float64}(undef, C, T, K, D)
    for s in 1:D, k in 1:K, t in 1:T
        weights[:, t, k, s] = probs(mixes[k, t, s])
        scales[:, t, k, s] = scale.(components(mixes[k, t, s]))
    end
    return (weights, scales), nothing
end
