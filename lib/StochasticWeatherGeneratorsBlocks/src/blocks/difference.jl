# Difference: a variable defined as a parent minus a positive difference, such as TN = TX - ΔT with ΔT Gamma.

"""
    Difference(parent, marginal = Gamma; season = 1, coupling = :raw, coupling_season = 1, dependence = nothing)

The block of a variable equal to its `parent` minus a positive difference with Gamma `marginal`, whose parameters have
trigonometric degree `season` (an Int or a NamedTuple `(α, θ)`).

The difference is coupled to the innovation of the parent by a seasonal correlation of degree `coupling_season`. It is
fitted by [`MaximumLikelihood`](@ref), of which it uses `solver` and `additional_loss`.
"""
struct Difference{F,S} <: AbstractBlock
    parent::Symbol
    marginal::Type{F}
    season::S
    coupling::Symbol
    coupling_season::Int
    dependence::Nothing
end

function Difference(parent::Symbol, marginal::Type = Gamma; season = 1, coupling = :raw, coupling_season = 1,
        dependence = nothing)
    marginal === Gamma || not_available("Difference with the marginal $(nameof(marginal))")
    coupling === :innovation && not_available("Difference(coupling = :innovation)")
    coupling === :raw || throw(ArgumentError("coupling must be :raw, got $(repr(coupling))"))
    dependence === nothing || not_available("Difference(dependence = …)")
    season = _check_season(season, "Difference"; names = (:α, :θ))
    cs = _check_degree(coupling_season, "coupling_season of Difference")
    return Difference(parent, marginal, season, coupling, cs, nothing)
end

# the values and the standardized innovations of the parent are read
inputs(d::Difference) = (d.parent => :innovations,)
default_estimator(::Difference) = MaximumLikelihood()

# a difference takes the solver and the additional loss of a maximum-likelihood fit only
function check_estimator(::Difference, est::MaximumLikelihood)
    d = MaximumLikelihood()
    for f in (:init, :adtype, :maxiters, :pooled_maxiters, :shrinkage, :guard, :tolerance_scale,
            :solve_kwargs)
        _eq(getfield(est, f), getfield(d, f)) || throw(ArgumentError(
            "a Difference uses the solver and the additional_loss of MaximumLikelihood: $f is not used, leave it at " *
            "its default"))
    end
    _check_saved_solver(est.solver, "MaximumLikelihood")
    return nothing
end

"""
    DifferenceParams

The fitted parameters of a [`Difference`](@ref) block.
"""
struct DifferenceParams{M}
    marginals::Vector{M}               # SmoothDistribution per station (K states)
    shape::Array{Float64,3}            # K×T×D caches (Gamma α, θ)
    scale::Array{Float64,3}
    u::Array{Float64,3}                # (2c+1)×K×D coupling coefficients
    ρ::Array{Float64,3}                # K×T×D cache
    loglik::Float64
    nobs::Int
    dof::Int
end

# the days of each (regime, period index) cell
function _cell_days(z, n2t, K::Integer, T::Integer)
    cells = [Int[] for _ in 1:K, _ in 1:T]
    for n in eachindex(z)
        push!(cells[z[n], n2t[n]], n)
    end
    return cells
end

# the coupling coefficients fitted to the daily correlations `cs` at the period indices `ts` (legacy `_fit_cor`)
function _fit_coupling(cs::Vector{Float64}, ts::Vector{Int}, T::Integer, degree::Integer, solver)
    ℓ(u, x) = sum(abs2, _rho_t(t / T, u) - x[i] for (i, t) in enumerate(ts)) / length(x)
    return _solve_unconstrained(ℓ, zeros(2degree + 1), cs; solver)
end

function fit_block(b::Difference, ctx::FitContext)
    name = ctx.name
    par = parent_output(ctx, b.parent).values
    par === nothing && throw(ArgumentError("the parent $(b.parent) of $name has no values in the data"))
    TN = observations(ctx, name)
    D, N = size(TN)
    K, T = ctx.K, ctx.T
    Δ = par .- TN
    bad = findall(<=(0), Δ)
    if !isempty(bad)
        ids, dts = SWGC.stations(ctx.data), SWGC.dates(ctx.data)
        shown = join(("(station $(ids[i[1]]), $(dts[i[2]]), $(b.parent) = $(par[i]), $name = $(TN[i]))"
                      for i in bad[1:min(3, end)]), "; ")
        throw(ArgumentError("$name must be below $(b.parent) on every fit day, but $(length(bad)) value(s) are not, " *
                            "e.g. $shown. Correct or drop these days: the difference must be positive for a Gamma law " *
                            "(use a `window` that excludes them)"))
    end
    est = something(ctx.estimator, default_estimator(b))
    solver = something(est.solver, _solver(ctx))
    cells = _cell_days(ctx.z, ctx.n2t, K, T)
    visited = [k for k in 1:K if count(==(k), ctx.z) >= 2]
    marginals = Any[]
    shape, scale, ρ = (zeros(K, T, D) for _ in 1:3)
    u = zeros(2b.coupling_season + 1, K, D)
    ll, dof = 0.0, 0
    sname(s) = SWGC.stations(ctx.data)[s]
    for s in 1:D
        m0 = _distribution_model(Gamma, T, K, b.season)
        m = _fit_distribution(m0, Δ[s, :], ctx.z, K; n2t = ctx.n2t, solver, additional_loss = est.additional_loss)
        if length(visited) < K
            @warn "Difference $name: regime(s) $(join(setdiff(1:K, visited), ", ")) have fewer than 2 days at station " *
                  "$(sname(s)); the law of all regimes is used for them"
            pooled = _fit_distribution(_distribution_model(Gamma, T, 1, b.season), Δ[s, :], ones(Int, N), 1;
                n2t = ctx.n2t, solver, additional_loss = est.additional_loss)
            for k in setdiff(1:K, visited), p in (:α, :θ)
                getproperty(_coef(m), p)[:, k] .= getproperty(_coef(pooled), p)[:, 1]
            end
        end
        push!(marginals, m)
        shape[:, :, s], scale[:, :, s] = _curve_kt(m, :α, K), _curve_kt(m, :θ, K)
        dof += length(_coef(m))
        for n in 1:N
            ll += logpdf(Gamma(shape[ctx.z[n], ctx.n2t[n], s], scale[ctx.z[n], ctx.n2t[n], s]), Δ[s, n])
        end
        # the coupling with the parent: the daily correlations of each regime, smoothed
        pooled_u = nothing
        for k in 1:K
            ts, cs = Int[], Float64[]
            for t in 1:T
                idx = cells[k, t]
                length(idx) > 1 || continue
                c = cor(par[s, idx], Δ[s, idx])
                isnan(c) || (push!(ts, t); push!(cs, c))
            end
            if isempty(ts)
                @warn "Difference $name: regime $k has no usable daily correlation at station $(sname(s)); " *
                      "the correlations of all regimes are used for it"
                if pooled_u === nothing
                    tp, cp = Int[], Float64[]
                    for t in 1:T
                        idx = reduce(vcat, (cells[kk, t] for kk in 1:K))
                        length(idx) > 1 || continue
                        c = cor(par[s, idx], Δ[s, idx])
                        isnan(c) || (push!(tp, t); push!(cp, c))
                    end
                    isempty(tp) && throw(ArgumentError("no daily correlation between $(b.parent) and $name at station $(sname(s))"))
                    pooled_u = _fit_coupling(cp, tp, T, b.coupling_season, solver)
                end
                u[:, k, s] = pooled_u
            else
                u[:, k, s] = _fit_coupling(cs, ts, T, b.coupling_season, solver)
            end
            ρ[k, :, s] = [_rho_t(t / T, view(u, :, k, s)) for t in 1:T]
        end
    end
    return DifferenceParams(marginals, shape, scale, u, ρ, ll, D * N, dof)
end

SWGC.loglikelihood(::Difference, θ::DifferenceParams) = θ.loglik
SWGC.nobs(::Difference, θ::DifferenceParams) = θ.nobs
nparams(::Difference, θ::DifferenceParams) = θ.dof

function simulate_block!(rng, out::BlockOutput, b::Difference, θ::DifferenceParams, ctx::BlockSimContext)
    name = first(keys(out.values))
    TN = out.values[name]
    haskey(ctx.parents, b.parent) || throw(ArgumentError("block $name needs its parent $(b.parent)"))
    parent = ctx.parents[b.parent]
    ε = parent.innovations
    ε === nothing && throw(ArgumentError("the parent $(b.parent) of $name has no innovations"))
    dif = zeros(size(TN))
    _difference_kernel!(rng, TN, dif, parent.values[b.parent], ε, θ, ctx.z, ctx.n2t, ctx.noise)
    out.derived[:difference] = dif
    return out
end

# the values `TN` and differences `dif` (D×L) below the parent values `Xp`, given its innovations `ε`; a function of its
# arguments so that it is compiled for their types
function _difference_kernel!(rng, TN, dif, Xp, ε, θ, z, n2t, noise)
    D, L = size(TN)
    for s in 1:D, n in 1:L
        k, t = z[n], n2t[n]
        η = noise === nothing ? randn(rng) : noise[s, n]
        r = θ.ρ[k, t, s]
        v = muladd(sqrt(1 - r^2), η, r * ε[s, n])
        d = _quantile(Gamma(θ.shape[k, t, s], θ.scale[k, t, s]), cdf(Normal(), v))
        dif[s, n] = d
        TN[s, n] = Xp[s, n] - d
    end
    return TN
end
