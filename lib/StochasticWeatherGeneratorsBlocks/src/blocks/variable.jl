# Variable: a seasonal AR(1) per station given the regimes, with Gaussian dependence between the residuals.

"""
    AR1()

The dynamics of a [`Variable`](@ref): a seasonal AR(1), `y[n] = μ + ρ y[n-1] + σ ε[n]`.
"""
struct AR1 end

"""
    Variable(marginal; dynamics = AR1(), season = 1, dependence = MultisiteGaussian(...), clip = nothing)
    Temperature(; kw...)

The block of a continuous variable with a Normal `marginal` and seasonal AR(1) `dynamics` whose parameters have
trigonometric degree `season`, an Int or a NamedTuple `(μ, ρ, σ)` of degrees.

`clip = c` returns `max(y, c)`; the recursion stays unclipped. `Temperature(; kw...)` is `Variable(Normal; kw...)`.
Its estimator is the NamedTuple `(dynamics = AR1Fit(…), dependence = PearsonResiduals())`.
"""
struct Variable{F,D,S,C,X} <: AbstractBlock
    marginal::Type{F}
    dynamics::D
    season::S
    dependence::C
    clip::X
end

function Variable(marginal::Type; dynamics = AR1(), season = 1, dependence = MultisiteGaussian(by = :regime),
        clip = nothing)
    marginal === Normal || not_available("Variable($(nameof(marginal)))")
    dynamics isa AR1 || not_available("Variable(dynamics = $(repr(dynamics)))")
    season = _check_season(season, "Variable"; names = (:μ, :ρ, :σ))
    if dependence !== nothing
        dependence isa MultisiteGaussian ||
            throw(ArgumentError("dependence must be a MultisiteGaussian or nothing, got a $(typeof(dependence))"))
    end
    clip === nothing || clip isa Real || not_available("Variable(clip = $(repr(clip)))")
    return Variable(marginal, dynamics, season, dependence, clip === nothing ? nothing : Float64(clip))
end

Temperature(; kw...) = Variable(Normal; kw...)

memory(::Variable) = 1
default_estimator(v::Variable) =
    (dynamics = AR1Fit(), dependence = v.dependence === nothing ? nothing : PearsonResiduals())

"""
    AR1Params

The fitted parameters of a [`Variable`](@ref) block.
"""
struct AR1Params{M}
    models::Vector{M}                 # SmoothAR1 per station (K columns, or single when K == 1)
    μ::Array{Float64,3}               # K×T×D caches
    ρ::Array{Float64,3}
    σ::Array{Float64,3}
    init::Vector{Any}                 # the _ar1_init starts
    dependence::Union{Nothing,GaussianDependenceParams}
    clip::Union{Nothing,Float64}
    loglik::Float64
    nobs::Int
    dof::Int
end


# degree of the trigonometric basis of the mean, for the starting point of the fit
_mean_degree(season::Integer) = Int(season)
_mean_degree(season::NamedTuple) = Int(season.μ)

# standardized residuals of `X` (D×L) given the previous values, `y0` (D×1) before the first day or `nothing`:
# ε[s, n] = (y[s, n] - ρ[k, t, s] y[s, n-1] - μ[k, t, s]) / σ[k, t, s]; the first day is masked without `y0`
function _ar1_residuals(μ, ρ, σ, X::AbstractMatrix, y0, z, n2t)
    D, L = size(X)
    ε = zeros(D, L)
    mask = trues(D, L)
    for n in 1:L, s in 1:D
        k, t = z[n], n2t[n]
        if n == 1
            if y0 === nothing
                mask[s, 1] = false
            else
                ε[s, 1] = (X[s, 1] - ρ[k, t, s] * y0[s, 1] - μ[k, t, s]) / σ[k, t, s]
            end
        else
            ε[s, n] = (X[s, n] - ρ[k, t, s] * X[s, n-1] - μ[k, t, s]) / σ[k, t, s]
        end
    end
    return ε, mask
end

function fit_block(b::Variable, ctx::FitContext)
    est = something(ctx.estimator, default_estimator(b))
    name = ctx.name
    X = observations(ctx, name)
    D, N = size(X)
    K, T = ctx.K, ctx.T
    pm = past_observations(ctx, name, 1)
    spec = _ar1_spec(b.season, T)
    solver = _solver(ctx)
    deg = _mean_degree(b.season)
    models = Any[]
    inits = Any[]
    μ, ρ, σ = (zeros(K, T, D) for _ in 1:3)
    dof = 0
    for s in 1:D
        y = X[s, :]
        init = _ar1_init(y, ctx.n2t, deg, T)
        m0 = _ar1_model(spec, T, K, init)
        past = pm === nothing ? nothing : (; Y = [pm[s, 1]])
        m = _fit_ar1(m0, y, ctx.z, K; n2t = ctx.n2t, past, solver, additional_loss = est.dynamics.additional_loss)
        absent = [k for k in 1:K if count(==(k), ctx.z) < 2]
        if !isempty(absent)
            @warn "Variable $name: regime(s) $(join(absent, ", ")) have fewer than 2 days at station " *
                  "$(SWGC.stations(ctx.data)[s]); the fit of all regimes is used for them"
            pooled = _fit_ar1(_ar1_model(spec, T, 1, init), y, ones(Int, N), 1; n2t = ctx.n2t, past, solver,
                additional_loss = est.dynamics.additional_loss)
            for k in absent, p in (:μ, :ρ, :σ)
                getproperty(_coef(m), p)[:, k] .= getproperty(_coef(pooled), p)[:, 1]
            end
        end
        push!(models, m)
        push!(inits, init)
        μ[:, :, s], ρ[:, :, s], σ[:, :, s] = _curve_kt(m, :μ, K), _curve_kt(m, :ρ, K), _curve_kt(m, :σ, K)
        dof += length(_coef(m))
    end
    ε, mask = _ar1_residuals(μ, ρ, σ, X, pm, ctx.z, ctx.n2t)
    ll = _ar1_loglik(ε, mask, σ, ctx.z, ctx.n2t)
    cop = nothing
    if b.dependence !== nothing
        groups = _dependence_groups(b.dependence.by, ctx.z, ctx.n2t, K)
        cop = _gaussian_params(b.dependence, fit_dependence(b.dependence, est.dependence, ε, mask, groups; rng = ctx.rng), K)
    end
    return AR1Params(models, μ, ρ, σ, inits, cop, b.clip, ll, count(mask), dof)
end

# the Gaussian log-likelihood of the standardized residuals `ε` of the days in `mask`, of standard deviations `σ[k, t, s]`
_ar1_loglik(ε::AbstractMatrix, mask::AbstractMatrix{Bool}, σ::Array{Float64,3}, z, n2t) =
    -0.5 * sum(abs2, ε[mask]) - sum(log(σ[z[n], n2t[n], s]) for s in axes(ε, 1), n in axes(ε, 2) if mask[s, n]) -
    0.5 * log(2π) * count(mask)

SWGC.loglikelihood(::Variable, θ::AR1Params) = θ.loglik
SWGC.nobs(::Variable, θ::AR1Params) = θ.nobs
nparams(::Variable, θ::AR1Params) = θ.dof

# the day before the window as a D×1 matrix, or `nothing` when the past is absent or has no day
_previous_day(pm) = pm === nothing || size(pm, 2) == 0 ? nothing : pm[:, end:end]

function innovations(::Variable, θ::AR1Params, y::NamedTuple, ctx)
    name = first(keys(y))
    X = Matrix{Float64}(first(values(y)))
    y0 = _previous_day(get(ctx.past, name, nothing))
    ε, mask = _ar1_residuals(θ.μ, θ.ρ, θ.σ, X, y0, ctx.z, ctx.n2t)
    if y0 === nothing
        # no previous day: standardize the first day with the stationary law of its state
        for s in axes(X, 1)
            k, t = ctx.z[1], ctx.n2t[1]
            r = θ.ρ[k, t, s]
            ε[s, 1] = (X[s, 1] - θ.μ[k, t, s] / (1 - r)) / (θ.σ[k, t, s] / sqrt(1 - r^2))
        end
    end
    return ε
end

function simulate_block!(rng, out::BlockOutput, b::Variable, θ::AR1Params, ctx::BlockSimContext)
    name = first(keys(out.values))
    Y = out.values[name]
    ε = zeros(size(Y))
    y0 = _previous_day(get(ctx.past, name, nothing))
    _ar1_kernel!(rng, Y, ε, θ, θ.dependence, ctx.z, ctx.n2t, y0, ctx.noise)
    return BlockOutput(out.values, ε, out.derived)
end

# the recursion of the values `Y` and standardized innovations `ε` (D×L); a function of its arguments so that it is
# compiled for their types
function _ar1_kernel!(rng, Y, ε, θ, cop, z, t, y0, noise)
    D, L = size(Y)
    x = zeros(D)
    buf = zeros(D)
    yprev = zeros(D)
    drawε!(n) = if cop !== nothing
        _draw!(rng, x, buf, cop, group_index(cop, z[n], t[n]))
    else
        randn!(rng, x)
    end
    if y0 !== nothing
        yprev .= view(y0, :, 1)
    else
        # start at the stationary law of the first state (D15)
        drawε!(1)
        k, t1 = z[1], t[1]
        for s in 1:D
            r = θ.ρ[k, t1, s]
            yprev[s] = θ.μ[k, t1, s] / (1 - r) + θ.σ[k, t1, s] / sqrt(1 - r^2) * x[s]
        end
    end
    c = θ.clip
    for n in 1:L
        if noise === nothing
            drawε!(n)
            ε[:, n] = x
        else
            ε[:, n] = view(noise, :, n)
        end
        k, tn = z[n], t[n]
        for s in 1:D
            yprev[s] = θ.μ[k, tn, s] + θ.ρ[k, tn, s] * yprev[s] + θ.σ[k, tn, s] * ε[s, n]
            Y[s, n] = c === nothing ? yprev[s] : (yprev[s] > c ? yprev[s] : c)
        end
    end
    return Y
end
