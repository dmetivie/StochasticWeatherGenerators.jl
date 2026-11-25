# Variable: a seasonal AR(1) per station given the regimes, with Gaussian dependence between the residuals.

"""
    AR1()

The dynamics of a [`Variable`](@ref): a seasonal AR(1), `y[n] = μ + ρ y[n-1] + σ ε[n]`.
"""
struct AR1 end

"""
    Variable(marginal; dynamics = AR1(), season = 1, copula = MultisiteGaussian(...), clip = nothing, additional_loss = nothing)
    Temperature(; kw...)

The block of a continuous variable with a Normal `marginal` and seasonal AR(1) `dynamics` whose parameters have
trigonometric degree `season`, an Int or a NamedTuple `(μ, ρ, σ)` of degrees.

`clip = c` returns `max(y, c)`; the recursion stays unclipped. `Temperature(; kw...)` is `Variable(Normal; kw...)`.
"""
struct Variable{F,D,S,C,X,P} <: AbstractBlock
    marginal::Type{F}
    dynamics::D
    season::S
    copula::C
    clip::X
    additional_loss::P
end

function Variable(marginal::Type; dynamics = AR1(), season = 1,
        copula = MultisiteGaussian(by = :regime, estimator = PearsonResiduals()), clip = nothing, additional_loss = nothing)
    marginal === Normal || not_available("Variable($(nameof(marginal)))")
    dynamics isa AR1 || not_available("Variable(dynamics = $(repr(dynamics)))")
    season = _check_season(season, "Variable"; names = (:μ, :ρ, :σ))
    if copula !== nothing
        copula isa MultisiteGaussian ||
            throw(ArgumentError("copula must be a MultisiteGaussian or nothing, got a $(typeof(copula))"))
        copula.estimator === nothing || copula.estimator isa PearsonResiduals ||
            not_available("a Variable copula with the estimator $(nameof(typeof(copula.estimator)))")
    end
    clip === nothing || clip isa Real || not_available("Variable(clip = $(repr(clip)))")
    return Variable(marginal, dynamics, season, copula, clip === nothing ? nothing : Float64(clip), additional_loss)
end

Temperature(; kw...) = Variable(Normal; kw...)

memory(::Variable) = 1
SWGC.likelihood_kind(::Variable) = :conditional
has_additional_loss(v::Variable) = v.additional_loss !== nothing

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
    copula::Union{Nothing,GaussianDependenceParams}
    clip::Union{Nothing,Float64}
    loglik::Float64
    nobs::Int
    dof::Int
end

fit_block(::Variable, ctx::FitContext) = _not_implemented("fit_block(::Variable, …)", "B4")
simulate_block!(rng, out::BlockOutput, ::Variable, θ, ctx::BlockSimContext) =
    _not_implemented("simulate_block!(…, ::Variable, …)", "B4")
nparams(::Variable, θ) = _not_implemented("nparams(::Variable, …)", "B4")
innovations(::Variable, θ, y::NamedTuple, ctx) = _not_implemented("innovations(::Variable, …)", "B4")
