# Read-outs of a fitted product generator: components, regimes, curves, correlations and information criteria.

function SWGC.nregimes(g::_ProductFit)
    R = SWGC.params(g).regimes
    return R.source isa NoRegimes ? nothing : R.K
end

function SWGC.simulated_variables(g::_ProductFit)
    blocks = SWGC.params(g).blocks
    return Symbol[v for (name, fb) in pairs(blocks) for v in outputs(fb.spec, name)]
end

function SWGC.component(g::_ProductFit, v::Symbol)
    for (name, fb) in pairs(SWGC.params(g).blocks)
        v in outputs(fb.spec, name) && return fb
    end
    throw(ArgumentError("no block of the generator simulates $v; they simulate $(join(SWGC.simulated_variables(g), ", "))"))
end

SWGC.transitions(g::_ProductFit; kw...) = _regime_readout(g, :transitions) do R
    copy(R.A)
end

SWGC.regime_model(g::_ProductFit; kw...) = _regime_readout(g, :regime_model) do R
    R.hmm
end

# the read-out of the fitted regimes, or the Core refusal when there are none
function _regime_readout(f, g, name::Symbol)
    R = SWGC.params(g).regimes
    R.source isa NoRegimes && return invoke(getfield(SWGC, name), Tuple{SWGC.FittedGenerator}, g)
    return f(R)
end

"""
    correlation(g, v; regime = nothing, month = nothing, lag = 0)

Return the station correlation matrix used for variable `v`, of regime `regime` or month `month` when the dependence is
grouped by them, and at time `lag` for a dependence in time.
"""
function SWGC.correlation(g::_ProductFit, v; regime = nothing, month = nothing, lag::Integer = 0)
    fb = g[v]
    cop = _dependence_of(fb.θ)
    cop === nothing && throw(ArgumentError("the block of $v has no dependence between stations"))
    cop isa GaussianDependenceParams || return dependence_correlation(cop; regime, month, lag)
    lag == 0 || not_available("correlation(…; lag = $lag) of a Gaussian dependence")
    idx = if cop.by === :regime
        regime === nothing && throw(ArgumentError(
            "the correlation of $v is grouped by regime: pass `regime = k` in 1:$(length(cop.used))"))
        regime
    elseif cop.by === :month
        month === nothing && throw(ArgumentError("the correlation of $v is grouped by month: pass `month = m` in 1:12"))
        month
    else
        1
    end
    (idx isa Integer && 1 <= idx <= length(cop.used)) || throw(ArgumentError(
        "the correlation of $v has groups 1:$(length(cop.used)), got $(repr(idx))"))
    return copy(cop.used[idx])
end

# the dependence model of a fitted block: the amounts of a Rain, else its occurrence copula
_dependence_of(θ::RainParams) = θ.amounts === nothing ? θ.occurrence.copula : θ.copula
_dependence_of(θ::AR1Params) = θ.copula
_dependence_of(θ) = nothing

"""
    decode(g[, data]; method = :viterbi, rng = nothing)

Return the regime path of the fit data, or of `data`, as `(date column => dates, :regime => path)`.
"""
function SWGC.decode(g::_ProductFit, args...; method::Symbol = :viterbi, rng = nothing)
    method === :viterbi || (method === :posterior ? not_available("decode(…; method = :posterior)") :
        throw(ArgumentError("method must be :viterbi, got $(repr(method))")))
    R = SWGC.params(g).regimes
    R.source isa NoRegimes && return invoke(SWGC.decode, Tuple{SWGC.FittedGenerator}, g)
    isempty(args) || return _decode_data(g, only(args); rng)
    return NamedTuple{(SWGC.fitinfo(g).datecol, :regime)}((copy(R.pathdates), copy(R.path)))
end

# the Viterbi path of the regimes of `data`: the HMM of the regimes with the occurrence emissions of the rain block when
# both are trigonometric, else the external HMM on its own stations
function _decode_data(g, data; rng = nothing)
    prm = SWGC.params(g)
    R, src = prm.regimes, prm.regimes.source
    info = SWGC.fitinfo(g)
    wd = _noise_past(g, data)
    wd isa WeatherData || throw(ArgumentError("decode needs data: a WeatherData or a table, got a $(typeof(data))"))
    rains = [(n, fb) for (n, fb) in pairs(prm.blocks) if fb.spec isa Rain]
    isempty(rains) && throw(ArgumentError("decoding needs a Rain block: the regimes follow its occurrence"))
    name, fb = first(rains)
    gids = String[string(s) for s in SWGC.stations(g)]
    occ = fb.θ.occurrence
    if _is_trig_hmm(R.hmm) && occ.model !== nothing && _is_trig_hmm(occ.model)
        Hc, Oc = _hmm_coefs(R.hmm), _hmm_coefs(occ.model)
        B = Oc.B
        if occ.reused && src isa FrozenRegimes && src.stations !== nothing && src.stations != gids
            B = B[:, Int[findfirst(==(s), src.stations) for s in gids], :, :]
        end
        model = _hmm_build(_hmm_a(R.hmm), Hc.A, B, 366; basis_A = R.hmm.basis_A, basis_B = occ.model.basis_B)
        ids = gids
    elseif src isa Regimes
        model, ids = R.hmm, gids      # learned spatial regimes: their HMM on the stations of the generator
    else
        (src isa FrozenRegimes && src.stations !== nothing) || throw(ArgumentError(
            "decoding with these regimes needs the stations of their HMM: pass `stations` to `Regimes(hmm, path; stations)`"))
        model, ids = R.hmm, src.stations
    end
    dids = String[string(s) for s in SWGC.stations(wd)]
    rows = Int[(i = findfirst(==(s), dids); i === nothing ? throw(ArgumentError("the data has no station $s")) : i) for s in ids]
    X = wd[name][rows, :]
    any(ismissing, X) && throw(ArgumentError("the data has missing values of $name: decoding needs complete days"))
    Y = Matrix{Bool}(Matrix{Float64}(X) .> 0)
    M = _hmm_memory(model)
    size(Y, 2) > M || throw(ArgumentError("the data has $(size(Y, 2)) days; decoding needs more than the memory $M"))
    dts = SWGC.dates(wd)
    cal = info.calendar
    n2t = Int[SWGC.period_index(cal, d) for d in dts[M+1:end]]
    path = _viterbi(model, Y[:, M+1:end], Y[:, 1:M]; n2t, rng)
    return NamedTuple{(info.datecol, :regime)}((collect(dts[M+1:end]), path))
end

"""
    curve(g, var, par; station, regime = :, history = false)

Return the seasonal curve of parameter `par` of the block of `var` at `station`: a vector of length T for one `regime`,
else a K×T matrix.

Rain has `:p` (keyword `h`), `:α` and `:θ` (keyword `component`) of a mixture or `:splice` and the parameters of the tail
of a spliced amount; a Variable has `:μ`, `:ρ`, `:σ`; a Difference has `:α`,
`:θ` and `:ρ`.
"""
function curve(g::_ProductFit, var::Symbol, par::Symbol; station, regime = :, history::Bool = false, h::Integer = 1,
        component::Integer = 1)
    history && not_available("curve(…; history = true)")
    fb = g[var]
    ids = String[string(s) for s in SWGC.stations(g)]
    s = findfirst(==(string(station)), ids)
    s === nothing && throw(ArgumentError("no station $(repr(station)); the stations are $(join(ids, ", "))"))
    c = _curve_of(fb.spec, fb.θ, par, s, h, component)
    regime === (:) && return c
    (regime isa Integer && 1 <= regime <= size(c, 1)) || throw(ArgumentError(
        "regime must be an integer in 1:$(size(c, 1)) or `:`, got $(repr(regime))"))
    return c[regime, :]
end

_bad_parameter(b, par, valid) = throw(ArgumentError(
    "no parameter $(repr(par)) in a $(nameof(typeof(b))) block; the parameters are $(join(repr.(valid), ", "))"))

function _curve_of(b::Variable, θ::AR1Params, par::Symbol, s, h, component)
    par in (:μ, :ρ, :σ) || _bad_parameter(b, par, (:μ, :ρ, :σ))
    return Matrix{Float64}(getproperty(θ, par)[:, :, s])
end

function _curve_of(b::Difference, θ::DifferenceParams, par::Symbol, s, h, component)
    par in (:α, :θ, :ρ) || _bad_parameter(b, par, (:α, :θ, :ρ))
    return Matrix{Float64}((par === :α ? θ.shape : par === :θ ? θ.scale : θ.ρ)[:, :, s])
end

# the K×T curve of a tail parameter of a spliced amount at station index `s`
_tail_curve(sp::SplicedParams, par::Symbol, s::Int) =
    Matrix{Float64}(reduce(vcat, [SPSM.curve(sp.tails[k, s], par) for k in axes(sp.tails, 1)]))

function _curve_of(b::Rain, θ::RainParams, par::Symbol, s, h, component)
    if b.amount isa Spliced && θ.amounts isa SplicedParams
        tailnames = _family_names(b.amount.tail.family)
        par in (:p, :splice, tailnames...) || _bad_parameter(b, par, (:p, :splice, tailnames...))
        par === :splice && return Matrix{Float64}(θ.amounts.p[:, :, s])
        par === :p || return _tail_curve(θ.amounts, par, s)
    end
    par in (:p, :α, :θ) || _bad_parameter(b, par, (:p, :α, :θ))
    if par === :p
        P = θ.occurrence.P
        1 <= h <= size(P, 3) || throw(ArgumentError("h must be in 1:$(size(P, 3)), got $h"))
        return Matrix{Float64}(P[:, s, h, :])
    end
    θ.amounts === nothing && throw(ArgumentError("this Rain block has no amounts"))
    C = length(b.amount.families)
    1 <= component <= C || throw(ArgumentError("component must be in 1:$C, got $component"))
    if θ.expmix !== nothing
        return Matrix{Float64}(permutedims((par === :α ? θ.expmix[1] : θ.expmix[2])[component, :, :, s]))
    end
    par === :α || not_available("curve(…, :θ) of a heterogeneous mixture")
    K, T = size(θ.mixtures, 1), size(θ.mixtures, 2)
    return Float64[probs(θ.mixtures[k, t, s])[component] for k in 1:K, t in 1:T]
end

"""
    marginal(fb::FittedBlock, s, k, t)

Return the univariate law of the block at station index `s`, regime `k` and period index `t`: the amount mixture of a
Rain block or the Gamma of a Difference block.
"""
marginal(fb::FittedBlock{<:Difference}, s::Int, k::Int, t::Int) = Gamma(fb.θ.shape[k, t, s], fb.θ.scale[k, t, s])
marginal(fb::FittedBlock{<:Variable}, s::Int, k::Int, t::Int) =
    not_available("the marginal of a Variable (its law is conditional on the previous day)")

# ---------------------------------------------------------------- information criteria

# names of the blocks, and of the regimes, that were fitted with an `additional_loss`
function _loss_blocks(g)
    p = product(SWGC.spec(g))
    names = String[string(name) for (name, b) in pairs(p.blocks) if has_additional_loss(b)]
    p.regimes isa Regimes && p.regimes.additional_loss !== nothing && pushfirst!(names, "regimes")
    return names
end

# names of the blocks whose likelihood is composite
_composite_blocks(g) = String[string(name) for (name, fb) in pairs(SWGC.params(g).blocks) if SWGC.likelihood_kind(fb.spec) === :composite]

function _check_composite(g)
    names = _composite_blocks(g)
    isempty(names) || throw(ArgumentError("aic/bic are not valid for the composite likelihood of block $(first(names)) " *
                                          "(CLIC is reserved)"))
    return nothing
end

function _check_additional_loss(g)
    _check_composite(g)
    h = SWGC.fitinfo(g).history
    (h isa NamedTuple && get(h, :additional_loss, false) === true) || return nothing
    throw(ArgumentError("aic/bic are not available when a block or the regimes use additional_loss " *
                        "(effective degrees of freedom are not computed in this version); blocks: " *
                        join(_loss_blocks(g), ", ")))
end

function StatsAPI.bic(g::_ProductFit; by::Symbol = :total)
    _check_additional_loss(g)
    return invoke(StatsAPI.bic, Tuple{SWGC.FittedGenerator}, g; by)
end

function StatsAPI.aic(g::_ProductFit; by::Symbol = :total)
    _check_additional_loss(g)
    return invoke(StatsAPI.aic, Tuple{SWGC.FittedGenerator}, g; by)
end

function StatsAPI.aicc(g::_ProductFit; by::Symbol = :total)
    _check_additional_loss(g)
    return invoke(StatsAPI.aicc, Tuple{SWGC.FittedGenerator}, g; by)
end

function SWGC.bic_by(g::_ProductFit, by::Symbol; criterion::Symbol = :bic)
    _check_additional_loss(g)
    by === :block || throw(ArgumentError("`$criterion(g; by = :$by)` is not available; use `by = :total` or `by = :block`"))
    criterion in (:bic, :aic, :aicc) || throw(ArgumentError("criterion must be :bic, :aic or :aicc, got $(repr(criterion))"))
    function crit(ll, k, n)
        criterion === :bic && return -2ll + k * log(n)
        criterion === :aic && return -2ll + 2k
        n - k - 1 > 0 || throw(ArgumentError("AICc needs nobs > dof + 1 (nobs = $n, dof = $k)"))
        return -2ll + 2k + 2k * (k + 1) / (n - k - 1)
    end
    prm = SWGC.params(g)
    names, vals = Symbol[], Float64[]
    prm.regimes.loglikelihood === nothing ||
        (push!(names, :regimes); push!(vals, crit(prm.regimes.loglikelihood, prm.regimes.dof, length(prm.regimes.path))))
    for (name, fb) in pairs(prm.blocks)
        fb.loglik === nothing && continue
        push!(names, name)
        push!(vals, crit(fb.loglik, fb.dof, fb.nobs))
    end
    return NamedTuple{Tuple(names)}(Tuple(vals))
end
function marginal(fb::FittedBlock{<:Rain}, s::Int, k::Int, t::Int)
    θ = fb.θ
    θ.amounts isa SplicedParams && return θ.amounts.laws[k, t, s]
    if θ.expmix !== nothing
        return MixtureModel(Exponential.(θ.expmix[2][:, t, k, s]), Categorical(θ.expmix[1][:, t, k, s]))
    end
    θ.mixtures === nothing && not_available("the marginal of a Rain block without amounts")
    return θ.mixtures[k, t, s]
end

# the regime path of the days of `wd` and the first day that has a regime, for the generator `g`: the training path, or
# the decoded one for data that is given
function _pit_regimes(g, wd, given::Bool)
    N = length(SWGC.dates(wd))
    SWGC.nregimes(g) === nothing && return ones(Int, N), 1
    given || return copy(SWGC.params(g).regimes.path), 1
    d = SWGC.decode(g, wd)
    dts = collect(SWGC.dates(wd))
    first_day = findfirst(==(first(d[1])), dts)
    z = ones(Int, N)
    z[first_day:end] = d[2]
    return z, first_day
end

function pit(g::_ProductFit, v::Symbol, data = nothing; ties::Symbol = :none, rng::AbstractRNG = Random.default_rng(),
        resolution::Real = 0.1)
    fb = g[v]
    b = fb.spec
    (b isa Rain && b.amount !== nothing) || throw(ArgumentError("pit needs a Rain block with amounts, and $v is not one"))
    prm = SWGC.params(g)
    wd = data === nothing ? prm.training : _noise_past(g, data)
    wd === nothing && throw(ArgumentError(
        "the training data is not saved with the generator: pass the data to `pit(g, $(repr(v)), data)`"))
    wd isa WeatherData || throw(ArgumentError("pit needs data: a WeatherData or a table, got a $(typeof(data))"))
    gids = String[string(s) for s in SWGC.stations(g)]
    dids = String[string(s) for s in SWGC.stations(wd)]
    rows = Int[(i = findfirst(==(s), dids); i === nothing ? throw(ArgumentError("the data has no station $s")) : i) for s in gids]
    X = wd[v][rows, :]
    any(ismissing, X) && throw(ArgumentError("the data has missing values of $v: pit needs complete days"))
    cal = SWGC.fitinfo(g).calendar
    dts = collect(SWGC.dates(wd))
    z, first_day = _pit_regimes(g, wd, data !== nothing)
    θ = fb.θ
    amounts = θ.amounts
    RR = Matrix{Float64}(X)
    N = length(dts)
    d = AmountFitData(RR, BitMatrix(RR .> 0), first_day:N, fill(NaN, size(RR)), z,
        Int[SWGC.period_index(cal, t) for t in dts], prm.regimes.K, SWGC.period(cal), b.amount, amounts,
        (laws = amounts isa SplicedParams ? amounts.laws : nothing, expmix = θ.expmix, mixtures = θ.mixtures))
    return (dates = dts, U = pit(d; ties, rng, resolution))
end
