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
    R.A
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
    correlation(g, v; regime = nothing, month = nothing)

Return the station correlation matrix used for variable `v`, of regime `regime` or month `month` when the dependence is
grouped by them.
"""
function SWGC.correlation(g::_ProductFit, v; regime = nothing, month = nothing)
    _not_implemented("correlation", "B6")
end

"""
    decode(g[, data]; method = :viterbi, rng = nothing)

Return the regime path of the fit data, or of `data`, as `(date column => dates, :regime => path)`.
"""
function SWGC.decode(g::_ProductFit, args...; method::Symbol = :viterbi, rng = nothing)
    method === :viterbi || (method === :posterior ? not_available("decode(â€¦; method = :posterior)") :
        throw(ArgumentError("method must be :viterbi, got $(repr(method))")))
    R = SWGC.params(g).regimes
    R.source isa NoRegimes && return invoke(SWGC.decode, Tuple{SWGC.FittedGenerator}, g)
    isempty(args) || return _decode_data(g, only(args); rng)
    return NamedTuple{(SWGC.fitinfo(g).datecol, :regime)}((copy(R.pathdates), copy(R.path)))
end

_decode_data(g, data; rng = nothing) = _not_implemented("decode(g, data)", "B6")

"""
    curve(g, var, par; station, regime = :, history = false)

Return the seasonal curve of parameter `par` of the block of `var` at `station`: a vector of length T for one `regime`,
else a K×T matrix.

Rain has `:p` (keyword `h`), `:α` and `:θ` (keyword `component`); a Variable has `:μ`, `:ρ`, `:σ`; a Difference has `:α`,
`:θ` and `:ρ`.
"""
function curve(g::_ProductFit, var::Symbol, par::Symbol; station, regime = :, history::Bool = false, kw...)
    history && not_available("curve(…; history = true)")
    _not_implemented("curve", "B6")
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

function _check_additional_loss(g)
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
    _not_implemented("bic(g; by = :block)", "B6")
end
function marginal(fb::FittedBlock{<:Rain}, s::Int, k::Int, t::Int)
    θ = fb.θ
    if θ.expmix !== nothing
        return MixtureModel(Exponential.(θ.expmix[2][:, t, k, s]), Categorical(θ.expmix[1][:, t, k, s]))
    end
    θ.mixtures === nothing && not_available("the marginal of a Rain block without amounts")
    return θ.mixtures[k, t, s]
end
