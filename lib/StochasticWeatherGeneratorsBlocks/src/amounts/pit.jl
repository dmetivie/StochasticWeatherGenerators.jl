# The probability integral transform of the amounts, with the ties of rounded amounts spread out.
#
# Mirrors david_proj/ecad_data.jl:85-98 (HMM_Spatial_codepaper 1f782e0 + working tree, snapshot sha256 5e8683a7…) for
# `spread_small_amounts`.

"""
    spread_small_amounts([rng, ]R; a, b, step = 0.1)

Return `R` with the amounts of each station in `(0, b]`, rounded to `step`, replaced by `a + (b - a)` times their rank
after a jitter of one `step`.
"""
function spread_small_amounts(rng::AbstractRNG, R; a, b, step = 0.1)
    spread = copy(R)
    for s in axes(R, 1)
        small = findall(r -> 0 < r <= b, view(R, s, :))
        jittered = R[s, small] .+ step .* (rand(rng, length(small)) .- 0.5)
        spread[s, small] = a .+ (b - a) .* invperm(sortperm(jittered)) ./ length(small)
    end
    return spread
end
spread_small_amounts(R; kw...) = spread_small_amounts(Random.default_rng(), R; kw...)

# the law of the amount of station `s` in regime `k` at period index `t`, whatever the amount part
function _amount_law(d::AmountFitData, k::Int, t::Int, s::Int)
    c = d.caches
    c.laws !== nothing && return c.laws[k, t, s]
    c.mixtures !== nothing && return c.mixtures[k, t, s]
    return MixtureModel(Exponential.(c.expmix[2][:, t, k, s]), Categorical(c.expmix[1][:, t, k, s]))
end

"""
    pit(d::AmountFitData; ties = :none, rng = Random.default_rng(), resolution = 0.1)
    pit(g, v::Symbol[, data]; ties = :none, rng = Random.default_rng(), resolution = 0.1)

Return the probability integral transform of the wet amounts under their fitted laws: a D×N matrix with `NaN` where a
station is dry or the day is not fitted, or for a fitted generator `g` and the Rain block `v` the tuple `(dates, U)`.

`ties = :jitter` breaks the ties of the rounded amounts of a [`Spliced`](@ref) body, with `spread_small_amounts` of step
`resolution` drawn from `rng`. Without `data` the training data of `g` is used.
"""
function pit(d::AmountFitData; ties::Symbol = :none, rng::AbstractRNG = Random.default_rng(), resolution::Real = 0.1)
    ties in (:none, :jitter) || throw(ArgumentError("ties must be :none or :jitter, got $(repr(ties))"))
    R = d.RR
    if ties === :jitter
        d.amount isa Spliced || not_available("pit(…; ties = :jitter) for the amounts $(nameof(typeof(d.amount)))")
        R = copy(R)
        R[:, d.days] = spread_small_amounts(rng, R[:, d.days]; a = minimum(d.amount.body), b = d.amount.at,
            step = resolution)
    end
    U = fill(NaN, size(R))
    for n in d.days, s in axes(R, 1)
        d.wet[s, n] && (U[s, n] = cdf(_amount_law(d, d.z[n], d.n2t[n], s), R[s, n]))
    end
    return U
end
