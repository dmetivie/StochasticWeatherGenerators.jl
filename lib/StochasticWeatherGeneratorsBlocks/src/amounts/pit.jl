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
