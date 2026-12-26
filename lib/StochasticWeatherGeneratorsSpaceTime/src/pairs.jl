# The pair designs of the pairwise likelihood: which sites are paired, and the expansion of the site pairs to pairs of
# (variable, site) items.

# a positive fraction of the largest distance, exact when rational
function _check_maxdist(maxdist)
    (maxdist isa Real && !(maxdist isa Bool) && isfinite(maxdist) && maxdist > 0) ||
        throw(ArgumentError("maxdist must be a positive fraction of the largest distance, got $(repr(maxdist))"))
    return maxdist isa Union{Integer,Rational} ? Rational{Int}(maxdist) : Float64(maxdist)
end

"""
    AllPairs(; maxdist = 2//3)

The pair design of the codepaper: every pair of sites at most `maxdist` apart, a fraction of the largest distance.

`2//3` is `2 max(h) / 3`, and a `Float64` `f` is `f max(h)`.
"""
struct AllPairs
    maxdist::Union{Rational{Int},Float64}
    AllPairs(maxdist::Union{Rational{Int},Float64}) = new(maxdist)
end
AllPairs(; maxdist=2 // 3) = AllPairs(_check_maxdist(maxdist))

"""
    SampledPairs(; ncenters = 15, npartners = 15, scale = 100.0, nstart = 10)

The pair design of MSTWeatherGen: `ncenters` centres spread over the sites, each paired with `npartners` sites drawn near it.

The centres are the sites nearest to the k-means centroids of the site coordinates, or all the sites when there are at
most `ncenters`; the k-means runs from `nstart` starts and keeps the one with the smallest within-cluster sum of squares.
The partners of a centre are drawn without replacement, a site at `h` km with the weight `1 / ((h / scale)² + 1)`.
"""
struct SampledPairs
    ncenters::Int
    npartners::Int
    scale::Float64
    nstart::Int
    SampledPairs(ncenters::Int, npartners::Int, scale::Float64, nstart::Int) = new(ncenters, npartners, scale, nstart)
end
SampledPairs(; ncenters=15, npartners=15, scale=100.0, nstart=10) = SampledPairs(SWGC.check_count(ncenters, "ncenters", 1),
    SWGC.check_count(npartners, "npartners", 1), SWGC.check_positive(scale, "scale"), SWGC.check_count(nstart, "nstart", 1))

const _PairDesign = Union{AllPairs,SampledPairs}

# the largest distance between paired sites
_maxdist(p::AllPairs, h) = p.maxdist isa Rational ? p.maxdist.num * maximum(h) / p.maxdist.den : p.maxdist * maximum(h)

"""
    site_pairs(design, distances; coords = nothing, crs = :lonlat, rng = nothing) -> (pairs_u0, pairs_u)

Return the site pairs of a pair `design` at the sites of the `D × D` matrix `distances` (km).

`pairs_u0` holds the pairs `(i, j, h)` with `i < j` scored at lag 0, and `pairs_u` the ordered pairs, `(i, i, 0.0)`
included, scored at the other lags. [`SampledPairs`](@ref) needs the site `coords`, a vector of `(lon, lat)` in degrees
(`(x, y)` in km with `crs = :projected`), to place its centres, and draws from `rng`.
"""
site_pairs(design::AllPairs, distances::AbstractMatrix; coords=nothing, crs=:lonlat, rng=nothing) =
    _near_pairs(distances, _maxdist(design, distances))

function site_pairs(design::SampledPairs, distances::AbstractMatrix; coords=nothing, crs=:lonlat, rng=nothing)
    D = size(distances, 1)
    size(distances) == (D, D) || throw(ArgumentError("distances must be a square matrix, got $(size(distances))"))
    m = min(design.npartners, D - 1)
    draws = design.ncenters < D || m < D - 1
    draws && !(rng isa AbstractRNG) && throw(ArgumentError("SampledPairs draws its pairs: give the generator `rng`"))
    if design.ncenters >= D
        centers = collect(1:D)
    else
        coords === nothing && throw(ArgumentError("SampledPairs places its centres from the site coordinates: give `coords`"))
        length(coords) == D || throw(ArgumentError("coords has $(length(coords)) sites but distances has $D"))
        centers = _kmeans_centers(rng, _planar(coords, crs), design.ncenters; nstart=design.nstart)
    end
    unordered = Set{Tuple{Int,Int}}()
    for s in centers, t in _draw_partners(rng, distances, s, m, design.scale)
        push!(unordered, minmax(s, t))
    end
    sites = sort!(unique!([centers; [s for (s, _) in unordered]; [t for (_, t) in unordered]]))
    pairs_u0 = [(s, t, Float64(distances[s, t])) for (s, t) in sort!(collect(unordered))]
    pairs_u = sort!([[(s, t, h) for (s, t, h) in pairs_u0]; [(t, s, h) for (s, t, h) in pairs_u0];
        [(s, s, Float64(distances[s, s])) for s in sites]])
    return pairs_u0, pairs_u
end

# the coordinates (km) of the sites as a 2 × D matrix: equirectangular about the mean latitude for (lon, lat) in degrees
function _planar(coords, crs)
    crs in (:lonlat, :projected) || throw(ArgumentError("crs must be :lonlat or :projected, got $(repr(crs))"))
    xy = Float64[c[k] for k in 1:2, c in coords]
    all(isfinite, xy) || throw(ArgumentError("the coordinates must be finite"))
    crs === :projected && return xy
    φ₀ = deg2rad(sum(view(xy, 2, :)) / size(xy, 2))
    return 6371.0 .* deg2rad.(xy) .* [cos(φ₀), 1.0]
end

# an index drawn with probability proportional to the nonnegative weights `w`, from one uniform draw
function _draw_index(rng, w)
    total = sum(w)
    total > 0 || throw(ArgumentError("no positive weight to draw from"))
    u = rand(rng) * total
    acc, last = 0.0, 0
    for i in eachindex(w)
        w[i] > 0 || continue
        acc += w[i]
        last = i
        acc > u && return i
    end
    return last
end

# the `m` partners of site `s`, drawn without replacement with the weight 1 / ((h / scale)² + 1), all the other sites when
# `m` is their number
function _draw_partners(rng, distances, s, m, scale)
    D = size(distances, 1)
    m == D - 1 && return [t for t in 1:D if t != s]
    w = [t == s ? 0.0 : 1 / ((distances[s, t] / scale)^2 + 1) for t in 1:D]
    partners = Int[]
    for _ in 1:m
        t = _draw_index(rng, w)
        push!(partners, t)
        w[t] = 0.0
    end
    return partners
end

# the sites nearest to the centroids of `k` clusters of the columns of `X`: Lloyd's algorithm from `nstart` k-means++ starts
# drawn in turn from `rng`, keeping the first of those with the smallest within-cluster sum of squares (R's `kmeans`)
function _kmeans_centers(rng, X::AbstractMatrix{Float64}, k::Integer; maxiters=100, nstart=1)
    wss, centers = _kmeans_once(rng, X, k, maxiters)
    for _ in 2:nstart
        w, c = _kmeans_once(rng, X, k, maxiters)
        w < wss && ((wss, centers) = (w, c))
    end
    return centers
end

# one start of `_kmeans_centers`: the within-cluster sum of squares and the centres
function _kmeans_once(rng, X::AbstractMatrix{Float64}, k::Integer, maxiters)
    D = size(X, 2)
    centroids = zeros(2, k)
    d²(s, c) = (X[1, s] - centroids[1, c])^2 + (X[2, s] - centroids[2, c])^2
    centroids[:, 1] = X[:, _draw_index(rng, ones(D))]
    nearest = [d²(s, 1) for s in 1:D]
    for c in 2:k
        centroids[:, c] = X[:, sum(nearest) > 0 ? _draw_index(rng, nearest) : _draw_index(rng, ones(D))]
        for t in 1:D
            nearest[t] = min(nearest[t], d²(t, c))
        end
    end
    cluster = zeros(Int, D)
    for _ in 1:maxiters
        changed = false
        for s in 1:D
            c = argmin(c -> d²(s, c), 1:k)
            changed |= c != cluster[s]
            cluster[s] = c
        end
        changed || break
        for c in 1:k
            members = findall(==(c), cluster)
            isempty(members) || (centroids[:, c] = sum(X[:, members]; dims=2) / length(members))
        end
    end
    wss = sum(s -> d²(s, cluster[s]), 1:D)
    centers = [argmin(s -> d²(s, c), findall(==(c), cluster)) for c in 1:k if c in cluster]
    return wss, sort!(centers)
end

"""
    item_pairs(pairs_u0, pairs_u, p, D) -> (items_u0, items_u)
    item_pairs(design, distances, p; coords, crs, rng) -> (items_u0, items_u)

Expand the site pairs of [`site_pairs`](@ref) to pairs of items `(row i, row j, h, variable i, variable j)`.

The item of variable `v` at site `s` is the row `(v - 1) D + s`. At lag 0, each pair of sites gives every pair of variables,
and each site of the design (with a pair `(s, s)` in `pairs_u`) the pairs of its distinct variables; at the other lags, each
ordered pair of sites gives every ordered pair of variables.
"""
function item_pairs(pairs_u0::AbstractVector, pairs_u::AbstractVector, p::Integer, D::Integer)
    row(v, s) = (v - 1) * D + s
    items_u0 = Tuple{Int,Int,Float64,Int,Int}[(row(v, s), row(w, t), h, v, w) for (s, t, h) in pairs_u0 for v in 1:p for w in 1:p]
    for (s, t, h) in pairs_u
        s == t || continue
        append!(items_u0, (row(v, s), row(w, s), Float64(h), v, w) for v in 1:p for w in v+1:p)
    end
    items_u = Tuple{Int,Int,Float64,Int,Int}[(row(v, s), row(w, t), h, v, w) for (s, t, h) in pairs_u for v in 1:p for w in 1:p]
    return items_u0, items_u
end
item_pairs(design::_PairDesign, distances::AbstractMatrix, p::Integer; kw...) =
    item_pairs(site_pairs(design, distances; kw...)..., p, size(distances, 1))
