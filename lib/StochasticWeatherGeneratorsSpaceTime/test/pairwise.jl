# The pairwise censored likelihood of a multivariate field: the pair kernels against quadrature, the accumulator against a
# sum over every pair of items, the pair designs and their expansion to items.

# Φ₂(h, k; ρ) on the grid `cs × cs` by the θ-integral of Drezner and Wesolowsky,
# Φ(h)Φ(k) + 1/2π ∫₀^asin ρ exp(-(h² + k² - 2hk sin θ) / 2cos²θ) dθ, with Simpson's rule on `n` intervals
function Φ₂_quadrature(cs, ρ; n=20000)
    s = asin(ρ) / n
    θ = (0:n) .* s
    weights = [k == 0 || k == n ? 1.0 : iseven(k) ? 2.0 : 4.0 for k in 0:n] .* (s / 3 / 2π)
    a, b = @.(1 / (2cos(θ)^2)), @.(sin(θ) / cos(θ)^2)
    return [cdf(Normal(), h) * cdf(Normal(), k) + sum(weights[i] * exp(-(h^2 + k^2) * a[i] + h * k * b[i]) for i in eachindex(θ))
            for h in cs, k in cs]
end

# a pair kernel at correlation ρ (clamped to ±0.9999 as in the likelihood) and thresholds c₁, c₂
function kernel_at(kernel, z₁, z₂, c₁, c₂, ρ; bivariate_cdf = :tsay_ke)
    r = clamp(ρ, -0.9999, 0.9999)
    return kernel(z₁, z₂, c₁, c₂, cdf(Normal(), c₁), cdf(Normal(), c₂), erf(c₁ / sqrt(2)), erf(c₂ / sqrt(2)), r,
        sqrt(1 - r^2), inv(2 * (1 - r^2)), log(1 - r^2) / 2, ST._cdf_constants(bivariate_cdf)(r))
end

# Simpson's rule for ∫ₐᵇ f on `n` intervals
simpson(f, a, b; n=20000) = (s = (b - a) / n; s / 3 * (f(a) + f(b) + 4sum(f(a + (2i - 1) * s) for i in 1:n÷2) +
                                                     2sum(f(a + 2i * s) for i in 1:n÷2-1)))

# a structure of two variables correlated in space and time
mv_structure(; kw...) = MultivariateGneitingMatern(merge(ST.default_start(MultivariateGneitingMatern, 2), (a₁ = 2.0,
    α₁ = 0.8, a₂ = 3.0, α₂ = 0.6, β = 0.6, d₁ = 1.5, ε₁ = 0.7, δ = 0.4, g₁ = 1.2, λ₁ = 0.9, μ = 0.5, c_1 = 120.0, c_2 = 80.0,
    ν_1 = 0.7, ν_2 = 1.3, A_1 = 0.5, B_2 = 0.7, C_1 = 0.6, w_1 = 0.3, w_2 = 0.6, π¹_1_2 = 0.4, π²_1_2 = -0.3), values(kw)))

# `D` sites (lon, lat) in a 300 km box about 45° N, and their distances
function mv_sites(rng, D)
    coords = [(2.0 + 3.8rand(rng), 44.0 + 2.7rand(rng)) for _ in 1:D]
    return coords, SWGC._distances(coords, SWGC.Haversine())
end

# a field of `p` variables at `D` sites over `N` days, censored below thresholds that vary by row and day: the variables
# `censored` (all when `finite`) have finite thresholds, the others `-Inf`
function mv_data(rng, p, D, N; censored=1:1, finite=false)
    c = finite ? 0.3 .* randn(rng, p * D, N) .- 0.2 : fill(-Inf, p * D, N)
    for v in censored, s in 1:D
        c[(v-1)*D+s, :] .= 0.3 .* randn(rng, N) .- 0.2
    end
    Z = randn(rng, p * D, N)
    return ifelse.(Z .< c, NaN, Z), c
end

# the pairwise loglikelihood as a sum over every pair of items: the distinct items of a day, and every item of a day with
# every item of a later day at most `maxlag` days after, by the structure of the later day
function brute_force(models, X, c, h, maxlag; kernel=ST.pair_loglikelihood_censored, group=nothing, keep=nothing,
    bivariate_cdf=:tsay_ke)
    D, p, N = size(h, 1), ST.nvariables(first(models)), size(X, 2)
    model(n) = group === nothing ? only(models) : models[group[n]]
    kept(n₁, n₂) = keep === nothing || (keep isa AbstractVector ? keep[n₁] && keep[n₂] : keep(n₁, n₂))
    site(a) = mod1(a, D)
    variable(a) = cld(a, D)
    ρ(m, a, b, u) = ST.covariance(m, h[site(a), site(b)], u, variable(a), variable(b))
    ℓ = 0.0
    for n₁ in 1:N
        if kept(n₁, n₁)
            for a in 1:p*D, b in a+1:p*D
                ℓ += kernel_at(kernel, X[a, n₁], X[b, n₁], c[a, n₁], c[b, n₁], ρ(model(n₁), a, b, 0); bivariate_cdf)
            end
        end
        for n₂ in n₁+1:min(n₁ + maxlag, N), a in 1:p*D, b in 1:p*D
            kept(n₁, n₂) || continue
            ℓ += kernel_at(kernel, X[a, n₁], X[b, n₂], c[a, n₁], c[b, n₂], ρ(model(n₂), a, b, n₂ - n₁); bivariate_cdf)
        end
    end
    return ℓ
end

# the bits of a grouped likelihood and of its gradient, to compare runs with different numbers of threads
const MV_THREADS_PROBE = """
function mv_threads_probe()
    rng = Xoshiro(42)
    D, N = 4, 60
    h = [40.0 * abs(i - j) + (i == j ? 0.0 : 3.0 * (i + j)) for i in 1:D, j in 1:D]
    c = fill(-Inf, 2D, N)
    c[1:D, :] .= 0.3 .* randn(rng, D, N) .- 0.2
    Z = randn(rng, 2D, N)
    X = ifelse.(Z .< c, NaN, Z)
    θ = merge(ST.default_start(MultivariateGneitingMatern, 2), (c_1 = 120.0, c_2 = 80.0, w_1 = 0.3, π¹_1_2 = 0.4,
        π²_1_2 = -0.3, a₁ = 2.0))
    ℓ(v; bivariate_cdf = :tsay_ke) = (θv = NamedTuple{keys(θ)}(Tuple(v)); ST.pairwise_loglikelihood(
        [MultivariateGneitingMatern(θv), MultivariateGneitingMatern(merge(θv, (w_1 = 0.7,)))], X, c, h; maxlag = 3,
        group = [1 + (n > 25) for n in 1:N], keep = [n != 7 for n in 1:N], nchunks = 7, bivariate_cdf))
    ℓg(v) = ℓ(v; bivariate_cdf = :genz)
    v = collect(values(θ))
    bits(x) = string(reinterpret(UInt64, Float64(x)); base = 16)
    # the pairs drawn by SampledPairs, its k-means from 10 starts
    xy = [(37.0 * i % 300.0, 53.0 * i % 200.0) for i in 1:30]
    hxy = [hypot(p[1] - q[1], p[2] - q[2]) for p in xy, q in xy]
    sampled = ST.site_pairs(SampledPairs(ncenters = 5, npartners = 4), hxy; coords = xy, crs = :projected, rng = Xoshiro(3))
    return join([bits(ℓ(v)); bits.(ForwardDiff.gradient(ℓ, v)); bits(ℓg(v)); bits.(ForwardDiff.gradient(ℓg, v));
        repr(sampled)], ";")
end
"""
include_string(@__MODULE__, MV_THREADS_PROBE)

@testset "pairwise likelihood of a multivariate field" begin
    @testset "the kernel against quadrature" begin
        k = ST.pair_loglikelihood_censored
        ρs = (-0.9999, -0.9, -0.3, 0.0, 0.5, 0.95, 0.9999)
        # both observed: the bivariate normal density
        for ρ in ρs, (z₁, z₂) in ((0.3, -1.2), (2.5, 2.4), (-4.0, 1.0))
            @test kernel_at(k, z₁, z₂, 0.1, -0.4, ρ) ≈ logpdf(MvNormal([0.0, 0.0], [1 ρ; ρ 1]), [z₁, z₂]) rtol = 1e-10
        end
        # one censored below its own threshold: ∫ φ₂(x, z; ρ) dx up to the threshold
        φ₂(x, z, ρ) = exp(-(x^2 + z^2 - 2ρ * x * z) / (2 * (1 - ρ^2))) / (2π * sqrt(1 - ρ^2))
        for ρ in ρs, z in (-2.0, 0.3, 1.5), c₁ in (-5.0, -1.0, 0.4, 3.0, 5.0)
            σ = sqrt(1 - ρ^2)
            lower = min(ρ * z - 12σ, -14.0 + 13 * (σ > 0.5))   # the integrand is below 1e-31 of its peak beyond
            ℓ = kernel_at(k, NaN, z, c₁, 7.0, ρ)
            @test kernel_at(k, z, NaN, 7.0, c₁, ρ) == ℓ
            if c₁ <= lower
                @test exp(ℓ) < 1e-30
            else
                @test exp(ℓ) ≈ simpson(x -> φ₂(x, z, ρ), lower, c₁) rtol = 1e-7
            end
        end
        # both censored: Φ₂, symmetrized Tsay-Ke, within its error
        cs = -5:0.5:5
        worst = 0.0
        for ρ in (-0.9999, -0.999, -0.99, -0.95, -0.9, -0.7, -0.5, -0.3, -0.1, -1e-3, 0.0, 1e-3, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95,
            0.99, 0.999, 0.9999)
            exact = Φ₂_quadrature(cs, ρ)
            approx = [ST._norm_cdf_2d_symmetric(a, b, cdf(Normal(), a), cdf(Normal(), b), erf(a / sqrt(2)), erf(b / sqrt(2)), ρ,
                ST._bivariate_cdf_constants(ρ)) for a in cs, b in cs]
            @test approx == permutedims(approx)
            worst = max(worst, maximum(abs, approx .- exact))
            # the kernel is its log, floored at 1e-10
            @test all(kernel_at(k, NaN, NaN, a, b, ρ) == log(clamp(approx[i, j], 1e-10, 1.0))
                      for (i, a) in enumerate(cs), (j, b) in enumerate(cs))
        end
        @info "symmetrized Tsay-Ke Φ₂: largest error on thresholds -5:0.5:5 and |ρ| ≤ 0.9999" worst
        @test worst < 1e-3
        @test kernel_at(k, NaN, NaN, -5.0, -5.0, -0.9) == log(1e-10)
        # at ρ = 0, Φ₂ is the product of the margins and its derivative in ρ is the density
        for (a, b) in ((0.3, -0.4), (-2.0, 1.5), (5.0, -5.0))
            f(ρ) = ST._norm_cdf_2d_symmetric(a, b, cdf(Normal(), a), cdf(Normal(), b), erf(a / sqrt(2)), erf(b / sqrt(2)), ρ,
                ST._bivariate_cdf_constants(ρ))
            @test f(0.0) == cdf(Normal(), a) * cdf(Normal(), b)
            @test ForwardDiff.derivative(f, 0.0) ≈ exp(-(a^2 + b^2) / 2) / 2π rtol = 1e-14
        end
    end

    @testset "Genz's bivariate normal cdf" begin
        Φ(x) = cdf(Normal(), x)
        genz = ST.norm_cdf_2d_genz
        k = ST.pair_loglikelihood_censored
        # against quadrature on the grid of Tsay-Ke and the bounds of its rules, and on thresholds out to ±8
        worst, worst_rel = 0.0, 0.0
        for ρ in (-0.9999, -0.999, -0.99, -0.95, -0.925, -0.9249, -0.9, -0.75, -0.7, -0.5, -0.3, -0.2999, -0.1, -1e-3, 0.0,
                1e-3, 0.1, 0.2999, 0.3, 0.5, 0.7, 0.7499, 0.75, 0.9, 0.9249, 0.925, 0.95, 0.99, 0.999, 0.9999),
            cs in (-5:0.5:5, -8.0:1.0:8.0)
            exact = Φ₂_quadrature(cs, ρ)
            approx = [genz(a, b, ρ) for a in cs, b in cs]
            @test approx == permutedims(approx)
            worst = max(worst, maximum(abs, approx .- exact))
            worst_rel = max(worst_rel, maximum(abs(approx[i] - exact[i]) / exact[i] for i in eachindex(exact) if exact[i] > 1e-3))
            # the kernel is its log, floored at 1e-10
            @test all(kernel_at(k, NaN, NaN, a, b, ρ; bivariate_cdf = :genz) == log(clamp(approx[i, j], 1e-10, 1.0))
                      for (i, a) in enumerate(cs), (j, b) in enumerate(cs))
        end
        @info "Genz Φ₂: largest error against quadrature on thresholds -8:8 and |ρ| ≤ 0.9999 (absolute, relative where Φ₂ > 1e-3)" worst worst_rel
        @test worst < 1e-13
        # ρ = 0 is the product of the margins, ρ = ±1 the limits; infinite thresholds are the margins
        for a in (-8.0, -2.5, -0.5, 0.0, 0.7, 8.0), b in (-8.0, -1.0, 0.0, 0.5, 3.0, 8.0)
            @test genz(a, b, 0.0) === Φ(a) * Φ(b) === genz(a, b, -0.0)
            @test genz(a, b, 1.0) === Φ(min(a, b))
            @test genz(a, b, -1.0) == (a + b <= 0 ? 0.0 : Φ(min(a, b)) - Φ(-max(a, b)))
            @test genz(a, Inf, 0.6) === Φ(a) === genz(Inf, a, -0.95) && genz(-Inf, b, 0.6) === genz(a, -Inf, -0.95) === 0.0
        end
        @test genz(Inf, Inf, 0.5) === 1.0 && genz(-Inf, Inf, 0.5) === 0.0
        @test all(isnan, (genz(NaN, 0.3, 0.5), genz(NaN, 0.3, 0.95), genz(0.3, NaN, -0.95), genz(0.3, 0.2, NaN), genz(9.0, 12.0, NaN)))
        @test_throws DomainError genz(0.3, 0.2, 1.0 + 1e-12)
        @test_throws DomainError genz(0.3, 0.2, -2.0)
        # far tails: within 1e-16 of the margin or of 0
        for ρ in (-0.9999, -0.5, 0.0, 0.5, 0.9999), x in (-3.0, 0.0, 3.0)
            @test abs(genz(8.0, x, ρ) - Φ(x)) < 1e-15 && genz(-8.0, x, ρ) <= Φ(-8.0) + 1e-16
        end
        # the derivatives: in ρ the density φ₂, in a threshold φ(a) Φ((b - ρa) / √(1 - ρ²)), equal thresholds included
        φ₂(a, b, ρ) = exp(-(a^2 + b^2 - 2ρ * a * b) / (2 * (1 - ρ^2))) / (2π * sqrt(1 - ρ^2))
        ε = 1e-6
        for ρ in (-0.999, -0.95, -0.925, -0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 0.925, 0.95, 0.999),
            (a, b) in ((0.3, -0.4), (-2.0, 1.5), (1.0, 1.0), (1.0, -1.0), (-3.0, -3.0), (5.0, -5.0), (0.0, 0.0))
            @test ForwardDiff.derivative(r -> genz(a, b, r), ρ) ≈ φ₂(a, b, ρ) atol = 1e-13 rtol = 1e-10
            ∂a = ForwardDiff.derivative(x -> genz(x, b, ρ), a)
            ∂b = ForwardDiff.derivative(x -> genz(a, x, ρ), b)
            @test ∂a ≈ pdf(Normal(), a) * Φ((b - ρ * a) / sqrt(1 - ρ^2)) atol = 1e-14 rtol = 1e-12
            @test ∂b ≈ pdf(Normal(), b) * Φ((a - ρ * b) / sqrt(1 - ρ^2)) atol = 1e-14 rtol = 1e-12
            @test ∂a ≈ (genz(a + ε, b, ρ) - genz(a - ε, b, ρ)) / 2ε atol = 1e-9
            @test ∂b ≈ (genz(a, b + ε, ρ) - genz(a, b - ε, ρ)) / 2ε atol = 1e-9
        end
        # no allocation, also with dual numbers
        allocations(a, b, ρ) = (genz(a, b, ρ); @allocated genz(a, b, ρ))
        constants(ρ) = (ST._genz_constants(ρ); @allocated ST._genz_constants(ρ))
        function kernel_allocations(ρ)
            P = ST._genz_constants(ρ)
            f() = k(NaN, NaN, 0.3, -0.2, 0.6, 0.4, 0.2, -0.1, ρ, 0.5, 0.5, 0.0, P) +
                  ST.pair_loglikelihood_both(1.0, NaN, 0.3, -0.2, 0.6, 0.4, 0.2, -0.1, ρ, 0.5, 0.5, 0.0, P)
            f()
            return @allocated f()
        end
        for ρ in (0.1, -0.5, 0.8, 0.95, -0.9999), d in (ρ, ForwardDiff.Dual(ρ, 1.0, 2.0))
            @test allocations(0.3, -0.2, d) == 0 && allocations(ForwardDiff.Dual(0.3, 1.0, 0.0), -0.2, d) == 0
            @test constants(d) == 0 && kernel_allocations(d) == 0
        end
    end

    @testset "the accumulator is the sum over every pair of items" begin
        rng = Xoshiro(11)
        coords, h = mv_sites(rng, 3)
        m₁, m₂ = mv_structure(), mv_structure(c_1 = 300.0, w_2 = 0.1, π¹_1_2 = -0.5, β = 1.0)
        X, c = mv_data(rng, 2, 3, 12)
        everywhere = AllPairs(maxdist = 1)
        ℓ(model; kw...) = ST.pairwise_loglikelihood(model, X, c, h; pairs = everywhere, kw...)
        @test any(isnan, X) && any(i -> isnan(X[i]) && isnan(X[i+1]), 1:length(X)-1)
        @test ℓ(m₁; maxlag = 3) ≈ brute_force([m₁], X, c, h, 3) rtol = 1e-12
        @test ℓ(m₁; maxlag = 0) ≈ brute_force([m₁], X, c, h, 0) rtol = 1e-12
        @test ℓ(m₁; maxlag = 20) ≈ brute_force([m₁], X, c, h, 20) rtol = 1e-12
        keep = [n ∉ (2, 7, 8) for n in 1:12]
        @test ℓ(m₁; maxlag = 3, keep) ≈ brute_force([m₁], X, c, h, 3; keep) rtol = 1e-12
        far(n₁, n₂) = n₂ - n₁ != 1 && n₁ != 4
        @test ℓ(m₁; maxlag = 3, keep = far) ≈ brute_force([m₁], X, c, h, 3; keep = far) rtol = 1e-12
        group = [n <= 5 ? 1 : 2 for n in 1:12]
        @test ℓ([m₁, m₂]; maxlag = 3, group) ≈ brute_force([m₁, m₂], X, c, h, 3; group) rtol = 1e-12
        group = [isodd(n) ? 2 : 1 for n in 1:12]
        @test ℓ([m₁, m₂]; maxlag = 2, group, keep) ≈ brute_force([m₁, m₂], X, c, h, 2; group, keep) rtol = 1e-12
        @test ℓ([m₁, m₁]; maxlag = 3, group) == ℓ(m₁; maxlag = 3)
        @test ℓ(m₁; maxlag = 3, keep = trues(12)) == ℓ(m₁; maxlag = 3) == ℓ(m₁; maxlag = 3, keep = (_, _) -> true)
        @test ℓ(m₁; maxlag = 3, keep = falses(12)) == 0.0
        # given the occurrence, the kernel of ConditionalField
        Xo, co = mv_data(rng, 2, 3, 12; censored = 1:2, finite = true)
        @test ST.pairwise_loglikelihood([m₁, m₂], Xo, co, h; pairs = everywhere, maxlag = 2, group, given = :occurrence) ≈
              brute_force([m₁, m₂], Xo, co, h, 2; group, kernel = ST.pair_loglikelihood_both) rtol = 1e-12
        # the item pairs of the design
        items = ST.item_pairs(everywhere, h, 2)
        @test ℓ(m₁; maxlag = 3) == ST.pairwise_loglikelihood(m₁, X, c, h; pairs = items, maxlag = 3)
        # no days
        @test ℓ(m₁; maxlag = 3) isa Float64 &&
              ST.pairwise_loglikelihood(m₁, X[:, 1:0], c[:, 1:0], h) === 0.0
        # chunks: the same sum in another order
        @test all(isapprox(ℓ(m₁; maxlag = 3, nchunks), ℓ(m₁; maxlag = 3); rtol = 1e-13) for nchunks in (1, 2, 5, 12, 100))
        # Genz's Φ₂, unconditional and given the occurrence; :tsay_ke is the default
        @test ℓ(m₁; maxlag = 3, bivariate_cdf = :genz) ≈ brute_force([m₁], X, c, h, 3; bivariate_cdf = :genz) rtol = 1e-12
        @test ℓ([m₁, m₂]; maxlag = 2, group, keep, bivariate_cdf = :genz) ≈
              brute_force([m₁, m₂], X, c, h, 2; group, keep, bivariate_cdf = :genz) rtol = 1e-12
        @test ST.pairwise_loglikelihood([m₁, m₂], Xo, co, h; pairs = everywhere, maxlag = 2, group, given = :occurrence,
                  bivariate_cdf = :genz) ≈
              brute_force([m₁, m₂], Xo, co, h, 2; group, kernel = ST.pair_loglikelihood_both, bivariate_cdf = :genz) rtol = 1e-12
        @test ℓ(m₁; maxlag = 3, bivariate_cdf = :tsay_ke) === ℓ(m₁; maxlag = 3)
        @test ℓ(m₁; maxlag = 3, bivariate_cdf = :genz) != ℓ(m₁; maxlag = 3) &&
              isapprox(ℓ(m₁; maxlag = 3, bivariate_cdf = :genz), ℓ(m₁; maxlag = 3); rtol = 1e-2)
        @test all(isapprox(ℓ(m₁; maxlag = 3, nchunks, bivariate_cdf = :genz), ℓ(m₁; maxlag = 3, bivariate_cdf = :genz);
            rtol = 1e-13) for nchunks in (1, 5, 100))
    end

    @testset "one variable is the codepaper's likelihood" begin
        cp = codepaper_field()
        X = fixarray(readfix("latent.json")["X_jit"])
        threshold = quantile.(Normal(), cp.pdry)
        g = GneitingMatern(1.0, Float64.(readfix("covariance.json")["points"]["interior1"])...)
        m = MultivariateGneitingMatern(merge(ST.default_start(MultivariateGneitingMatern, 1), (c_1 = g.c, a₁ = g.a, d₁ = g.a,
            α₁ = g.α, ε₁ = g.α, β = g.β, δ = g.δ, ν_1 = g.ν, A_1 = 0.0, B_1 = 0.0, C_1 = 0.0, w_1 = 0.0)))
        @test ST.pairwise_loglikelihood(m, X, threshold, cp.h; given = :occurrence) ≈
              ST.pairwise_loglikelihood(g, X, threshold, cp.h) rtol = 1e-12
        @test ST.pairwise_loglikelihood(m, X, threshold, cp.h; given = :occurrence, maxlag = 4, pairs = AllPairs(maxdist = 0.3)) ≈
              ST.pairwise_loglikelihood(g, X, threshold, cp.h; maxlag = 4, maxdist = 0.3maximum(cp.h)) rtol = 1e-12
        # with Genz's Φ₂; :tsay_ke is the codepaper's, bit for bit
        ℓg = ST.pairwise_loglikelihood(g, X, threshold, cp.h; bivariate_cdf = :genz)
        @test ST.pairwise_loglikelihood(m, X, threshold, cp.h; given = :occurrence, bivariate_cdf = :genz) ≈ ℓg rtol = 1e-12
        @test ST.pairwise_loglikelihood(g, X, threshold, cp.h; bivariate_cdf = :tsay_ke) === ST.pairwise_loglikelihood(g, X, threshold, cp.h)
        @test ℓg != ST.pairwise_loglikelihood(g, X, threshold, cp.h) &&
              isapprox(ℓg, ST.pairwise_loglikelihood(g, X, threshold, cp.h); rtol = 1e-2)
        # the covariance fit: with Genz's Φ₂ it maximizes that likelihood, with :tsay_ke it is the codepaper's
        days = 1:150
        fit(; kw...) = ST.fit_covariance(X[:, days], threshold[:, days], cp.h, [280.0, 2 / 3, 0.9, 0.5, 0.1, 0.5];
            lower = nothing, upper = nothing, maxiters = 3, solver = LBFGS(), return_info = true, kw...)
        mg, info = fit(bivariate_cdf = :genz)
        @test info.loglik ≈ ST.pairwise_loglikelihood(mg, X[:, days], clamp.(threshold[:, days], -6, 6), cp.h;
            bivariate_cdf = :genz) rtol = 1e-12
        tsay = fit()
        @test fit(bivariate_cdf = :tsay_ke) === tsay && tsay[1] != mg
    end

    @testset "derivatives" begin
        rng = Xoshiro(12)
        coords, h = mv_sites(rng, 3)
        X, c = mv_data(rng, 2, 3, 10)
        θ = SWGC.params(mv_structure())
        v = collect(values(θ))
        model(v) = MultivariateGneitingMatern(NamedTuple{keys(θ)}(Tuple(v)))
        for f in (v -> ST.pairwise_loglikelihood(model(v), X, c, h; pairs = AllPairs(maxdist = 1), maxlag = 2,
                keep = [n != 3 for n in 1:10]),
            v -> ST.pairwise_loglikelihood([model(v), MultivariateGneitingMatern(merge(SWGC.params(model(v)), (w_1 = 0.7,)))],
                X, c, h; maxlag = 2, group = [1 + (n > 4) for n in 1:10]))
            gradient = ForwardDiff.gradient(f, v)
            step = 1e-6 .* max.(1.0, abs.(v))
            fd = [(f(v .+ step[k] .* (eachindex(v) .== k)) - f(v .- step[k] .* (eachindex(v) .== k))) / 2step[k]
                  for k in eachindex(v)]
            @test all(isfinite, gradient) && count(!iszero, gradient) > length(v) ÷ 2
            @test all(abs.(gradient .- fd) .<= 1e-4 .* (abs.(fd) .+ 1))
        end
    end

    @testset "the same bits for any number of threads" begin
        script = """
        using StochasticWeatherGeneratorsSpaceTime, Random
        import ForwardDiff
        import StochasticWeatherGeneratorsSpaceTime as ST
        $MV_THREADS_PROBE
        print(mv_threads_probe())
        """
        n = Threads.nthreads() == 1 ? 2 : 1
        @test readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $n -e $script`) == mv_threads_probe()
        @test mv_threads_probe() == mv_threads_probe()
    end

    @testset "arguments" begin
        rng = Xoshiro(13)
        coords, h = mv_sites(rng, 3)
        X, c = mv_data(rng, 2, 3, 6)
        m = mv_structure()
        ℓ(model = m; X = X, c = c, h = h, kw...) = ST.pairwise_loglikelihood(model, X, c, h; kw...)
        message(f) = try f(); "" catch e e isa ArgumentError ? e.msg : rethrow() end
        @test occursin("rows", message(() -> ℓ(X = X[1:5, :], c = c[1:5, :])))
        @test occursin("threshold", message(() -> ℓ(c = c[:, 1:5])))
        @test occursin("square", message(() -> ℓ(h = h[:, 1:2])))
        @test occursin("needs `group`", message(() -> ℓ([m, m])))
        @test occursin("needs a vector of structures", message(() -> ℓ(group = ones(Int, 6))))
        @test occursin("index the 2 structures", message(() -> ℓ([m, m]; group = [1, 2, 3, 1, 1, 1])))
        @test occursin("needs `group`", message(() -> ℓ([m, m]; group = [1, 2])))
        @test occursin("same number of variables", message(() -> ℓ([m, MultivariateGneitingMatern(
            ST.default_start(MultivariateGneitingMatern, 1))]; group = ones(Int, 6))))
        @test occursin("at least one", message(() -> ℓ(MultivariateGneitingMatern[]; group = Int[])))
        @test occursin("keep must be 6 Bool", message(() -> ℓ(keep = trues(5))))
        @test occursin("keep must be 6 Bool", message(() -> ℓ(keep = ones(Int, 6))))
        @test occursin("function of two days", message(() -> ℓ(keep = 3)))
        @test occursin("function of two days", message(() -> ℓ(keep = n -> true)))
        bad = copy(c)
        bad[1, 1], bad[2, 1] = -Inf, NaN
        X1 = copy(X)
        X1[1, 1] = NaN
        @test occursin("finite threshold", message(() -> ℓ(X = X1, c = bad)))
        @test occursin("finite thresholds", message(() -> ℓ(given = :occurrence)))
        @test occursin("given must be", message(() -> ℓ(given = :dry)))
        @test occursin("bivariate_cdf must be :tsay_ke or :genz", message(() -> ℓ(bivariate_cdf = :exact)))
        @test occursin("bivariate_cdf must be", message(() -> ℓ(bivariate_cdf = nothing)))
        g = GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6)
        @test occursin("bivariate_cdf must be", message(() -> ST.pairwise_loglikelihood(g, X[1:3, :], c[1:3, :], h;
            bivariate_cdf = "genz")))
        @test occursin("bivariate_cdf must be", message(() -> ST.fit_covariance(X[1:3, :], c[1:3, :], h, nothing;
            lower = nothing, upper = nothing, maxiters = 1, solver = LBFGS(), bivariate_cdf = :exact)))
        @test occursin("maxlag", message(() -> ℓ(maxlag = -1))) && occursin("nchunks", message(() -> ℓ(nchunks = 0)))
        @test occursin("outside the 6 items", message(() -> ℓ(pairs = ([(1, 7, 0.0, 1, 2)], Tuple{Int,Int,Float64,Int,Int}[]))))
        @test occursin("outside the 6 items", message(() -> ℓ(pairs = (Tuple{Int,Int,Float64,Int,Int}[], [(1, 2, 0.0, 1, 3)]))))
        @test_throws MethodError ℓ(GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6); given = :none)
    end

    @testset "pair designs" begin
        rng = Xoshiro(14)
        coords, h = mv_sites(rng, 9)
        # all the pairs of the codepaper
        @test ST.site_pairs(AllPairs(), h) == ST._near_pairs(h, 2maximum(h) / 3)
        @test ST.site_pairs(AllPairs(maxdist = 0.25), h) == ST._near_pairs(h, 0.25maximum(h))
        @test ST.site_pairs(SampledPairs(ncenters = 9, npartners = 8), h) == ST.site_pairs(AllPairs(maxdist = 1), h)
        @test ST.site_pairs(SampledPairs(ncenters = 20, npartners = 30), h) == ST.site_pairs(AllPairs(maxdist = 1), h)
        # sampled: the same pairs from the same generator
        design = SampledPairs(ncenters = 3, npartners = 2)
        pairs_u0, pairs_u = ST.site_pairs(design, h; coords, rng = Xoshiro(5))
        @test (pairs_u0, pairs_u) == ST.site_pairs(design, h; coords, rng = Xoshiro(5))
        @test issorted(pairs_u0) && allunique(pairs_u0) && all(((s, t, d),) -> s < t && d == h[s, t], pairs_u0)
        centers = ST._kmeans_centers(Xoshiro(5), ST._planar(coords, :lonlat), 3; nstart = design.nstart)
        @test length(centers) == 3 && allunique(centers) && design.nstart == 10
        @test all(count(((s, t, _),) -> s == x || t == x, pairs_u0) >= 2 for x in centers)
        sites = sort!(unique!([centers; first.(pairs_u0); getindex.(pairs_u0, 2)]))
        @test pairs_u == sort!([pairs_u0; [(t, s, d) for (s, t, d) in pairs_u0]; [(s, s, 0.0) for s in sites]])
        # more partners than sites: all the others, drawing only the centres
        pairs_u0, _ = ST.site_pairs(SampledPairs(ncenters = 2, npartners = 30), h; coords, rng = Xoshiro(6))
        @test all(x -> count(((s, t, _),) -> s == x || t == x, pairs_u0) == 8,
            ST._kmeans_centers(Xoshiro(6), ST._planar(coords, :lonlat), 2; nstart = 10))
        # one site
        @test ST.site_pairs(SampledPairs(), zeros(1, 1)) == ST.site_pairs(AllPairs(), zeros(1, 1)) ==
              (Tuple{Int,Int,Float64}[], [(1, 1, 0.0)])
        @test ST.item_pairs(SampledPairs(), zeros(1, 1), 2) ==
              ([(1, 2, 0.0, 1, 2)], [(1, 1, 0.0, 1, 1), (1, 2, 0.0, 1, 2), (2, 1, 0.0, 2, 1), (2, 2, 0.0, 2, 2)])
        # the partners are drawn near their centre, with probability ∝ 1 / ((h / scale)² + 1)
        counts = zeros(Int, 3)
        rng = Xoshiro(7)
        for _ in 1:20000
            counts[ST._draw_index(rng, [1.0, 0.0, 3.0])] += 1
        end
        @test counts[2] == 0 && isapprox(counts[3] / 20000, 0.75; atol = 0.01)
        line = [abs(i - j) * 100.0 for i in 1:3, j in 1:3]
        near = count(_ -> only(ST._draw_partners(rng, line, 1, 1, 100.0)) == 2, 1:20000) / 20000
        @test isapprox(near, (1 / 2) / (1 / 2 + 1 / 5); atol = 0.01)
        @test sort(ST._draw_partners(rng, line, 2, 2, 100.0)) == [1, 3]
        @test_throws ArgumentError ST._draw_index(rng, zeros(3))
        # k-means: one centre per cluster, the site nearest its centroid, unless the k-means++ start puts two in one cluster
        # (Xoshiro(3) draws 0.99998 for the third centre), from which Lloyd's algorithm does not move
        xy = [(x + dx, y + dy) for (x, y) in ((0.0, 0.0), (500.0, 0.0), (0.0, 600.0))
              for (dx, dy) in ((0.0, 0.0), (5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (0.0, -5.0))]
        found = [ST._kmeans_centers(Xoshiro(seed), ST._planar(xy, :projected), 3) for seed in 1:50]
        @test count(==([1, 6, 11]), found) >= 48 && found[3] == [2, 11, 14]
        @test ST._kmeans_centers(Xoshiro(1), ST._planar(xy, :projected), 1) == [4]   # (0, 5), the site nearest the mean (500/3, 200)
        hxy = [hypot(p[1] - q[1], p[2] - q[2]) for p in xy, q in xy]
        pairs_u0, _ = ST.site_pairs(SampledPairs(ncenters = 3, npartners = 4, scale = 10.0), hxy; coords = xy,
            crs = :projected, rng = Xoshiro(8))
        @test Set(pairs_u0) ⊇ Set((s, t, hxy[s, t]) for s in (1, 6, 11) for t in s+1:s+4)
        # `nstart` starts, the one with the smallest within-cluster sum of squares kept: 10 find the three clusters from every
        # generator, Xoshiro(3) included, and one is the single start above
        Pxy = ST._planar(xy, :projected)
        @test all(seed -> ST._kmeans_centers(Xoshiro(seed), Pxy, 3; nstart = 10) == [1, 6, 11], 1:50)
        @test [ST._kmeans_centers(Xoshiro(seed), Pxy, 3; nstart = 1) for seed in 1:50] == found
        @test ST._kmeans_centers(Xoshiro(3), Pxy, 3; nstart = 2) == [1, 6, 11]   # the second start draws the three clusters
        # the starts are drawn in turn from the generator, before the partners: the centres pair with all the others
        centres(design, seed) = (pairs_u0 = first(ST.site_pairs(design, hxy; coords = xy, crs = :projected, rng = Xoshiro(seed)));
            [x for x in 1:15 if count(((s, t, _),) -> s == x || t == x, pairs_u0) == 14])
        @test centres(SampledPairs(ncenters = 3, npartners = 14), 3) == [1, 6, 11]
        @test centres(SampledPairs(ncenters = 3, npartners = 14, nstart = 1), 3) == [2, 11, 14]
        rng = Xoshiro(3)
        @test ST._kmeans_centers(rng, Pxy, 3; nstart = 10) == [1, 6, 11] && rand(rng) != rand(Xoshiro(3))
        # k-means with more centres than clusters, and of identical sites
        @test length(ST._kmeans_centers(Xoshiro(4), Pxy, 15; nstart = 3)) == 15
        @test ST._kmeans_centers(Xoshiro(4), zeros(2, 5), 2; nstart = 4) == [1]
        # the equirectangular projection keeps the distances of a 300 km box to within 3%
        P = ST._planar(coords, :lonlat)
        @test all(isapprox(hypot(P[1, i] - P[1, j], P[2, i] - P[2, j]), h[i, j]; rtol = 3e-2) for i in 1:9, j in 1:9 if i != j)
        # errors
        @test_throws ArgumentError ST.site_pairs(design, h; coords)
        @test_throws ArgumentError ST.site_pairs(SampledPairs(ncenters = 9, npartners = 2), h)
        @test_throws ArgumentError ST.site_pairs(design, h; rng = Xoshiro(1))
        @test_throws ArgumentError ST.site_pairs(design, h; coords = coords[1:8], rng = Xoshiro(1))
        @test_throws ArgumentError ST.site_pairs(design, h; coords, crs = :utm, rng = Xoshiro(1))
        @test_throws ArgumentError ST.site_pairs(design, h; coords = [(NaN, 45.0); coords[2:end]], rng = Xoshiro(1))
        @test_throws ArgumentError ST.site_pairs(design, h[:, 1:3]; coords, rng = Xoshiro(1))
        for bad in ((ncenters = 0,), (npartners = 0,), (ncenters = 2.0,), (scale = 0.0,), (scale = -1.0,), (scale = Inf,),
            (nstart = 0,), (nstart = -1,), (nstart = 2.0,), (nstart = true,), (nstart = nothing,))
            @test_throws ArgumentError SampledPairs(; bad...)
        end
        for bad in (0, -0.5, Inf, true, 1 // 0)
            @test_throws ArgumentError AllPairs(maxdist = bad)
        end
        @test AllPairs(maxdist = 1).maxdist === 1 // 1 && AllPairs(maxdist = 0.5).maxdist === 0.5
    end

    @testset "item pairs" begin
        rng = Xoshiro(15)
        coords, h = mv_sites(rng, 7)
        D = 7
        for p in 1:3, design in (AllPairs(), AllPairs(maxdist = 0.3), SampledPairs(ncenters = 3, npartners = 2))
            pairs_u0, pairs_u = ST.site_pairs(design, h; coords, rng = Xoshiro(p))
            items_u0, items_u = ST.item_pairs(design, h, p; coords, rng = Xoshiro(p))
            nself = count(((s, t, _),) -> s == t, pairs_u)
            @test length(items_u0) == p^2 * length(pairs_u0) + p * (p - 1) ÷ 2 * nself
            @test length(items_u) == p^2 * length(pairs_u)
            @test allunique(items_u0) && allunique(items_u)
            # the rows of the items and their distances
            @test all(((i, j, d, v, w),) -> cld(i, D) == v && cld(j, D) == w && d == h[mod1(i, D), mod1(j, D)],
                [items_u0; items_u])
            # each unordered pair of distinct items once at lag 0
            @test allunique(minmax(i, j) for (i, j) in items_u0) && all(((i, j),) -> i != j, items_u0)
        end
    end

    @testset "sampled pairs in the likelihood" begin
        rng = Xoshiro(16)
        coords, h = mv_sites(rng, 8)
        X, c = mv_data(rng, 2, 8, 9)
        m = mv_structure()
        design = SampledPairs(ncenters = 3, npartners = 3)
        ℓ = ST.pairwise_loglikelihood(m, X, c, h; pairs = design, coords, rng = Xoshiro(2), maxlag = 2)
        @test ℓ == ST.pairwise_loglikelihood(m, X, c, h; pairs = ST.item_pairs(design, h, 2; coords, rng = Xoshiro(2)),
            maxlag = 2)
        @test ℓ != ST.pairwise_loglikelihood(m, X, c, h; maxlag = 2)
        @test_throws ArgumentError ST.pairwise_loglikelihood(m, X, c, h; pairs = design, coords)
    end

    @testset "printing" begin
        for (d, s) in ((AllPairs(), "AllPairs()"), (AllPairs(maxdist = 1 // 2), "AllPairs(maxdist = 1//2)"),
            (AllPairs(maxdist = 0.4), "AllPairs(maxdist = 0.4)"), (SampledPairs(), "SampledPairs()"),
            (SampledPairs(ncenters = 4, scale = 50), "SampledPairs(ncenters = 4, scale = 50.0)"),
            (SampledPairs(nstart = 1), "SampledPairs(nstart = 1)"), (SampledPairs(nstart = 10), "SampledPairs()"))
            @test repr(d) == s && eval(Meta.parse(s)) == d
        end
        @test AllPairs(maxdist = 1 // 2) != AllPairs(maxdist = 0.5)
    end
end
