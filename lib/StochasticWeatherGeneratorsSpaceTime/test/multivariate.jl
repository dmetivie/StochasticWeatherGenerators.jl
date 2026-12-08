# The multivariate Gneiting-Matérn covariance: unit variances, symmetry, positive definiteness in (variable, site, lag), the
# codepaper's GneitingMatern as its one-variable case, the C-vine correlation matrices and the named parameters.

# `D` sites in a 300 km box, with their Euclidean distances
function box_distances(rng, D)
    xy = 300 .* rand(rng, 2, D)
    return [hypot(xy[1, i] - xy[1, j], xy[2, i] - xy[2, j]) for i in 1:D, j in 1:D]
end

# a structure of `p` variables with random parameters inside the space; `edge` puts the exponents at 1, A, B, C at 0.95 and the
# partial correlations at ±0.99
function random_structure(rng, p; edge=false, w=nothing)
    θ = Dict(pairs(ST.default_start(MultivariateGneitingMatern, p)))
    for n in (:a₁, :a₂, :d₁, :d₂, :g₁, :g₂)
        θ[n] = 0.3 + 20rand(rng)
    end
    for n in (:α₁, :α₂, :ε₁, :ε₂, :λ₁, :λ₂)
        θ[n] = edge ? 1.0 : 0.05 + 0.95rand(rng)
    end
    for n in (:β, :δ, :μ)
        θ[n] = edge ? rand(rng, (1.0, 0.05, 0.5)) : 0.05 + 0.95rand(rng)
    end
    for i in 1:p
        θ[Symbol("c_", i)] = 20 + 400rand(rng)
        θ[Symbol("ν_", i)] = 0.2 + 2.3rand(rng)
        for n in ("A_", "B_", "C_")
            θ[Symbol(n, i)] = edge ? 0.95 : 0.9rand(rng)
        end
        θ[Symbol("w_", i)] = w === nothing ? rand(rng) : w
    end
    for k in 1:p, j in k+1:p, r in ("π¹", "π²")
        θ[Symbol(r, "_", k, "_", j)] = edge ? rand(rng, (-0.99, 0.99)) : 1.8rand(rng) - 0.9
    end
    names = keys(ST.default_start(MultivariateGneitingMatern, p))
    return MultivariateGneitingMatern(NamedTuple{names}(Tuple(θ[n] for n in names)))
end

# the covariance of the field on lags+1 consecutive days, (variable × site × day)
block_toeplitz(Cs) = (L = length(Cs) - 1; reduce(vcat, [reduce(hcat, [Cs[abs(k - l)+1] for l in 0:L]) for k in 0:L]))

@testset "multivariate Gneiting-Matérn" begin
    @testset "names, starts and bounds" begin
        for p in 1:4
            start, bounds = ST.default_start(MultivariateGneitingMatern, p), ST.default_bounds(MultivariateGneitingMatern, p)
            @test keys(start) == keys(bounds) && length(start) == 15 + 6p + p * (p - 1)
            @test all(lo < start[n] < hi || (n in (:α₁, :α₂, :ε₁, :ε₂, :λ₁, :λ₂, :β, :δ, :μ) && start[n] == hi)
                      for (n, (lo, hi)) in pairs(bounds))
            m = MultivariateGneitingMatern(start)
            @test ST.nvariables(m) == p && m.R¹ == m.R² == Matrix(1.0I, p, p) && ST._check_structure(m) === m
            @test SWGC.params(m) == start
        end
        @test keys(ST.default_start(MultivariateGneitingMatern, 3))[16:end] == (:c_1, :c_2, :c_3, :ν_1, :ν_2, :ν_3, :A_1, :A_2,
            :A_3, :B_1, :B_2, :B_3, :C_1, :C_2, :C_3, :w_1, :w_2, :w_3, :π¹_1_2, :π¹_1_3, :π¹_2_3, :π²_1_2, :π²_1_3, :π²_2_3)
        @test ST.default_bounds(MultivariateGneitingMatern, 2).c_1 == (0.0, Inf) && ST.default_bounds(MultivariateGneitingMatern, 2).w_2 == (0.0, 1.0)
        @test ST.default_bounds(MultivariateGneitingMatern, 2).π²_1_2 == (-1.0, 1.0)
        # the codepaper's for GneitingMatern
        @test ST.default_start(GneitingMatern) == (c = 280.0, a = 2 / 3, α = 1.0, β = 0.5, δ = 0.1, ν = 0.5)
        @test ST.default_bounds(GneitingMatern).c == (200.0, 1000.0) && ST.default_bounds(GneitingMatern).ν == (0.1, 10.0)
        @test_throws ArgumentError ST.default_start(MultivariateGneitingMatern, 0)
        # the named parameters, back and forth; the integer values are floats
        rng = Xoshiro(1)
        for p in 1:3
            m = random_structure(rng, p)
            m2 = MultivariateGneitingMatern(SWGC.params(m))
            @test all(getfield(m2, f) ≈ getfield(m, f) for f in fieldnames(MultivariateGneitingMatern))
        end
        θ = merge(ST.default_start(MultivariateGneitingMatern, 2), (c_1 = 100, a₁ = 2))
        @test MultivariateGneitingMatern(θ) isa MultivariateGneitingMatern{Float64} && MultivariateGneitingMatern(θ).c == [100.0, 1.0]
        # wrong names
        start = ST.default_start(MultivariateGneitingMatern, 2)
        for bad in (Base.structdiff(start, NamedTuple{(:μ,)}), merge(start, (x = 1.0,)), merge(start, (c_3 = 1.0,)),
            Base.structdiff(start, NamedTuple{(:π²_1_2,)}), (a₁ = 1.0,))
            @test_throws ArgumentError MultivariateGneitingMatern(bad)
        end
        # the shapes of the positional constructor
        args(; c = [1.0, 2.0], R = Matrix(1.0I, 2, 2)) = (fill(0.5, 15)..., c, [1.0, 1.0], zeros(2), zeros(2), zeros(2), zeros(2), R, R)
        @test MultivariateGneitingMatern(args()...) isa MultivariateGneitingMatern{Float64}
        @test_throws ArgumentError MultivariateGneitingMatern(args(c = [1.0])...)
        @test_throws ArgumentError MultivariateGneitingMatern(args(R = Matrix(1.0I, 3, 3))...)
        @test_throws ArgumentError MultivariateGneitingMatern(args(c = Float64[], R = zeros(0, 0))...)
    end

    @testset "the parameter space of a given structure" begin
        m = random_structure(Xoshiro(2), 2)
        @test ST._check_structure(m) === m
        outside(f, v) = (x = deepcopy(m); getfield(x, f) isa Vector ? (getfield(x, f)[2] = v) : nothing; x)
        for (f, v) in ((:A, 1.0), (:B, -0.1), (:C, 1.0), (:w, 1.2), (:w, -0.1), (:c, 0.0), (:ν, -1.0), (:c, Inf), (:A, NaN))
            @test_throws ArgumentError ST._check_structure(outside(f, v))
        end
        θ = SWGC.params(m)
        for (n, v) in ((:α₁, 0.0), (:β, 1.1), (:a₂, 0.0), (:μ, NaN), (:g₁, Inf))
            @test_throws ArgumentError ST._check_structure(MultivariateGneitingMatern(merge(θ, NamedTuple{(n,)}((v,)))))
        end
        @test ST._check_structure(MultivariateGneitingMatern(merge(θ, (A_1 = 0.0, w_1 = 0.0, w_2 = 1.0, α₂ = 1.0)))) isa MultivariateGneitingMatern
        bad = deepcopy(m)
        bad.R¹ .= [1.0 1.5; 1.5 1.0]
        @test_throws ArgumentError ST._check_structure(bad)
    end

    @testset "C-vine correlation matrices" begin
        for p in 1:4, π in (zeros(p * (p - 1) ÷ 2), fill(0.9999, p * (p - 1) ÷ 2), fill(-0.9999, p * (p - 1) ÷ 2),
            fill(1.0, p * (p - 1) ÷ 2), fill(-1.0, p * (p - 1) ÷ 2), [isodd(k) ? 1.0 : -0.99 for k in 1:p*(p-1)÷2],
            2rand(Xoshiro(p), p * (p - 1) ÷ 2) .- 1)
            R = ST._cvine_correlation(π, p)
            @test size(R) == (p, p) && issymmetric(R) && all(==(1), diag(R)) && all(x -> -1 <= x <= 1, R)
            @test eigmin(Symmetric(R)) > -1e-12
        end
        # the first row is the correlations with the first variable, and the partial correlations come back
        π = [0.3, -0.6, 0.8, 0.2, -0.45, 0.7]
        R = ST._cvine_correlation(π, 4)
        @test R[1, 2:4] == π[1:3]
        @test ST._cvine_partial_correlations(R) ≈ π rtol = 1e-12
        # a variable that the previous ones determine has partial correlations 0 after that point
        @test ST._cvine_partial_correlations(ST._cvine_correlation([1.0, 0.5, 0.3], 3)) ≈ [1.0, 0.5, 0.0] atol = 1e-12
        @test_throws ArgumentError ST._cvine_correlation([0.1, 0.2], 3)
    end

    @testset "unit variances, symmetry and the lag covariances" begin
        rng = Xoshiro(3)
        for p in 1:3
            m = random_structure(rng, p)
            h = box_distances(rng, 7)
            @test all(isapprox(ST.covariance(m, 0.0, 0, i, i), 1; atol=4eps()) for i in 1:p)
            for u in (0, 1, 3), i in 1:p, j in 1:p
                @test ST.covariance(m, h, u, i, j) == ST.covariance(m, h, u, j, i)
                @test ST.covariance(m, h, -u, i, j) == ST.covariance(m, h, u, i, j)
                @test ST.covariance(m, h[2, 5], u, i, j) == ST.covariance(m, h, u, i, j)[2, 5]
            end
            Cs = ST.lag_covariances(m, h, 3)
            @test length(Cs) == 4 && all(C -> size(C) == (7p, 7p) && issymmetric(C), Cs)
            # variable-major: the block (i, j) is the covariance of variable i at the sites with variable j
            @test all(Cs[u+1][(i-1)*7+1:i*7, (j-1)*7+1:j*7] == ST.covariance(m, h, u, i, j) for u in 0:3, i in 1:p, j in 1:p)
            @test all(isapprox.(diag(Cs[1]), 1; atol=4eps()))
            # a variable keeps a correlation of at most 1 with itself across lags and sites
            @test all(abs.(reduce(vcat, Cs)) .<= 1 + 1e-12)
        end
        @test_throws BoundsError ST.covariance(random_structure(rng, 2), 0.0, 0, 1, 3)
    end

    @testset "positive definite in (variable, site, lag)" begin
        rng = Xoshiro(4)
        worst = Inf
        for trial in 1:60, p in 1:3
            D = rand(rng, 6:10)
            h = box_distances(rng, D)
            edge = trial % 3 == 0
            m = random_structure(rng, p; edge, w=edge ? rand(rng, (0.0, 0.5, 0.99)) : nothing)
            worst = min(worst, eigmin(Symmetric(block_toeplitz(ST.lag_covariances(m, h, 3)))))
        end
        @info "multivariate Gneiting-Matérn: smallest eigenvalue of the (variable × site × lag) covariances" worst
        @test worst >= -1e-10
    end

    @testset "one variable is the codepaper's GneitingMatern" begin
        rng = Xoshiro(5)
        h = box_distances(rng, 8)
        for _ in 1:5
            c, a, α, β, δ, ν = 30 + 300rand(rng), 0.2 + 5rand(rng), 0.1 + 0.9rand(rng), 0.1 + 0.9rand(rng), 0.1 + 0.9rand(rng),
            0.2 + 2rand(rng)
            g = GneitingMatern(1.0, c, a, α, β, δ, ν)
            θ = merge(ST.default_start(MultivariateGneitingMatern, 1), (c_1 = c, a₁ = a, d₁ = a, α₁ = α, ε₁ = α, β = β, δ = δ,
                ν_1 = ν, A_1 = 0.0, B_1 = 0.0, C_1 = 0.0, w_1 = 0.0, a₂ = 3.0, g₁ = 0.7))
            m = MultivariateGneitingMatern(θ)
            @test all(isapprox(ST.covariance(m, h, u, 1, 1), ST.covariance(g, h, u); rtol=1e-12) for u in 0:5)
            @test all(isapprox(C, ST.covariance(g, h, u - 1); rtol=1e-12) for (u, C) in enumerate(ST.lag_covariances(m, h, 5)))
        end
        # the generic access of a GneitingMatern
        g = GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6)
        @test ST.nvariables(g) == 1 && ST.covariance(g, h, 2, 1, 1) == ST.covariance(g, h, 2)
        @test_throws ArgumentError ST.covariance(g, h, 2, 1, 2)
        @test ST.lag_covariances(g, h, 3) == [ST.covariance(g, h, u) for u in 0:3]
    end

    @testset "regressions from the lag covariances" begin
        rng = Xoshiro(6)
        g = GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6)
        h = box_distances(rng, 5)
        @test ST._regressions(ST.lag_covariances(g, h, 4)) == ST._regressions(g, h, 4)
        @test ST._regressions(Matrix{Float64}[]) == Tuple{Matrix{Float64},Matrix{Float64}}[]
        m = random_structure(rng, 2)
        Cs = ST.lag_covariances(m, h, 2)
        reg = ST._regressions(Cs)
        n = 10
        joint = block_toeplitz(Cs)
        @test reg[1][2] == Matrix(Symmetric(Cs[1])) && size(reg[1][1]) == (n, 0)
        for k in 1:2
            W, Σ = reg[k+1]
            Σpp, Σ0p = joint[n+1:n*(k+1), n+1:n*(k+1)], joint[1:n, n+1:n*(k+1)]
            @test W ≈ Σ0p / Σpp rtol = 1e-8
            @test Σ ≈ joint[1:n, 1:n] - Σ0p / Σpp * Σ0p' rtol = 1e-8 atol = 1e-12
        end
        # the two-sided regression of the Gibbs sweeps, on the same lag covariances
        W, Σ = ST._two_sided_regression(Cs, 1, 1)   # the day before and the day after, two days apart
        @test W ≈ [Cs[2] Cs[2]] / [Cs[1] Cs[3]; Cs[3] Cs[1]] rtol = 1e-8
        @test size(Σ) == (n, n) && isposdef(Symmetric(Σ)) && ST._two_sided_regression(Cs, 0, 0)[2] == reg[1][2]
    end

    @testset "equality, printing and persistence" begin
        m = random_structure(Xoshiro(7), 2)
        @test m == deepcopy(m) && hash(m) == hash(deepcopy(m)) && m != random_structure(Xoshiro(8), 2)
        @test eval(Meta.parse(repr(m))) == m
        text = sprint(show, MIME("text/plain"), m)
        @test startswith(text, "MultivariateGneitingMatern of 2 variables") && occursin("R¹ = ", text) && occursin("c = [", text)
        @test SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(m)))) == m
        @test Blocks.decode_field(Blocks.encode_field(MultivariateGneitingMatern)) === MultivariateGneitingMatern
    end
end
