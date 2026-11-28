@testset "norm_cdf_2d_vfast" begin
    xs = range(-4, 4; length = 21)
    ρs = range(-0.9, 0.9; length = 9)
    Φ = x -> cdf(Normal(), x)

    @testset "bitwise equal to SPSM's" begin
        @test count(Iterators.product(xs, xs, ρs)) do (x₁, x₂, ρ)
            ST.norm_cdf_2d_vfast(x₁, x₂, ρ) !== SPSM.norm_cdf_2d_vfast(x₁, x₂, ρ)
        end == 0
        # the edges of the domain: ρ = 0, ρ at the clamp of the pair likelihood, far tails
        edge = Iterators.product([-6.0, -1e-9, 0.0, 1e-9, 6.0], [-6.0, 0.0, 6.0], [0.0, 1e-300, 0.9999, -0.9999, 1e-12])
        @test count(edge) do (x₁, x₂, ρ)
            ST.norm_cdf_2d_vfast(x₁, x₂, ρ) !== SPSM.norm_cdf_2d_vfast(x₁, x₂, ρ)
        end == 0
    end

    @testset "approximates the bivariate normal cdf" begin
        # Φ₂(x₁, x₂; ρ) = ∫_{-∞}^{x₁} φ(u) Φ((x₂ - ρu) / √(1 - ρ²)) du, by Simpson's rule
        function quad(x₁, x₂, ρ; n = 4000)
            lo = -10.0
            f(u) = pdf(Normal(), u) * Φ((x₂ - ρ * u) / sqrt(1 - ρ^2))
            h = (x₁ - lo) / n
            return h / 3 * (f(lo) + f(x₁) + 4 * sum(f(lo + (2k - 1) * h) for k in 1:n÷2) + 2 * sum(f(lo + 2k * h) for k in 1:n÷2-1))
        end
        err = maximum(abs(ST.norm_cdf_2d_vfast(x₁, x₂, ρ) - quad(x₁, x₂, ρ)) for x₁ in xs, x₂ in xs, ρ in ρs)
        @info "norm_cdf_2d_vfast: largest error against quadrature" err
        @test err < 2e-3
        # exact limits
        @test ST.norm_cdf_2d_vfast(0.3, -0.7, 0.0) == Φ(0.3) * Φ(-0.7)
        @test ST.norm_cdf_2d_vfast(-6.0, -6.0, 0.5) < 1e-8
        @test ST.norm_cdf_2d_vfast(6.0, 6.0, 0.5) ≈ 1 atol = 1e-8
        @test ST.norm_cdf_2d_vfast(0.4, 6.0, 0.5) ≈ Φ(0.4) atol = 1e-3
        # increasing in each argument and in ρ
        @test issorted([ST.norm_cdf_2d_vfast(x, 0.5, 0.3) for x in -3:0.25:3])
        @test issorted([ST.norm_cdf_2d_vfast(0.5, 0.5, ρ) for ρ in -0.9:0.1:0.9])
    end

    @testset "differentiable in ρ and in the arguments" begin
        f(ρ) = ST.norm_cdf_2d_vfast(0.3, -0.2, ρ)
        ε = 1e-6
        @test ForwardDiff.derivative(f, 0.4) ≈ (f(0.4 + ε) - f(0.4 - ε)) / 2ε rtol = 1e-6
        g(x) = ST.norm_cdf_2d_vfast(x, -0.2, 0.4)
        @test ForwardDiff.derivative(g, 0.3) ≈ (g(0.3 + ε) - g(0.3 - ε)) / 2ε rtol = 1e-6
    end
end
