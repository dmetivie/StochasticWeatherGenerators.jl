@testset "norm_cdf_2d_vfast" begin
    xs = range(-4, 4; length = 21)
    ρs = range(-0.9, 0.9; length = 9)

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
    # its accuracy and derivatives are SPSM's tests; the Φ₂ of the likelihood is checked in pairwise.jl
end
