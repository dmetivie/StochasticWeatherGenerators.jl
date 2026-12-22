@testset "difference" begin
    @testset "Difference" begin
        d = Difference(:TX)
        @test d.parent === :TX && d.marginal === Gamma && d.season == 1 && d.coupling === :raw
        @test d.coupling_season == 1 && d.dependence === nothing
        @test Difference(:TX, Gamma; season = (α = 1, θ = 2), coupling_season = 3).coupling_season == 3
        @test Difference(:TX; season = (θ = 2, α = 1)) == Difference(:TX; season = (α = 1, θ = 2))
        @test B.inputs(d) == (:TX => :innovations,)
        @test B.default_estimator(d) == MaximumLikelihood()
        @test !B.is_penalized(d, MaximumLikelihood()) && B.is_penalized(d, MaximumLikelihood(additional_loss = identity))
        # a Difference uses the solver and the additional_loss of MaximumLikelihood only
        @test B._resolve_estimator(d, MaximumLikelihood(solver = NelderMead()), "TN").solver isa NelderMead
        @test_throws ArgumentError B._resolve_estimator(d, MaximumLikelihood(shrinkage = Shrink(0.5)), "TN")
        @test_throws ArgumentError B._resolve_estimator(d, MaximumLikelihood(maxiters = 10), "TN")
        @test_throws ArgumentError B._resolve_estimator(d, (tail = MaximumLikelihood(),), "TN")
        @test_throws ArgumentError B._resolve_estimator(d, MixtureEM(), "TN")

        @test_throws ArgumentError Difference(:TX; season = -1)
        @test_throws ArgumentError Difference(:TX; season = (α = 1,))
        @test_throws ArgumentError Difference(:TX; coupling = :other)
        @test_throws ArgumentError Difference(:TX; coupling_season = -1)
        @test_throws MethodError Difference("TX")
    end

    @testset "_rho_t" begin
        @test B._rho_t(0.3, [0.0, 0.0, 0.0]) == 0.0
        @test B._rho_t(0.1, [100.0]) ≈ 1.0 && B._rho_t(0.1, [-100.0]) ≈ -1.0
        β = [0.2, -0.5, 0.3, 0.1, -0.2]
        @test B._rho_t(0.25, β) ≈ B._rho_t(1.25, β)
        @test B._polytrig(0.25, β) ≈ β[1] + β[2] * cos(2π * 0.25) + β[3] * sin(2π * 0.25) +
                                     β[4] * cos(4π * 0.25) + β[5] * sin(4π * 0.25)
        if isdefined(SPSM, :polynomial_trigo)
            @test B._polytrig(0.3, β) == SPSM.polynomial_trigo(0.3, β)
        end
    end
end
