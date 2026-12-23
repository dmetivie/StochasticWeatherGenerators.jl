struct OtherStructure <: B.AbstractStructure end

@testset "edge cases and reserved slots" begin
    fd = fixture_data()

    @testset "unimplemented slot values raise not_available" begin
        slots = Pair{String,Any}[
            "Variable(Gamma)" => () -> Variable(Gamma),
            "Variable(Exponential; clip)" => () -> Variable(Exponential; clip = 0.0),
            "Variable(dynamics = ...)" => () -> Temperature(dynamics = :ar2),
            "Variable(dynamics = Regimes())" => () -> Temperature(dynamics = Regimes()),
            "LatentAR1" => () -> B.LatentAR1(),
            "LatentAR1(1)" => () -> B.LatentAR1(1),
            "clip = (0, 1)" => () -> Temperature(clip = (0.0, 1.0)),
            "PairwiseRank dependence of a Variable" => () -> B._resolve_estimator(Temperature(), (dependence = PairwiseRank(),), "TX"),
            "Difference(coupling = :innovation)" => () -> Difference(:TX; coupling = :innovation),
            "Difference(dependence = ...)" => () -> Difference(:TX; dependence = MultisiteGaussian()),
            "Difference(:TX, Normal)" => () -> Difference(:TX, Normal),
            "Difference(:TX, Exponential)" => () -> Difference(:TX, Exponential),
            "Monthly for a Difference" => () -> Difference(:TX; season = Monthly()),
            "TwoStage(decode = Posterior())" => () -> TwoStage(decode = B.Posterior()),
            "MultisiteGaussian(by = (:regime, :season_node))" => () -> MultisiteGaussian(by = (:regime, :season_node)),
            "MultisiteGaussian(structure = ...)" => () -> MultisiteGaussian(structure = OtherStructure()),
            "draw!(lower)" => () -> B.draw!(Random.Xoshiro(1), zeros(2), B.GaussianDependenceParams(:pooled, [Matrix(1.0I, 2, 2)]); lower = 0.0),
            "draw!(upper)" => () -> B.draw!(Random.Xoshiro(1), zeros(2), B.GaussianDependenceParams(:pooled, [Matrix(1.0I, 2, 2)]); upper = 1.0),
            "cov!(lag)" => () -> B.cov!(zeros(2, 2), B.Unstructured(), Matrix(1.0I, 2, 2), nothing; lag = 1),
            "pit" => () -> B.pit(),
            "soft weights in FitContext" => () -> B.FitContext(fd.wd; name = :RR, weights = ones(length(fd.z), 2)),
            "Monthly() with additional_loss" => () -> B.check_estimator(Occurrence(season = Monthly()), OccurrenceFit(additional_loss = identity)),
            "Occurrence copula by PairwiseRank" => () -> B.check_estimator(Occurrence(season = Monthly(), dependence = MultisiteGaussian(by = :month)),
                OccurrenceFit(dependence = PairwiseRank())),
            "Occurrence copula" => () -> Occurrence(dependence = MultisiteGaussian()),
            "clip is not a Real" => () -> Temperature(clip = "zero"),
            "Monthly for a Variable" => () -> Temperature(season = Monthly()),
            "logdensities!" => () -> B.logdensities!(nothing, Rain(), nothing, nothing),
            "marginal of a Variable" => () -> B._marginal(B.FittedBlock(Temperature(), (;), nothing, 0, 0), 1, 1, 1),
            "curve(history = true)" => () -> curve(manual_fit(ProductGenerator(; TX = Temperature()),
                (TX = Temperature(),)), :TX, :μ; station = "1", history = true),
            "a Mixture family without a starting point" => () -> Mixture(Normal, 2),
        ]
        for (name, f) in slots
            err = try f(); nothing catch e; e end
            @test err isa ArgumentError
            err isa ArgumentError && @test occursin("not available", err.msg)
        end
    end

    @testset "argument checks" begin
        # `:last` is the last regime, so it needs groups by regime
        for bad in ((by = :week,), (by = (:a, :b),), (structure = :exponential,), (by = :month, independent = :last),
                    (by = :pooled, independent = :last))
            @test_throws ArgumentError MultisiteGaussian(; bad...)
        end
        # the estimators check their options
        hmm = SPSM.SmoothARPeriodicHMM(2, 3, 366; memory = 1, season = (A = 1, B = 1))
        for f in (() -> SpatialEM(init = hmm), () -> MaximumLikelihood(guard = 0.5), () -> TailGuard(ξmax = 0.0),
                  () -> TailGuard(p = 1.0), () -> TailGuard(qmax = -1.0), () -> TwoStage(decode = 1))
            @test_throws ArgumentError f()
        end
        for bad in (0, -1, 1.5, true, "x", (1, 0), (2.5,), :first)
            @test_throws ArgumentError MultisiteGaussian(independent = bad)
        end
        @test MultisiteGaussian(independent = [3, 1, 3]).independent == (1, 3)
        @test MultisiteGaussian(independent = ()).independent == ()
        @test MultisiteGaussian(independent = :last).independent === :last
        # `independent` names groups that exist
        I2 = Matrix(1.0I, 2, 2)
        @test_throws ArgumentError B.GaussianDependenceParams(:pooled, [I2], (2,))
        @test_throws ArgumentError B.GaussianDependenceParams(:regime, [I2, I2], (3,))
        @test B.GaussianDependenceParams(:regime, [I2, I2], (1, 2)).independent == (1, 2)
        for bad in ((nsim = 1,), (bracket = (0.5, -0.5),), (bracket = (-2.0, 0.5),), (maxiter = 0,), (tol = 0.0,))
            @test_throws ArgumentError MomentMatching(; bad...)
        end
        @test MomentMatching(bracket = (-1, 1)).bracket === (-1.0, 1.0)
        @test_throws ArgumentError B.fit_dependence(MultisiteGaussian(), :unknown, 1, 2, 3)
    end

    @testset "factor of a singular correlation (|ρ| = 1)" begin
        C = [1.0 1.0 0.3; 1.0 1.0 0.3; 0.3 0.3 1.0]   # two identical stations
        F = B._gaussian_factor(C)
        @test F * F' ≈ C atol = 1e-12
        p = B.GaussianDependenceParams(:pooled, [C])
        x = [copy(B.draw!(Random.Xoshiro(i), zeros(3), p)) for i in 1:5]
        @test all(v -> isapprox(v[1], v[2]; atol = 1e-6), x)
        # a negative eigenvalue from rounding is clipped, not an error
        C2 = [1.0 1.0 + 1e-12; 1.0 + 1e-12 1.0]
        F2 = B._gaussian_factor(C2)
        @test all(isfinite, F2)
        @test isapprox(F2 * F2', C2; atol = 1e-10)
        # a positive definite matrix gets its Cholesky factor
        C3 = [1.0 0.5; 0.5 1.0]
        @test B._gaussian_factor(C3) ≈ cholesky(C3).L
    end

    @testset "past shorter than the memory" begin
        past = (RR = ones(3, 1),)
        ctx = B.FitContext(fd.wd; name = :RR, past)
        @test B.past_observations(ctx, :RR, 2) === nothing
        @test B.past_observations(ctx, :RR, 1) == ones(3, 1)
        @test B.past_observations(ctx, :RR, 0) == zeros(3, 0)
    end
end
