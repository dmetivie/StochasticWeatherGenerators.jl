struct BareBlock <: B.AbstractBlock end

@testset "protocol" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    N = length(dates(wd))

    @testset "defaults of a bare block" begin
        b = BareBlock()
        @test B.outputs(b, :TX) == (:TX,)
        @test B.inputs(b) == ()
        @test B.memory(b) == 0
        @test B.scope(b) isa B.StateScope
        @test SWGC.likelihood_kind(b) == :none
        @test SWGC.capabilities(b) == (;)
        @test B.derived_quantities(b) == (:innovations,)
        @test !B.has_additional_loss(b)
        @test B.innovations(b, nothing, (TX = zeros(1, 2),), nothing) === nothing
        @test SWGC.loglikelihood(b, nothing) === nothing
        @test SWGC.nobs(b, nothing) == 0
        @test B.latent_past(b, nothing) === nothing
        @test_throws ArgumentError B.fit_block(b, nothing)
        @test_throws ArgumentError B.simulate_block!(Random.Xoshiro(1), nothing, b, nothing, nothing)
        @test_throws ArgumentError B.nparams(b, nothing)
        @test_throws ArgumentError B.logdensities!(nothing, b, nothing, nothing)
    end

    @testset "launch blocks implement the protocol" begin
        for b in (Rain(), Temperature(), Difference(:TX))
            @test hasmethod(B.fit_block, Tuple{typeof(b),B.FitContext})
            @test hasmethod(B.simulate_block!, Tuple{Random.Xoshiro,B.BlockOutput,typeof(b),Any,B.BlockSimContext})
            @test hasmethod(B.nparams, Tuple{typeof(b),Any})
            @test SWGC.likelihood_kind(b) == :conditional
            @test B.scope(b) isa B.StateScope
        end
        @test B.outputs(Rain(), :RR) == (:RR,)
        @test B.outputs(Rain(amount = nothing), :RR) == (:RO,)
        @test B.memory(Rain()) == 1 && B.memory(Rain(occurrence = Occurrence(memory = 3))) == 3
        @test B.memory(Temperature()) == 1 && B.memory(Difference(:TX)) == 0
        @test B.inputs(Difference(:TX)) == (:TX => :innovations,)
        @test B.derived_quantities(Rain()) == (:occurrence, :pdry)
        @test_throws ErrorException B.fit_block(Rain(), B.FitContext(wd; name = :RR))
        @test_throws ErrorException B.fit_block(Temperature(), B.FitContext(wd; name = :TX))
        @test_throws ErrorException B.fit_block(Difference(:TX), B.FitContext(wd; name = :TN))
        @test_throws ArgumentError B.logdensities!(nothing, Rain(), nothing, nothing)
    end

    @testset "FitContext" begin
        ctx = B.FitContext(wd; name = :RR, z, K = 2)
        @test ctx.K == 2 && ctx.T == 366 && ctx.name == :RR
        @test B.hard_regimes(ctx) == z
        @test size(B.weights(ctx)) == (N, 2)
        @test ctx.n2t[1] == 1 && ctx.n2t[end] == 366 && 60 in ctx.n2t
        @test ctx.n2t == [SWGC.period_index(SWGC.Leap366(), d) for d in dates(wd)]
        X = B.observations(ctx, :RR)
        @test X isa Matrix{Float64} && size(X) == (3, N)
        @test B.past_observations(ctx, :RR, 1) === nothing
        @test ctx.rng isa Random.AbstractRNG && ctx.additional_loss === nothing && !ctx.verbose
        @test B.FitContext(wd; name = :RR).K == 1
        @test B.FitContext(wd; name = :RR, additional_loss = identity).additional_loss === identity

        @test_throws DimensionMismatch B.FitContext(wd; name = :RR, z = ones(Int, 5))
        @test_throws ArgumentError B.FitContext(wd; name = :RR, z, K = 1)
        @test_throws ArgumentError B.parent_output(ctx, :TX)
        ctxp = B.FitContext(wd; name = :TN, parents = (TX = (values = X, innovations = nothing),))
        @test B.parent_output(ctxp, :TX).values === X

        # past: a NamedTuple, or the complete trailing days of a WeatherData
        past = (RR = [1.0 0.0 1.0; 0.0 0.0 0.0; 1.0 1.0 1.0],)
        c2 = B.FitContext(wd; name = :RR, past)
        @test B.past_observations(c2, :RR, 2) == past.RR[:, 2:3]
        @test B.past_observations(c2, :RR, 4) === nothing
        @test B.past_observations(c2, :TX, 1) === nothing
        d1, d2 = first(dates(wd)), first(dates(wd)) + Day(9)
        c3 = B.FitContext(wd[d1+Day(10):Day(1):last(dates(wd))]; name = :RR, past = wd[d1:Day(1):d2])
        @test size(B.past_observations(c3, :RR, 10)) == (3, 10)
        @test B.past_observations(c3, :RR, 11) === nothing
        c4 = B.FitContext(wd[d1+Day(10):Day(1):last(dates(wd))]; name = :RR, past = wd[d1:Day(1):d2], maxmemory = 2)
        @test size(c4.past.RR) == (3, 2)
        @test c4.past.RR == Matrix{Float64}(wd[:RR][:, 9:10])
    end

    @testset "BlockSimContext and BlockOutput" begin
        dts = Date(2007, 1, 2):Day(1):Date(2007, 1, 4)
        core = SWGC.SimContext(collect(dts), [2, 3, 4], 0, 1, UInt64(0), nothing, (;), [1, 2], SWGC.Leap366())
        ctx = B.BlockSimContext(core, [2, 3, 4], [1, 1, 2], 2, (;), (;), nothing)
        @test B.noise_for(ctx, () -> :drawn) == :drawn
        ctx2 = B.BlockSimContext(core, [2, 3, 4], [1, 1, 2], 2, (;), (;), (eps = 1,))
        @test B.noise_for(ctx2, () -> :drawn) == (eps = 1,)
        out = B.BlockOutput((TX = zeros(2, 3),))
        @test out.innovations === nothing && isempty(out.derived)
        out.values.TX[1, 1] = 1.0
        @test out.values.TX[1, 1] == 1.0
        @test B.BlockOutput((TX = zeros(2, 3),); innovations = zeros(2, 3), derived = Dict{Symbol,Any}(:occurrence => 1)).derived[:occurrence] == 1
    end

    @testset "seasons" begin
        @test B.month_of_index(1) == 1 && B.month_of_index(31) == 1 && B.month_of_index(32) == 2
        @test B.month_of_index(60) == 2 && B.month_of_index(61) == 3 && B.month_of_index(366) == 12
        @test [count(==(m), B.month_of_index.(1:366)) for m in 1:12] == [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        @test keys(B._bases(2, (:μ, :ρ, :σ), 366)) == (:μ, :ρ, :σ)
        @test keys(B._bases((σ = 1, μ = 2, ρ = 1), (:μ, :ρ, :σ), 366)) == (:μ, :ρ, :σ)
        @test_throws ArgumentError B._bases((μ = 1, ρ = 1), (:μ, :ρ, :σ), 366)
        @test_throws ArgumentError B._bases(B.Seasons([1:100]), (:μ,), 366)
        @test_throws ArgumentError B._bases(Monthly(), (:μ,), 366)
    end

    @testset "dependence parameters" begin
        C1 = [1.0 0.6; 0.6 1.0]
        C2 = [1.0 0.2; 0.2 1.0]
        p = B.GaussianDependenceParams(:regime, [C1, C2], (2,))
        @test p.estimated == [C1, C2] && p.used == [C1, Matrix{Float64}(I, 2, 2)]
        F = B.factor(p, 1)
        @test F * F' ≈ C1 && B.factor(p.cache, 2) == Matrix{Float64}(I, 2, 2)
        @test B.group_index(p, 2, 100) == 2
        @test B.group_index(B.GaussianDependenceParams(:month, [C1], ()), 2, 40) == 2
        @test B.group_index(B.GaussianDependenceParams(:pooled, [C1], ()), 2, 40) == 1

        x = zeros(2)
        rng = Random.Xoshiro(3)
        xs = [copy(B.draw!(rng, x, p, 1)) for _ in 1:20_000]
        @test isapprox(cor(first.(xs), last.(xs)), 0.6; atol = 0.03)
        @test B.draw!(Random.Xoshiro(1), zeros(2), p, 1) == F * randn(Random.Xoshiro(1), 2)
        @test_throws ArgumentError B.draw!(rng, x, p, 1; lower = 0.0)
        @test_throws ArgumentError B.draw!(rng, x, p, 1; upper = 0.0)

        C = zeros(2, 2)
        @test B.cov!(C, B.Unstructured(), C1, nothing) == C1
        @test_throws ArgumentError B.cov!(C, B.Unstructured(), C1, nothing; lag = 1)
    end
end
