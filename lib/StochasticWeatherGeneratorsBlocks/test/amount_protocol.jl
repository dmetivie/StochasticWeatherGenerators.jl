# dependences of the amounts defined by a user: one with the defaults of the protocol and one that is composite
struct _NoDep end
struct _FlatDep <: B.AbstractDependence end
struct _CompDep <: B.AbstractDependence end
B.amount_dependence(::_FlatDep) = true
B.amount_dependence(::_CompDep) = true
B.dependence_likelihood_kind(::_CompDep) = :composite
B.dependence_capabilities(::_CompDep) = (sequential_only = true,)

@testset "amount-dependence protocol" begin

    @testset "defaults" begin
        @test !B.amount_dependence(nothing) && !B.amount_dependence(_NoDep()) && B.amount_dependence(MultisiteGaussian())
        @test !B.needs_pdry(nothing) && !B.needs_pdry(MultisiteGaussian()) && !B.needs_pdry(_FlatDep())
        @test B.dependence_likelihood_kind(nothing) === :conditional && B.dependence_likelihood_kind(MultisiteGaussian()) === :conditional
        @test B.dependence_capabilities(nothing) == (;) && B.dependence_capabilities(MultisiteGaussian()) == (;)
        @test B.check_amount_dependence(MultisiteGaussian(), Rain(), nothing) === nothing
        err = try B.fit_amount_dependence(_FlatDep(), nothing, nothing) catch e e end
        @test err isa ArgumentError && occursin("_FlatDep", err.msg)
        err = try B.simulate_amount_levels!(Random.Xoshiro(1), zeros(1, 1), _FlatDep(), nothing, nothing) catch e e end
        @test err isa ArgumentError && occursin("_FlatDep", err.msg)
        err = try B.dependence_correlation(_NoDep()) catch e e end
        @test err isa ArgumentError && occursin("not available", err.msg)
        ctx = B.FitContext(fixture_data().wd; name = :RR, solver = nothing)
        @test B.fit_solver(ctx) isa typeof(SWGC.default_solver())
        @test B.fit_solver(B.FitContext(fixture_data().wd; name = :RR, solver = LBFGS())) isa LBFGS
    end

    @testset "a Rain takes any dependence of the amounts" begin
        r = Rain(copula = _FlatDep())
        @test r.copula isa _FlatDep
        @test_throws ArgumentError Rain(copula = _NoDep())
        @test_throws ArgumentError Rain(copula = LogitLeastSquares())
        @test_throws ArgumentError Rain(copula = MultisiteGaussian(estimator = PearsonResiduals()))
        # the kind and the capabilities of the block come from its dependence
        @test SWGC.likelihood_kind(Rain()) === :conditional && SWGC.likelihood_kind(r) === :conditional
        @test SWGC.capabilities(Rain()) == (;)
        @test SWGC.likelihood_kind(Rain(copula = _CompDep())) === :composite
        @test SWGC.capabilities(Rain(copula = _CompDep())) == (sequential_only = true,)
        @test SWGC.likelihood_kind(Rain(copula = nothing)) === :conditional
        # the generator is as weak as its weakest block, and :composite is weaker than :plugin and :conditional
        @test SWGC.likelihood_kind(ProductGenerator(; RR = Rain(copula = _CompDep()))) === :composite
        @test SWGC.likelihood_kind(ProductGenerator(Regimes(K = 2); RR = Rain(copula = _CompDep()))) === :composite
        @test SWGC.likelihood_kind(ProductGenerator(Regimes(K = 2); RR = Rain())) === :plugin
        # K is resolved for the dependences that do not know about it
        res = B._resolve_product(ProductGenerator(Regimes(K = 3); RR = Rain(copula = _FlatDep())), fixture_data().wd)
        @test res.blocks.RR.copula isa _FlatDep
    end

    @testset "dry probability" begin
        rng = Random.Xoshiro(4)
        K, D, L = 2, 3, 12
        for M in (0, 1, 2)
            H = 1 << M
            P = 0.2 .+ 0.6 .* rand(rng, K, D, H, 366)
            O = rand(rng, Bool, D, M + L)
            z, n2t = rand(rng, 1:K, L), rand(rng, 1:366, L)
            pd = B.dry_probability(P, O, M, z, n2t)
            @test size(pd) == (D, L) && eltype(pd) == Float64
            for n in 1:L, s in 1:D
                h = 1 + sum(O[s, M+n-i] * 2^(M - i) for i in 1:M; init = 0)          # the newest day is the most significant bit
                @test pd[s, n] == 1 - P[z[n], s, h, n2t[n]]
            end
        end
        # monthly tables are read by the month of the period index
        Pm = 0.2 .+ 0.6 .* rand(rng, K, D, 2, 12)
        O = rand(rng, Bool, D, 1 + L)
        z, n2t = rand(rng, 1:K, L), rand(rng, 1:366, L)
        pm = B.dry_probability(Pm, O, 1, z, n2t; monthly = true)
        @test all(pm[s, n] == 1 - Pm[z[n], s, 1 + O[s, n], B.month_of_index(n2t[n])] for n in 1:L, s in 1:D)
        # the paper code of one day of memory, on the evaluated K×T×D×2 array
        Bk = permutedims(0.2 .+ 0.6 .* rand(rng, K, D, 2, 366), (1, 4, 2, 3))
        Y, Yp = rand(rng, Bool, D, L), rand(rng, Bool, D, 1)
        pp = B.dry_probability(Bk, z, Y, Yp, n2t)
        @test pp == B.dry_probability(permutedims(Bk, (1, 3, 4, 2)), [Yp Y], 1, z, n2t)
        # a mismatch of sizes is refused
        @test_throws DimensionMismatch B.dry_probability(Pm, O[:, 1:end-1], 1, z, n2t; monthly = true)
        @test_throws ArgumentError B.dry_probability(permutedims(0.5 .* ones(K, D, 4, 366), (1, 4, 2, 3)), z, Y, Yp, n2t)
    end

    @testset "data carriers" begin
        a = B.AmountFitData(ones(2, 5), trues(2, 5), 2:5, fill(0.5, 2, 5), ones(Int, 5), ones(Int, 5), 1, 366,
            nothing, nothing, (laws = nothing, expmix = nothing, mixtures = nothing))
        @test a.days == 2:5 && size(a.RR) == (2, 5) && a.K == 1 && a.T == 366
        s = B.AmountSimData(trues(2, 6), 1, nothing, ones(Int, 5), ones(Int, 5), nothing)
        @test size(s.O) == (2, 6) && s.M == 1 && s.pdry === nothing
    end
end
