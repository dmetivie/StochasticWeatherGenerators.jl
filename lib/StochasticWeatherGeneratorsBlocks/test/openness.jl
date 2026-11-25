include(joinpath(@__DIR__, "openness", "ToyBlocks.jl"))
using .ToyBlocks

@testset "openness" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z

    @testset "a third-party block fits and simulates through the protocol" begin
        b = ToyBlocks.RegimeAnalog()
        ctx = B.FitContext(wd; name = :TX, z, K = 2)
        θ = B.fit_block(b, ctx)
        @test θ isa ToyBlocks.AnalogParams && sort(vcat(θ.days...)) == 1:length(z)
        @test B.nparams(b, θ) == 0 && B.outputs(b, :TX) == (:TX,) && B.memory(b) == 0

        dts = Date(2007, 1, 1):Day(1):Date(2007, 1, 20)
        zs = repeat([1, 2], 10)
        core = SWGC.SimContext(collect(dts), [SWGC.period_index(SWGC.Leap366(), d) for d in dts], 0, 1, UInt64(0),
            nothing, (;), stations(wd), SWGC.Leap366())
        sctx = B.BlockSimContext(core, core.period_indices, zs, 2, (;), (;), nothing)
        out = B.BlockOutput((TX = fill(NaN, 3, 20),))
        @test B.simulate_block!(Random.Xoshiro(1), out, b, θ, sctx) === out
        @test !any(isnan, out.values.TX)
        # every simulated day is a training day of its regime
        X = B.observations(ctx, :TX)
        @test all(n -> any(j -> X[:, j] == out.values.TX[:, n], θ.days[zs[n]]), 1:20)
    end

    @testset "a third-party class resolves on the engine" begin
        alg = ToyBlocks.ToyClass()
        @test B.product(alg) == B.ProductGenerator(B.NoRegimes(); TX = ToyBlocks.RegimeAnalog())
        @test B.expand(alg) == B.product(alg)
        @test SWGC.resolve(alg, wd) === alg
        @test SWGC.capabilities(alg) == (regimes = false,)
        @test SWGC.likelihood_kind(alg) == :none
        @test B._block_order(B.product(alg)) == [:TX]
    end

    @testset "the toy code uses public names only" begin
        src = read(joinpath(@__DIR__, "openness", "ToyBlocks.jl"), String)
        usedB = unique(Symbol(m.captures[1]) for m in eachmatch(r"\bB\.(\w+!?)", src))
        usedC = unique(Symbol(m.captures[1]) for m in eachmatch(r"SWGC\.(\w+!?)", src))
        @test !isempty(usedB) && !isempty(usedC)
        @test filter(s -> !Base.ispublic(B, s), usedB) == Symbol[]
        @test filter(s -> !Base.ispublic(SWGC, s), usedC) == Symbol[]
        @test !occursin("StochasticWeatherGeneratorsBlocks.", src)
    end
end
