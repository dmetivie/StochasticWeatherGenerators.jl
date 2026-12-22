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
        @test SWGC.default_algorithm(alg) == B.TwoStage()
        @test B._block_order(B.product(alg)) == [:TX]
    end

    @testset "a third-party class fits, simulates and survives JSON through the engine" begin
        g = SWGC.fit(ToyBlocks.ToyClass(), wd; seed = 3)
        sims = SWGC.simulate(g, 2007; nsim = 3, seed = 4)
        @test size(sims[:TX]) == (3, 365, 3) && !any(isnan, sims[:TX])
        io = IOBuffer()
        SWGC.save_generator(io, g)
        saved = String(take!(io))
        g2 = SWGC.load_generator(IOBuffer(saved))
        @test SWGC.spec(g2) == SWGC.spec(g) && SWGC.params(g2).blocks.TX.θ.days == SWGC.params(g).blocks.TX.θ.days
        @test SWGC.simulate(g2, 2007; nsim = 3, seed = 4)[:TX] == sims[:TX]
        # a class from a package that is not loaded asks for it
        err = try SWGC.load_generator(IOBuffer(replace(saved, "ToyBlocks.RegimeAnalog" => "OtherToys.RegimeAnalog"))); nothing catch e; e end
        @test err isa ArgumentError && occursin("load package", err.msg)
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
