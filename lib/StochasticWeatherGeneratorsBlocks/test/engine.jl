# blocks that record what the engine hands them
const LAST_BCTX = Ref{Any}(nothing)
struct ProbeBlock <: B.AbstractBlock
    mem::Int
end
B.memory(b::ProbeBlock) = b.mem
function B.fit_block(::ProbeBlock, ctx::B.FitContext)
    LAST_BCTX[] = ctx
    return (name = ctx.name,)
end
B.nparams(::ProbeBlock, θ) = 0
function B.simulate_block!(rng, out::B.BlockOutput, ::ProbeBlock, θ, ctx::B.BlockSimContext)
    LAST_BCTX[] = ctx
    for M in values(out.values)
        M .= B.noise_for(ctx, () -> 1.0)
    end
    return out
end
B.innovations(::ProbeBlock, θ, y::NamedTuple, ctx) = fill(0.5, size(first(values(y))))

struct ChildBlock <: B.AbstractBlock
    parent::Symbol
end
B.inputs(b::ChildBlock) = (b.parent => :innovations,)
B.fit_block(::ChildBlock, ctx::B.FitContext) = (name = ctx.name, parents = ctx.parents)
B.nparams(::ChildBlock, θ) = 0
function B.simulate_block!(rng, out::B.BlockOutput, ::ChildBlock, θ, ctx::B.BlockSimContext)
    LAST_BCTX[] = ctx
    for M in values(out.values)
        M .= -1.0
    end
    return out
end

struct ToyFrozen{R} <: B.AbstractProductClass
    regimes::R
end
B.product(t::ToyFrozen) = ProductGenerator(t.regimes; TX = ToyBlocks.RegimeAnalog())

@testset "engine with toy blocks" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    dts = collect(dates(wd))
    N = length(dts)
    ref = readfix("hmm_occurrence.json")
    hmm = SPSM.SmoothARPeriodicHMM(Float64.(ref["a"]), nestedarray(ref["theta_A"]), nestedarray(ref["theta_B"]), 366)
    frozen = Regimes(hmm, (DATE = dts, z = z))
    spec_dates = Date(2007, 1, 1):Day(1):Date(2007, 12, 31)

    @testset "no regimes" begin
        g = SWGC.fit(wd, ToyBlocks.ToyClass(); seed = 1)
        @test g isa SWGC.FittedGenerator && SWGC.nregimes(g) === nothing
        @test SWGC.simulated_variables(g) == [:TX]
        θ = SWGC.params(g).blocks.TX.θ
        @test θ isa ToyBlocks.AnalogParams && θ.name == :TX && length(θ.days) == 1
        info = SWGC.fitinfo(g)
        @test info.loglikelihood === nothing && info.dof === nothing && info.nobs == N
        @test info.history.regimes.converged && info.history.additional_loss === false
        @test info.history.blocks.TX.nobs == 0
        @test_throws ArgumentError SWGC.loglikelihood(g)
        @test_throws ArgumentError SWGC.bic(g)
        @test SWGC.capabilities(g) == (regimes = false,)
        sims = SWGC.simulate(g, 2007; nsim = 4, seed = 11)
        @test size(sims[:TX]) == (3, 365, 4) && !any(isnan, sims[:TX])
        X = Float64.(wd[:TX])
        @test all(n -> any(j -> X[:, j] == sims[:TX][:, 10, n], 1:N), 1:4)
        @test_throws ArgumentError sims[:regime]
        # the output does not depend on threads, nsim or members
        s1 = SWGC.simulate(g, 2007; nsim = 4, seed = 11, threads = false)
        @test s1[:TX] == sims[:TX]
        s2 = SWGC.simulate(g, 2007; nsim = 6, seed = 11, members = 3:4)
        @test s2[:TX] == sims[:TX][:, :, 3:4]
        @test SWGC.simulate(g, 2007; nsim = 4, seed = 12)[:TX] != sims[:TX]
        @test SWGC.simulate(g, 2007; nsim = 4, seed = UInt64(11))[:TX] == sims[:TX]
    end

    @testset "frozen regimes" begin
        g = SWGC.fit(wd, ToyFrozen(frozen); seed = 1)
        R = SWGC.params(g).regimes
        @test SWGC.nregimes(g) == 2 && R.path == z && SWGC.capabilities(g) == (regimes = true,)
        @test SWGC.transitions(g) == SPSM.curve(hmm, :A) && SWGC.regime_model(g) === hmm
        dc = SWGC.decode(g)
        @test dc.regime == z && dc.DATE == dts && SWGC.regime_source(g) == frozen
        @test SWGC.params(g).blocks.TX.θ.days == [findall(==(1), z), findall(==(2), z)]
        # conditioned on a regime path every day is a training day of its regime
        zg = repeat([1, 2, 2, 1], 92)[1:365]
        past = wd[Date(2006, 12, 31):Day(1):Date(2006, 12, 31)]
        sims = SWGC.simulate(g, spec_dates; nsim = 3, seed = 5, past, given = (regime = zg,))
        @test sims[:regime] == repeat(zg, 1, 3)
        X = Float64.(wd[:TX])
        days = SWGC.params(g).blocks.TX.θ.days
        @test all(n -> any(j -> X[:, j] == sims[:TX][:, n, 1], days[zg[n]]), 1:365)
        # the past holds observations only: the first regime follows the climatology of the first day, whatever the
        # regime of the last observed day
        t1 = SWGC.period_index(SWGC.Leap366(), Date(2007, 1, 1))
        sims = SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 1, 1); nsim = 4000, seed = 4, past = past)
        c1 = R.clim[1, t1]
        @test abs(count(==(1), sims[:regime]) / 4000 - c1) < 4 * sqrt(c1 * (1 - c1) / 4000) + 1e-12
        @test_throws "not a date" SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 1, 1); nsim = 1, seed = 1,
            past = Date(2006, 12, 31))
        # a conditioned variable needs the regimes
        @test_throws ArgumentError SWGC.simulate(g, spec_dates; nsim = 1, seed = 1, past, given = (TX = ones(3, 365),))
    end

    @testset "overlap shrinks the window" begin
        part = Regimes(hmm, (DATE = dts[366:1000], z = z[366:1000]))
        g = SWGC.fit(wd, ToyFrozen(part); seed = 1, verbose = false)
        @test SWGC.dates(g) == dts[366:1000] && SWGC.nobs(g) == 635
        @test SWGC.params(g).training isa WeatherData && SWGC.dates(SWGC.params(g).training) == dts[366:1000]
        none = Regimes(hmm, (DATE = Date(1990):Day(1):Date(1990, 1, 10), z = ones(Int, 10)))
        @test_throws ArgumentError SWGC.fit(wd, ToyFrozen(none); seed = 1)
    end

    @testset "what blocks see: past, regimes, noise" begin
        spec = ProductGenerator(frozen; RR = ProbeBlock(3), TX = ToyBlocks.RegimeAnalog())
        g = SWGC.fit(wd, spec; seed = 1)
        @test SWGC.params(g).maxmemory == 3 && SWGC.params(g).order == [:RR, :TX]
        ctx = LAST_BCTX[]
        @test ctx.name == :RR && ctx.K == 2 && ctx.z == z && ctx.solver === nothing
        # past as data: the last maxmemory complete days
        d2 = Date(2006, 12, 28):Day(1):Date(2006, 12, 31)
        sims = SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 1, 5); nsim = 1, seed = 2, past = wd[d2],
            given = (regime = ones(Int, 5),))
        bctx = LAST_BCTX[]
        @test bctx.past.TX == Matrix{Float64}(wd[:TX][:, end-2:end]) && size(bctx.past.RR) == (3, 3)
        @test bctx.z == ones(Int, 5) && bctx.K == 2 && bctx.n2t == [1, 2, 3, 4, 5] && bctx.noise === nothing
        @test all(sims[:RR] .== 1.0)
        # a past longer than the memory is cut to its last maxmemory days, a shorter one is kept whole
        SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 1, 2); nsim = 1, seed = 2,
            past = wd[Date(2006, 12, 1):Day(1):Date(2006, 12, 31)])
        @test LAST_BCTX[].past.RR == Matrix{Float64}(wd[:RR][:, end-2:end])
        SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 1, 2); nsim = 1, seed = 2,
            past = wd[Date(2006, 12, 31):Day(1):Date(2006, 12, 31)])
        @test LAST_BCTX[].past.RR == Matrix{Float64}(wd[:RR][:, end:end])
        # a missing day in the past is named
        bad = WeatherData((RR = [1.0 missing 2.0; 1.0 1.0 1.0; 1.0 1.0 1.0], TX = ones(3, 3)),
            Date(2006, 12, 29):Day(1):Date(2006, 12, 31); stations = stations(wd))
        err = try
            SWGC.simulate(g, Date(2007, 1, 1):Day(1):Date(2007, 1, 2); nsim = 1, seed = 2, past = bad,
                given = (regime = [1, 1],)); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("missing RR at station 1 on 2006-12-30", err.msg)

        # simulate_noise: noise per block, values and regimes returned
        three = Date(2007, 1, 1):Day(1):Date(2007, 1, 3)
        out = B.simulate_noise(g, three; past = wd[d2], given = (regime = [1, 2, 1],), noise = (RR = 7.0,))
        @test out.regimes == [1, 2, 1] && all(out.values.RR .== 7.0) && size(out.values.TX) == (3, 3)
        out2 = B.simulate_noise(g, three; past = wd[d2], given = (regime = [1, 2, 1],))
        @test all(out2.values.RR .== 1.0)
        out3 = B.simulate_noise(g, three; past = wd[d2], given = (regime = [1, 2, 1],))
        @test out3.values.TX == out2.values.TX
        @test_throws "not a date" B.simulate_noise(g, three; past = Date(2006, 12, 31), given = (regime = [1, 2, 1],))
        # a past given as a table
        tbl = (DATE = repeat(d2, 3), STAID = repeat(stations(wd), inner = 4), RR = ones(12), TX = ones(12))
        out4 = B.simulate_noise(g, three; past = tbl, given = (regime = [1, 2, 1],))
        @test out4.regimes == [1, 2, 1] && LAST_BCTX[].past.TX == ones(3, 3)

        # simulate_block_noise
        bo = B.simulate_block_noise(ProbeBlock(1), (;); dates = three, z = [1, 1, 2], stations = 1:2, name = :RR,
            noise = 9.0, past = (RR = ones(2, 1),))
        @test bo isa B.BlockOutput && bo.values.RR == fill(9.0, 2, 3)
        @test LAST_BCTX[].K == 2 && LAST_BCTX[].past.RR == ones(2, 1)
        @test_throws ArgumentError B.simulate_block_noise(ProbeBlock(1), (;); dates = three, z = [1, 1, 2])
    end

    @testset "conditioning needs the parents" begin
        spec = ProductGenerator(frozen; TX = ProbeBlock(1), TN = ChildBlock(:TX))
        g = SWGC.fit(wd, spec; seed = 1)
        @test SWGC.params(g).order == [:TX, :TN]
        pars = SWGC.params(g).blocks.TN.θ.parents
        @test keys(pars) == (:TX,) && pars.TX.values == Matrix{Float64}(wd[:TX]) && size(pars.TX.innovations) == (3, N)
        past = wd[Date(2006, 12, 31):Day(1):Date(2006, 12, 31)]
        four = Date(2007, 1, 1):Day(1):Date(2007, 1, 4)
        zg = [1, 2, 1, 2]
        err = try
            SWGC.simulate(g, four; nsim = 1, seed = 1, past, given = (regime = zg, TN = zeros(3, 4))); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("conditioning TN needs its parent TX", err.msg)
        s = SWGC.simulate(g, four; nsim = 1, seed = 1, past, given = (regime = zg, TX = fill(2.0, 3, 4)))
        @test all(s[:TX] .== 2.0) && all(s[:TN] .== -1.0)
        # the given parent hands its innovations to the child
        @test LAST_BCTX[].parents.TX.innovations == fill(0.5, 3, 4) && LAST_BCTX[].parents.TX.values.TX == fill(2.0, 3, 4)
        s = SWGC.simulate(g, four; nsim = 1, seed = 1, past, given = (regime = zg, TX = fill(2.0, 3, 4), TN = fill(3.0, 3, 4)))
        @test all(s[:TN] .== 3.0)
    end
end
