# A block whose input is a derived quantity of its parent, `RR => :occurrence`, at fit and at simulation.

# the mean of a variable on the wet and on the dry days of the rain block, read from the quantity `Q` of RR
struct WetDryMean{Q} <: B.AbstractBlock end
WetDryMean() = WetDryMean{:occurrence}()
B.inputs(::WetDryMean{Q}) where {Q} = (:RR => Q,)
B.memory(::WetDryMean) = 0
B.nparams(::WetDryMean, θ) = 2

function B.fit_block(::WetDryMean, ctx::B.FitContext)
    wet = B.parent_output(ctx, :RR).derived.occurrence
    X = B.observations(ctx, ctx.name)
    return (name = ctx.name, wet = mean(X[wet]), dry = mean(X[.!wet]))
end

function B.simulate_block!(rng, out::B.BlockOutput, ::WetDryMean, θ, ctx::B.BlockSimContext)
    wet = ctx.parents.RR.derived[:occurrence]
    out.values[θ.name] .= ifelse.(wet, θ.wet, θ.dry)
    return out
end

@testset "derived inputs" begin
    wd = fixture_data().wd
    spec = ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2), dependence = nothing), QQ = WetDryMean())
    @test SWGC.requested_variables(spec) == [:RR, :QQ]
    g = SWGC.fit(spec, wd; seed = 1, verbose = false)
    θ = g[:QQ].θ
    train = SWGC.params(g).training
    RR, QQ = train[:RR], train[:QQ]
    @test θ.wet ≈ mean(QQ[RR .> 0]) && θ.dry ≈ mean(QQ[RR .== 0]) && θ.wet != θ.dry
    s = SWGC.simulate(g, 2010; nsim = 2, seed = 3)
    @test s[:QQ] == ifelse.(s[:RR] .> 0, θ.wet, θ.dry)

    # a quantity the parent does not offer, and one it offers but cannot give at fit time
    with(Q) = ProductGenerator(NoRegimes(); RR = Rain(amount = Mixture(Exponential, 2), dependence = nothing),
        QQ = WetDryMean{Q}())
    err = try SWGC.fit(with(:wind), wd; seed = 1); nothing catch e; e end
    @test err isa ArgumentError && occursin(":wind of RR", err.msg) && occursin(":occurrence, :pdry", err.msg)
    err = try SWGC.fit(with(:pdry), wd; seed = 1, verbose = false); nothing catch e; e end
    @test err isa ArgumentError && occursin(":pdry of a Rain block at fit time", err.msg)
end
