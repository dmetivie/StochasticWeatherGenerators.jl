@testset "openness" begin
    srcdir = joinpath(pkgdir(ST), "src")
    src = join((read(joinpath(srcdir, f), String) for f in readdir(srcdir) if endswith(f, ".jl")), "\n")
    usedB = unique(Symbol(m.captures[1]) for m in eachmatch(r"\bBlocks\.(\w+!?)", src))
    usedC = unique(Symbol(m.captures[1]) for m in eachmatch(r"SWGC\.(\w+!?)", src))
    @test length(usedB) > 15 && length(usedC) > 3
    # the package uses the public names of the blocks and of the core only
    @test filter(s -> !Base.ispublic(Blocks, s), usedB) == Symbol[]
    @test filter(s -> !Base.ispublic(SWGC, s), usedC) == Symbol[]
    @test !occursin("StochasticWeatherGeneratorsBlocks.", src) && !occursin("StochasticWeatherGeneratorsCore.", src)
    # and what it extends is a protocol function of the blocks
    for f in (:amount_dependence, :needs_pdry, :dependence_objective, :dependence_capabilities, :check_amount_dependence,
        :fit_amount_dependence, :simulate_amount_levels!, :dependence_correlation, :cov!, :draw!, :memory, :default_estimator,
        :accepts_estimator, :check_estimator)
        @test Base.ispublic(Blocks, f) && any(m -> m.module === ST, methods(getfield(Blocks, f)))
    end
end
