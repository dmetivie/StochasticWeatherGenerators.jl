struct ToyLike <: B.AbstractProductClass end
B.product(::ToyLike) = ProductGenerator(; TX = Temperature())

@testset "product engine" begin
    fd = fixture_data()
    wd = fd.wd
    resolve(p) = B._resolve_product(p, wd)
    hmm = SPSM.SmoothARPeriodicHMM(2, 3, 366; memory = 1, season = (A = 1, B = 1))
    frozen = Regimes(hmm, (DATE = collect(Date(2001):Day(1):Date(2001, 1, 10)), z = [1, 2, 2, 1, 1, 2, 1, 2, 2, 1]))

    @testset "ProductGenerator" begin
        p = ProductGenerator(Regimes(K = 2); RR = Rain(), TX = Temperature())
        @test p.regimes == Regimes(K = 2) && keys(p.blocks) == (:RR, :TX) && p.estimation == TwoStage()
        @test p isa B.AbstractProductClass && p isa SWGC.AbstractGenerator
        @test B.product(p) === p && expand(p) === p
        @test ProductGenerator().regimes isa NoRegimes && isempty(ProductGenerator().blocks)
        @test B.with_regimes(p, Regimes(K = 3)) == ProductGenerator(Regimes(K = 3); RR = Rain(), TX = Temperature())
        @test_throws ArgumentError ProductGenerator(1; RR = Rain())
        @test_throws ArgumentError ProductGenerator(; RR = 1)
        @test_throws ArgumentError ProductGenerator(; RR = Rain, TX = Temperature())
        @test_throws ArgumentError ProductGenerator(; estimation = :joint, RR = Rain())

        @test SWGC.capabilities(p) == (regimes = true,)
        @test SWGC.capabilities(ProductGenerator(; RR = Rain())) == (regimes = false,)
        @test SWGC.regime_source(p) == Regimes(K = 2) && SWGC.regime_source(ProductGenerator()) isa NoRegimes
        @test SWGC.requested_variables(ProductGenerator(; TN = Difference(:TX), RR = Rain())) == [:TN, :RR, :TX]
        @test SWGC.likelihood_kind(ProductGenerator(; RR = Rain(), TX = Temperature())) == :conditional
        @test SWGC.likelihood_kind(ProductGenerator(Regimes(K = 2); RR = Rain())) == :plugin
        @test SWGC.likelihood_kind(ProductGenerator(frozen; RR = Rain())) == :plugin
        @test SWGC.likelihood_kind(ProductGenerator(; RR = Rain(), TX = BareBlock())) == :none
        @test SWGC.likelihood_kind(ProductGenerator(Regimes(K = 2); RR = BareBlock())) == :none
    end

    @testset "dependency order" begin
        p = ProductGenerator(; TN = Difference(:TX), TX = Temperature(), RR = Rain())
        @test B._block_order(p) == [:TX, :TN, :RR]
        @test B._block_order(ProductGenerator(; RR = Rain(), TX = Temperature(), TN = Difference(:TX))) == [:RR, :TX, :TN]
        r = resolve(p)
        @test r isa ProductGenerator && keys(r.blocks) == (:TN, :TX, :RR)
        @test SWGC.resolve(p, wd) === p
        @test SWGC.resolve(ToyLike(), wd) isa ToyLike

        err = try resolve(ProductGenerator(; TX = Difference(:TN), TN = Difference(:TX))); nothing catch e; e end
        @test err isa ArgumentError && occursin("cycle", err.msg) && occursin("TX", err.msg) && occursin("TN", err.msg)
        err = try resolve(ProductGenerator(; TN = Difference(:TN))); nothing catch e; e end
        @test err isa ArgumentError && occursin("cycle", err.msg) && occursin("TN -> TN", err.msg)
        err = try resolve(ProductGenerator(; TN = Difference(:QQ))); nothing catch e; e end
        @test err isa ArgumentError && occursin("needs QQ", err.msg) && occursin("no block produces", err.msg)
        err = try resolve(ProductGenerator(; RR = Rain(), TN = Difference(:RR))); nothing catch e; e end
        @test err isa ArgumentError && occursin("innovations of RR", err.msg)
        err = try resolve(ProductGenerator(; RR = Rain(amount = nothing), QQ = Rain(amount = nothing))); nothing catch e; e end
        @test err isa ArgumentError && occursin("RO", err.msg) && occursin("unique", err.msg)
        err = try resolve(ProductGenerator(; WIND = Temperature())); nothing catch e; e end
        @test err isa ArgumentError && occursin("no column WIND", err.msg)
        @test_throws ArgumentError resolve(ProductGenerator())
        # a Rain without amounts outputs :RO, which is not a data variable
        @test resolve(ProductGenerator(; RR = Rain(amount = nothing))) isa ProductGenerator
        # the same block name cannot appear twice by construction; both outputs of a block are listed once
        @test B.outputs(Rain(amount = nothing), :RR) == (:RO,)
    end

    @testset "regimes need rain" begin
        err = try resolve(ProductGenerator(Regimes(K = 2); TX = Temperature())); nothing catch e; e end
        @test err isa ArgumentError && occursin("exactly one Rain", err.msg) && occursin("NoRegimes()", err.msg)
        err = try resolve(ProductGenerator(Regimes(K = 2); RR = Rain(), QQ = Rain())); nothing catch e; e end
        @test err isa ArgumentError && occursin("exactly one Rain", err.msg) && occursin("found 2", err.msg)
        @test resolve(ProductGenerator(Regimes(K = 2); RR = Rain(), TX = Temperature())) isa ProductGenerator
        # frozen and absent regimes take any number of Rain blocks
        @test resolve(ProductGenerator(frozen; TX = Temperature())) isa ProductGenerator
        @test resolve(ProductGenerator(NoRegimes(); RR = Rain(), QQ = Rain())) isa ProductGenerator
        @test_throws ArgumentError resolve(ProductGenerator(Regimes(K = 2, ref_station = 4); RR = Rain()))
        @test resolve(ProductGenerator(Regimes(K = 2, ref_station = 3); RR = Rain())) isa ProductGenerator
    end

    @testset "independent = :last" begin
        last_group(p, name) = getproperty(resolve(p).blocks, name).copula.independent
        @test last_group(ProductGenerator(Regimes(K = 3); RR = Rain()), :RR) == (3,)
        @test last_group(ProductGenerator(frozen; RR = Rain()), :RR) == (2,)
        @test last_group(ProductGenerator(NoRegimes(); RR = Rain()), :RR) == ()
        @test last_group(ProductGenerator(Regimes(K = 2:4); RR = Rain()), :RR) === :last
        @test last_group(ProductGenerator(Regimes(K = 4); RR = Rain(copula = MultisiteGaussian(independent = (1,)))), :RR) == (1,)
        @test last_group(ProductGenerator(Regimes(K = 4); RR = Rain(), TX = Temperature(copula = MultisiteGaussian(independent = :last))), :TX) == (4,)
        @test last_group(ProductGenerator(Regimes(K = 4); RR = Rain(), TX = Temperature()), :TX) == ()
        @test resolve(ProductGenerator(Regimes(K = 3); RR = Rain(copula = nothing))).blocks.RR.copula === nothing
        # the spec itself is left as written
        p = ProductGenerator(Regimes(K = 3); RR = Rain())
        resolve(p)
        @test p.blocks.RR.copula.independent === :last
        # other fields are kept
        r = resolve(ProductGenerator(Regimes(K = 3); RR = Rain(occurrence = Occurrence(memory = 2), amount = Mixture(Gamma, 2))))
        @test r.blocks.RR.occurrence.memory == 2 && r.blocks.RR.amount == Mixture(Gamma, 2)
    end

    @testset "additional_loss and the occurrence copula at resolve" begin
        err = try resolve(ProductGenerator(Regimes(K = 2:3, additional_loss = identity); RR = Rain())); nothing catch e; e end
        @test err isa ArgumentError && occursin("additional_loss", err.msg)
        @test resolve(ProductGenerator(Regimes(K = 3, additional_loss = identity); RR = Rain())) isa ProductGenerator
        @test resolve(ProductGenerator(Regimes(K = 2:3); RR = Rain())) isa ProductGenerator

        mm = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 100))
        wgen_rain = Rain(occurrence = Occurrence(season = Monthly(), copula = mm), amount = nothing, copula = nothing)
        @test resolve(ProductGenerator(NoRegimes(); RR = wgen_rain)) isa ProductGenerator
        @test_throws ArgumentError resolve(ProductGenerator(Regimes(K = 2); RR = wgen_rain))
        @test_throws ArgumentError resolve(ProductGenerator(frozen; RR = wgen_rain))
    end

    @testset "fitted objects" begin
        spec = ProductGenerator(Regimes(K = 2); RR = Rain(), TX = Temperature())
        g = manual_fit(spec, spec.blocks; K = 2, path = [1, 2, 2, 1, 2], source = Regimes(K = 2))
        fb = g[:TX]
        @test fb isa B.FittedBlock && fb.spec == Temperature() && fb.marker == 1 && fb.θ == (marker = 1,)
        @test fb.loglik == -10.0 && fb.dof == 2 && fb.nobs == 100
        @test :marker in propertynames(fb) && :spec in propertynames(fb)
        @test SWGC.component(g, :RR) === g[:RR]
        @test_throws ArgumentError SWGC.component(g, :QQ)
        @test SWGC.nregimes(g) == 2
        @test SWGC.simulated_variables(g) == [:RR, :TX]
        @test size(SWGC.transitions(g)) == (2, 2, 366)
        # the read-out is a copy: changing it leaves the matrices that the simulation reads as they were
        A = SWGC.transitions(g)
        A[1, 1, 1] = -1.0
        @test SWGC.params(g).regimes.A[1, 1, 1] != -1.0 && SWGC.transitions(g)[1, 1, 1] != -1.0
        @test SWGC.regime_model(g) === SWGC.params(g).regimes.hmm
        @test occursin("FittedBlock{Variable}: 2 parameters, 100 observations", sprint(show, MIME("text/plain"), fb))
        @test sprint(show, fb) == "FittedBlock{Variable}"
        @test SWGC.regime_source(g) == Regimes(K = 2)

        dry = ProductGenerator(; RR = Rain(amount = nothing), TX = Temperature())
        g1 = manual_fit(dry, dry.blocks)
        @test SWGC.nregimes(g1) === nothing
        @test SWGC.simulated_variables(g1) == [:RO, :TX]
        @test g1[:RO] === SWGC.params(g1).blocks.RR
        @test_throws ArgumentError g1[:RR]
        @test_throws ArgumentError SWGC.transitions(g1)
        @test_throws ArgumentError SWGC.regime_model(g1)

        @test SWGC.bic(g1) == -2 * -100.0 + 10 * log(1000)
        @test SWGC.aic(g1) == -2 * -100.0 + 2 * 10
        @test SWGC.aicc(g1) ≈ SWGC.aic(g1) + 2 * 10 * 11 / (1000 - 10 - 1)
        @test SWGC.bic(g1; by = :block) isa NamedTuple && keys(SWGC.bic(g1; by = :block)) == (:RR, :TX)
        @test_throws ArgumentError SWGC.bic(g1; by = :other)
    end

    @testset "information criteria are refused with additional_loss" begin
        spec = ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(additional_loss = identity)), TX = Temperature())
        g = manual_fit(spec, spec.blocks; history = (additional_loss = true,))
        for f in (SWGC.bic, SWGC.aic, SWGC.aicc, g -> SWGC.bic(g; by = :block), g -> SWGC.aic(g; by = :block))
            err = try f(g); nothing catch e; e end
            @test err isa ArgumentError && occursin("additional_loss", err.msg) && occursin("blocks: RR", err.msg)
        end
        @test SWGC.loglikelihood(g) == -100.0

        rspec = ProductGenerator(Regimes(K = 2, additional_loss = identity); RR = Rain(), TX = Temperature(additional_loss = identity))
        gr = manual_fit(rspec, rspec.blocks; K = 2, history = (additional_loss = true,), source = rspec.regimes)
        err = try SWGC.bic(gr); nothing catch e; e end
        @test err isa ArgumentError && occursin("blocks: regimes, TX", err.msg)
        # without the flag in the history nothing is refused
        @test SWGC.bic(manual_fit(spec, spec.blocks; history = (additional_loss = false,))) isa Float64
    end
end
