# additional_loss goes to the SmoothPeriodicStatsModels fits; these tests need its helpers
if isdefined(SPSM, :RidgePenalty) && isdefined(SPSM, :CurvePenalty) && isdefined(SPSM, :DifferencePenalty)
    @testset "additional_loss" begin
        fd = fixture_data()
        wd, z = fd.wd, fd.z
        dts = collect(dates(wd))
        N = length(dts)
        ref = readfix("hmm_occurrence.json")
        hmm = SPSM.SmoothARPeriodicHMM(Float64.(ref["a"]), nestedarray(ref["theta_A"]), nestedarray(ref["theta_B"]), 366)
        frozen = Regimes(hmm, (DATE = dts, z = z); stations = ["1", "2", "3"])
        ctx = B.FitContext(wd; name = :TX, z, K = 2, solver = LBFGS())
        plain = B.fit_block(Temperature(copula = nothing), ctx)
        roughness(A) = sum(abs2, A .- circshift(A, (0, -1, 0)))

        @testset "ridge and curve penalties act on the AR(1)" begin
            ridge = B.fit_block(Temperature(copula = nothing, additional_loss = SPSM.RidgePenalty(1.0)), ctx)
            @test !isapprox(ridge.μ, plain.μ; rtol = 1e-6)
            @test sum(abs2, SPSM.coef(ridge.models[1])) < sum(abs2, SPSM.coef(plain.models[1]))
            curve10 = B.fit_block(Temperature(copula = nothing, additional_loss = SPSM.CurvePenalty(10.0)), ctx)
            @test roughness(curve10.ρ) < roughness(plain.ρ) && roughness(curve10.σ) < roughness(plain.σ)
            @test B.has_additional_loss(Temperature(additional_loss = SPSM.RidgePenalty(1.0)))
        end

        @testset "a user loss sees the subproblem" begin
            seen = Set{Any}()
            f(phi, θ, p) = (push!(seen, (p.part, p.T, p.index)); 0.0)
            zero_loss = B.fit_block(Temperature(copula = nothing, additional_loss = f), ctx)
            @test (:AR, 366) in Set((a, b) for (a, b, _) in seen)
            for s in 1:3
                @test SPSM.coef(zero_loss.models[s]) == SPSM.coef(plain.models[s])
            end
        end

        @testset "the information criteria are refused, per block and for the regimes" begin
            ridge = SPSM.RidgePenalty(1.0)
            em = (maxiter = 30, tol = 1e-3, robust = true)
            specs = [
                "RR occurrence" => ProductGenerator(frozen; RR = Rain(occurrence = Occurrence(from = :data, additional_loss = ridge),
                    amount = nothing, copula = nothing)),
                "RR amount" => ProductGenerator(frozen; RR = Rain(occurrence = Occurrence(from = :data), amount = Mixture(Exponential, 2;
                    additional_loss = ridge, em = em), copula = nothing)),
                "TX" => ProductGenerator(frozen; TX = Temperature(copula = nothing, additional_loss = ridge)),
                "TN" => ProductGenerator(frozen; TX = Temperature(copula = nothing), TN = Difference(:TX; additional_loss = ridge)),
                "regimes" => ProductGenerator(Regimes(K = 2, init = hmm, em = (maxiter = 5, tol = 1e-3, robust = true), additional_loss = ridge);
                    RR = Rain(amount = nothing, copula = nothing)),
            ]
            for (label, spec) in specs
                g = SWGC.fit(spec, wd; solver = LBFGS(), seed = 1, verbose = false)
                lt = SWGC.fitinfo(g).likelihood
                name = only(n for (n, t) in pairs(lt) if t.penalized)
                @test name === (label == "regimes" ? :regimes : Symbol(first(split(label))))
                for f in (SWGC.bic, SWGC.aic, SWGC.aicc)
                    err = try f(g; by = name); nothing catch e; e end
                    @test err isa ArgumentError && occursin("penalized fit of $name", err.msg)
                    @test_throws ArgumentError f(g)
                end
                @test isfinite(SWGC.loglikelihood(g; by = name))
            end
        end

        @testset "persistence of the helpers and of a user function" begin
            for h in (SPSM.RidgePenalty(1.0), SPSM.DifferencePenalty(2.0; order = 2, cyclic = true), SPSM.CurvePenalty(10.0; order = 2))
                g = SWGC.fit(ProductGenerator(frozen; TX = Temperature(copula = nothing, additional_loss = h)), wd;
                    solver = LBFGS(), seed = 1, verbose = false)
                io = IOBuffer()
                SWGC.save_generator(io, g)
                g2 = SWGC.load_generator(IOBuffer(take!(io)))
                @test SWGC.spec(g2) == SWGC.spec(g) && SWGC.spec(g2).blocks.TX.additional_loss == h
                @test SWGC.fitinfo(g2).likelihood.TX.penalized
                @test_throws ArgumentError SWGC.bic(g2)
            end
            f(phi, θ, p) = 0.0
            g = SWGC.fit(ProductGenerator(frozen; TX = Temperature(copula = nothing, additional_loss = f)), wd;
                solver = LBFGS(), seed = 1, verbose = false)
            io = IOBuffer()
            err = try SWGC.save_generator(io, g); nothing catch e; e end
            @test err isa ArgumentError && occursin("user additional_loss function cannot be saved", err.msg) && position(io) == 0
        end

        @testset "reserved combinations" begin
            @test_throws ArgumentError Occurrence(season = Monthly(), additional_loss = SPSM.RidgePenalty(1.0))
            wd1 = wd
            err = try SWGC.fit(ProductGenerator(Regimes(K = 2:3, additional_loss = SPSM.RidgePenalty(1.0)); RR = Rain()), wd1;
                solver = LBFGS(), seed = 1, verbose = false); nothing catch e; e end
            @test err isa ArgumentError && occursin("range of K", err.msg)
        end
    end
end
