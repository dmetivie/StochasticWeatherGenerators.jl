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
        tx = Temperature(dependence = nothing)
        ctx(loss = nothing) = B.FitContext(wd; name = :TX, z, K = 2, solver = LBFGS(),
            estimator = B._resolve_estimator(tx, AR1Fit(additional_loss = loss), "TX"))
        plain = B.fit_block(tx, ctx())
        roughness(A) = sum(abs2, A .- circshift(A, (0, -1, 0)))

        @testset "ridge and curve penalties act on the AR(1)" begin
            ridge = B.fit_block(tx, ctx(SPSM.RidgePenalty(1.0)))
            @test !isapprox(ridge.μ, plain.μ; rtol = 1e-6)
            @test sum(abs2, SPSM.coef(ridge.models[1])) < sum(abs2, SPSM.coef(plain.models[1]))
            curve10 = B.fit_block(tx, ctx(SPSM.CurvePenalty(10.0)))
            @test roughness(curve10.ρ) < roughness(plain.ρ) && roughness(curve10.σ) < roughness(plain.σ)
            @test B.is_penalized(tx, (dynamics = AR1Fit(additional_loss = SPSM.RidgePenalty(1.0)), dependence = nothing))
        end

        @testset "a user loss sees the subproblem" begin
            seen = Set{Any}()
            f(phi, θ, p) = (push!(seen, (p.part, p.T, p.index)); 0.0)
            zero_loss = B.fit_block(tx, ctx(f))
            @test (:AR, 366) in Set((a, b) for (a, b, _) in seen)
            for s in 1:3
                @test SPSM.coef(zero_loss.models[s]) == SPSM.coef(plain.models[s])
            end
        end

        @testset "the information criteria are refused, per block and for the regimes" begin
            ridge = SPSM.RidgePenalty(1.0)
            rain0 = Rain(amount = nothing, dependence = nothing)
            cases = [
                "RR occurrence" => (ProductGenerator(frozen; RR = rain0),
                    TwoStage(RR = OccurrenceFit(from = :data, additional_loss = ridge))),
                "RR amount" => (ProductGenerator(frozen; RR = Rain(dependence = nothing)),
                    TwoStage(RR = (occurrence = OccurrenceFit(from = :data),
                        amount = MixtureEM(maxiter = 30, tol = 1e-3, additional_loss = ridge)))),
                "TX" => (ProductGenerator(frozen; TX = tx), TwoStage(TX = AR1Fit(additional_loss = ridge))),
                "TN" => (ProductGenerator(frozen; TX = tx, TN = Difference(:TX)),
                    TwoStage(TN = MaximumLikelihood(additional_loss = ridge))),
                "regimes" => (ProductGenerator(Regimes(K = 2); RR = rain0),
                    TwoStage(regimes = BaumWelch(init = hmm, maxiter = 5, additional_loss = ridge))),
            ]
            for (label, (spec, alg)) in cases
                g = SWGC.fit(spec, wd, alg; solver = LBFGS(), seed = 1, verbose = false)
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
            # shrinkage of a seasonal amount penalizes its term, an unpenalized tree none
            spl = Rain(amount = Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 1); at = 1.0), dependence = nothing)
            g = SWGC.fit(ProductGenerator(frozen; RR = spl), wd, TwoStage(RR = (amount = (tail = MaximumLikelihood(
                    init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 50, pooled_maxiters = 50,
                    shrinkage = Shrink(0.5)),),)); solver = LBFGS(), seed = 1, verbose = false)
            @test SWGC.fitinfo(g).likelihood.RR.penalized
            g0 = SWGC.fit(ProductGenerator(frozen; RR = rain0, TX = tx), wd; solver = LBFGS(), seed = 1, verbose = false)
            @test !any(t -> t.penalized, SWGC.fitinfo(g0).likelihood) && isfinite(SWGC.bic(g0))
        end

        @testset "persistence of the helpers and of a user function" begin
            for h in (SPSM.RidgePenalty(1.0), SPSM.DifferencePenalty(2.0; order = 2, cyclic = true), SPSM.CurvePenalty(10.0; order = 2))
                g = SWGC.fit(ProductGenerator(frozen; TX = tx), wd, TwoStage(TX = AR1Fit(additional_loss = h));
                    solver = LBFGS(), seed = 1, verbose = false)
                io = IOBuffer()
                SWGC.save_generator(io, g)
                g2 = SWGC.load_generator(IOBuffer(take!(io)))
                @test SWGC.spec(g2) == SWGC.spec(g) && SWGC.fitalgorithm(g2).blocks.TX.dynamics.additional_loss == h
                @test SWGC.fitinfo(g2).likelihood.TX.penalized
                @test_throws ArgumentError SWGC.bic(g2)
            end
            f(phi, θ, p) = 0.0
            g = SWGC.fit(ProductGenerator(frozen; TX = tx), wd, TwoStage(TX = AR1Fit(additional_loss = f));
                solver = LBFGS(), seed = 1, verbose = false)
            io = IOBuffer()
            err = try SWGC.save_generator(io, g); nothing catch e; e end
            @test err isa ArgumentError && occursin("user additional_loss function cannot be saved", err.msg) && position(io) == 0
        end

        @testset "reserved combinations" begin
            monthly = ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(season = Monthly()), amount = nothing,
                dependence = nothing))
            err = try SWGC.fit(monthly, wd, TwoStage(RR = OccurrenceFit(additional_loss = SPSM.RidgePenalty(1.0)));
                solver = LBFGS(), seed = 1, verbose = false); nothing catch e; e end
            @test err isa ArgumentError && occursin("Monthly", err.msg)
        end
    end
end
