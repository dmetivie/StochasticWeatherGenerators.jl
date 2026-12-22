# L1: the fitted parameters of RegimeHMM against the legacy fixtures, with the true regimes of the data.

@testset "L1: RegimeHMM against the legacy fixtures" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    N = length(z)
    dts = collect(dates(wd))
    n2t = [SWGC.period_index(SWGC.Leap366(), d) for d in dts]
    g = fixture_fit()

    @testset "the resolved class and the regimes" begin
        s = SWGC.spec(g)
        @test s isa RegimeHMM && keys(s.blocks) == (:RR, :TX, :TN, :QQ, :ETPP)
        @test s.blocks.RR == Rain()
        @test s.blocks.TX == Temperature() && s.blocks.TN == Difference(:TX)
        @test s.blocks.QQ == Variable(Normal; clip = 0.0) && s.blocks.ETPP == Variable(Normal; clip = 0.0)
        @test SWGC.nregimes(g) == 2 && SWGC.nobs(g) == N && SWGC.dates(g) == dts
        @test SWGC.decode(g).regime == z
        @test SWGC.transitions(g) == SPSM.curve(fixture_hmm(), :A)
        @test SWGC.simulated_variables(g) == [:RR, :TX, :TN, :QQ, :ETPP]
        @test SWGC.capabilities(g) == (regimes = true,)
        # the resolved algorithm: frozen regimes take no estimator, the other parts their defaults
        a = SWGC.fitalgorithm(g)
        @test a isa TwoStage && a.regimes === nothing && a.decode == Viterbi()
        @test a.blocks.RR.occurrence == OccurrenceFit(from = :data) && a.blocks.RR.dependence == PairwiseRank()
        @test a.blocks.TX == (dynamics = AR1Fit(), dependence = PearsonResiduals()) && a.blocks.TN isa MaximumLikelihood
    end

    @testset "rain occurrence" begin
        θ = g[:RR]
        ref = readfix("rain_occurrence.json")
        θB = permutedims(nestedarray(ref["theta"]), (2, 1, 3, 4))   # K × station × h × coefficient
        @test θ.occurrence isa B.PeriodicOccurrenceParams && !θ.occurrence.reused
        @test isapprox(B._hmm_coefs(θ.occurrence.model).B, θB; rtol = 1e-6, atol = 1e-8)
        @test isapprox(θ.occurrence.P, fixture_pcurves(); rtol = 1e-6)
        @test θ.occurrence.nobs == 3 * (N - 1) && θ.occurrence.dof == 2 * 3 * 2 * 3
        RO = Float64.(wd[:RR] .> 0)
        @test θ.occurrence.pwet ≈ vec(mean(RO[:, 2:end]; dims = 2))
    end

    @testset "rain amounts" begin
        θ = g[:RR]
        ref = readfix("rain_amounts.json")
        w, sc = fixture_amount_curves()
        @test isapprox(θ.expmix[1], w; rtol = 1e-4) && isapprox(θ.expmix[2], sc; rtol = 1e-4)
        for s in 1:3, k in 1:2
            c = SPSM.coef(θ.amounts[s, k])
            @test isapprox(vec(c.α), Float64.(ref["alpha"][s][k]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.Y[1:3], Float64.(ref["components"][s][k][1]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.Y[4:6], Float64.(ref["components"][s][k][2]); rtol = 1e-4, atol = 1e-6)
        end
        @test isapprox(θ.amount_loglik, sum(sum(Float64.(ref["loglikelihood"][s])) for s in 1:3); rtol = 1e-4)
    end

    @testset "rain dependence" begin
        cop = g[:RR].dependence
        ref = readfix("rain_cov.json")
        RR = Float64.(wd[:RR])
        cors, covs = nestedarray(ref["cor_RR"]), nestedarray(ref["cov_RR"])
        for k in 1:2
            @test isapprox(cop.estimated[k], cors[k, :, :]; rtol = 1e-8)
            s = [std(RR[j, [n for n in 1:N if z[n] == k && RR[j, n] > 0]]) for j in 1:3]
            @test isapprox(cop.estimated[k] .* (s * transpose(s)), covs[k, :, :]; rtol = 1e-8)
            @test SWGC.correlation(g, :RR; regime = k) == cop.used[k]
        end
        # the driest regime is independent
        @test cop.by === :regime && cop.independent == (2,)
        @test cop.used[2] == Matrix(1.0I, 3, 3) && cop.used[1] == cop.estimated[1]
        @test_throws ArgumentError SWGC.correlation(g, :RR)
    end

    @testset "AR(1) of TX, QQ and ETPP" begin
        covfix = readfix("ar1_cov.json")["cov"]
        ref = readfix("ar1.json")
        for (iv, v) in enumerate((:TX, :QQ, :ETPP))
            θ = g[v]
            μ, ρ, σ = fixture_ar1_curves(String(v))
            @test isapprox(θ.μ, μ; rtol = 1e-4, atol = 1e-6) && isapprox(θ.ρ, ρ; rtol = 1e-4, atol = 1e-6)
            @test isapprox(θ.σ, σ; rtol = 1e-4)
            for s in 1:3, k in 1:2
                c = SPSM.coef(θ.models[s])
                @test isapprox(c.μ[:, k], Float64.(ref["mu"][iv][s][k]); rtol = 1e-4, atol = 1e-6)
                @test isapprox(c.ρ[:, k], Float64.(ref["rho"][iv][s][k]); rtol = 1e-4, atol = 1e-6)
                @test isapprox(c.σ[:, k], Float64.(ref["sigma"][iv][s][k]); rtol = 1e-4, atol = 1e-6)
            end
            @test θ.clip === (v === :TX ? nothing : 0.0)
            @test θ.nobs == 3 * (N - 1) && θ.dof == 3 * 18

            # the legacy residuals (with the zero first column) of the fixture curves
            X = Float64.(wd[v])
            εl, _ = B._ar1_residuals(μ, ρ, σ, X, nothing, z, n2t)
            for k in 1:2
                @test isapprox(cov(permutedims(εl[:, findall(==(k), z)])), nestedarray(covfix[iv])[k, :, :]; rtol = 1e-10)
            end
            # the fitted residuals agree to the precision of the fit, and the stored correlation drops the first day
            εf, _ = B._ar1_residuals(θ.μ, θ.ρ, θ.σ, X, nothing, z, n2t)
            for k in 1:2
                @test isapprox(cov(permutedims(εf[:, findall(==(k), z)])), nestedarray(covfix[iv])[k, :, :]; rtol = 1e-4)
                S = cov(permutedims(εf[:, [n for n in findall(==(k), z) if n > 1]]))
                @test isapprox(θ.dependence.estimated[k], S ./ sqrt.(diag(S) * transpose(diag(S))); rtol = 1e-12)
                @test SWGC.correlation(g, v; regime = k) == θ.dependence.used[k]
            end
        end
    end

    @testset "TX with one regime" begin
        g1 = fit(RegimeHMM(regimes = NoRegimes(), TX = Temperature(dependence = nothing), others = :ignore), wd;
            solver = LBFGS(), seed = 1, verbose = false)
        θ = g1[:TX]
        μ, ρ, σ = fixture_ar1_curves("TX_no_z"; K = 1, D = 1)
        @test SWGC.nregimes(g1) === nothing && size(θ.μ) == (1, 366, 3) && θ.dependence === nothing
        @test isapprox(θ.μ[:, :, 1], μ[:, :, 1]; rtol = 1e-4, atol = 1e-6)
        @test isapprox(θ.ρ[:, :, 1], ρ[:, :, 1]; rtol = 1e-4, atol = 1e-6)
        @test isapprox(θ.σ[:, :, 1], σ[:, :, 1]; rtol = 1e-4)
    end

    @testset "TN as the difference to TX" begin
        θ = g[:TN]
        tn, cr = readfix("tn.json"), readfix("cor_txtn.json")
        α, scale, ρ = fixture_tn_curves()
        for s in 1:3, k in 1:2
            c = SPSM.coef(θ.marginals[s])
            @test isapprox(c.α[:, k], Float64.(tn["alpha"][s][k]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.θ[:, k], Float64.(tn["theta"][s][k]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(θ.u[:, k, s], Float64.(cr["u"][s][k]); rtol = 1e-4, atol = 1e-5)
        end
        @test isapprox(θ.shape, α; rtol = 1e-4) && isapprox(θ.scale, scale; rtol = 1e-4)
        @test isapprox(θ.ρ, ρ; rtol = 1e-4, atol = 1e-5)
        @test θ.nobs == 3 * N && θ.dof == 3 * 12
        # the same through the read-outs
        @test curve(g, :TN, :ρ; station = 2, regime = 1) == θ.ρ[1, :, 2]
    end

    @testset "the likelihood bookkeeping" begin
        info = SWGC.fitinfo(g)
        parts = [g[v] for v in (:RR, :TX, :TN, :QQ, :ETPP)]
        @test info.nobs == N && keys(info.likelihood) == (:RR, :TX, :TN, :QQ, :ETPP)
        @test SWGC.loglikelihood(g) ≈ sum(fb.loglik for fb in parts)
        @test SWGC.dof(g) == sum(fb.dof for fb in parts)
        by = SWGC.bic(g; by = :components)
        @test SWGC.bic(g) ≈ sum(by)
        @test keys(by) == (:RR, :TX, :TN, :QQ, :ETPP)
        @test by.TX ≈ -2 * g[:TX].loglik + g[:TX].dof * log(g[:TX].nobs)
    end

    @testset "the learned regimes through RegimeHMM" begin
        ref = readfix("hmm_occurrence.json")
        spec = RegimeHMM(K = 2, RR = Rain(amount = nothing, dependence = nothing), others = :ignore)
        alg = TwoStage(regimes = BaumWelch(init = fixture_hmm("init"), maxiter = 1000, tol = 1e-8, robust = true))
        gl = fit(spec, wd, alg; solver = LBFGS(), seed = 1, verbose = false)
        c = B._hmm_coefs(SWGC.regime_model(gl))
        @test isapprox(c.A, nestedarray(ref["theta_A"]); rtol = 1e-6, atol = 1e-8)
        @test isapprox(c.B, nestedarray(ref["theta_B"]); rtol = 1e-6, atol = 1e-8)
        @test SWGC.decode(gl).regime == CSV.File(joinpath(FIX, "hmm_viterbi.csv")).z_hat
        @test SWGC.nobs(gl) == N - 1 && SWGC.dates(gl) == dts[2:end]
        @test gl[:RO].occurrence.reused
        # the fitted spec holds the learned K
        @test SWGC.spec(gl).regimes.K == 2
    end
end
