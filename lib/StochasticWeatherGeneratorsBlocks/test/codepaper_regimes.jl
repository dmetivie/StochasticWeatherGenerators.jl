# The regimes of the codepaper: Blocks against the fixtures of the paper code (rows P1 and H1 to H5).

using LineSearches: BackTracking

@testset "codepaper regimes" begin
    cp = codepaper_data()
    T, K, D = 366, 2, 6
    h, Y, Ypast, n2t = cp.h, cp.Y, cp.Ypast, cp.n2t
    N = size(Y, 2)
    S5, S6 = cpfix("pdry.json"), cpfix("hmm.json")
    truth = cp.meta["truth"]
    coefs(d) = (a = haskey(d, "a") ? vec(fixarray(d["a"])) : nothing, A = fixarray(d["A"]), B = fixarray(d["B"]),
        R = haskey(d, "R") ? fixarray(d["R"]) : nothing)
    spatial_ref(d) = (c = coefs(d); B._new_spatial_hmm(c.a, c.A, c.B, c.R, T, h; QMC_m = 30, basis_A = SPSM.TrigBasis(T, 1),
        basis_B = SPSM.TrigBasis(T, 1), basis_R = SPSM.TrigBasis(T, 1)))

    @testset "P1: the dry probability of the true HMM" begin
        θA, θB, θR = fixarray(truth["thetaA"]), fixarray(truth["thetaB"]), fixarray(truth["thetaR"])
        hmm = SPSM.SmoothARPeriodicHMMSpatial(Float64.(truth["a"]), θA, θB, θR, T, h; QMC_m = 30)
        P = SPSM.curve(hmm, :p)
        @test size(P) == (K, D, 2, T)
        pd = B.dry_probability(Array{Float64}(P), [Ypast Y], 1, cp.z, n2t)
        ref = fixarray(S5["pdry"])
        @test pd ≈ ref rtol = 1e-14
        # the evaluated array of the paper code, and its mirror
        Bk = fixarray(S5["B"])
        @test permutedims(Array{Float64}(P), (1, 4, 2, 3)) ≈ Bk rtol = 1e-14
        @test B.dry_probability(Bk, cp.z, Y, Ypast, n2t) == ref
        @test B.dry_probability(Bk, cp.z, Y, Ypast, n2t) ≈ pd rtol = 1e-14
    end

    ss = coefs(S6["slices_start"])
    hmm0 = SPSM.SmoothARPeriodicHMM(ss.a, ss.A, ss.B, T)
    solver = LBFGS(linesearch = BackTracking())
    bw = BaumWelch(init = hmm0, maxiter = 10_000, tol = 1e-3, robust = true)
    sp = Spatial(range0 = 100.0, distances = h)
    regs = Regimes(K = K, order_by = :none, emission = sp)
    est(pair_fraction) = SpatialEM(; init = bw, QMC_m = 30, pair_fraction, maxiter = 20, maxiters_R = 100)
    est3 = est(0.3)
    rng3 = SWGC.stream(1, :fit, "regimes/K=2")
    out3 = B.fit_occurrences(rng3, regs, est3, Occurrence(), Y, Ypast, n2t, h, T; solver)

    @testset "H1: the independent HMM" begin
        ind = out3.independent
        c = B._hmm_coefs(ind.model)
        ref = coefs(S6["independent"])
        @test c.A ≈ ref.A rtol = 1e-6
        @test c.B ≈ ref.B rtol = 1e-6
        @test ind.history.iterations == S6["independent"]["iterations"]
        @test isapprox(SWGC.loglikelihood(ind), S6["independent"]["loglikelihood"]; rtol = 1e-8)
    end

    @testset "H2: the spatial start" begin
        ref_ind = coefs(S6["independent"])
        ind = SPSM.SmoothARPeriodicHMM(ss.a, ref_ind.A, ref_ind.B, T)
        start = B._spatial_start(ind, K, T, h, sp, est3, 1)
        ref = coefs(S6["spatial_start"])
        c = SPSM.coef(start)
        @test Array{Float64}(c.A) == ref.A && Array{Float64}(c.B) == ref.B && Array{Float64}(c.R) == ref.R
        @test start.stored.a == ref.a && start.stored.h == h && start.stored.QMC_m == 30
        # a range of another degree and another initial range
        sp2 = Spatial(range0 = 250.0, season = 2, distances = h)
        c2 = SPSM.coef(B._spatial_start(ind, K, T, h, sp2, est3, 2))
        @test Array{Float64}(c2.R) == [log(250.0) 0 0 0 0; log(250.0) 0 0 0 0]
    end

    # the tolerances of H3: curves, range, loglikelihood and the decoded path
    function compare_spatial(model, history, ref; label)
        refmodel = spatial_ref(ref)
        dA = maximum(abs, SPSM.curve(model, :A) .- SPSM.curve(refmodel, :A))
        dp = maximum(abs, SPSM.curve(model, :p) .- SPSM.curve(refmodel, :p))
        dR = maximum(abs, log.(SPSM.curve(model, :R)) .- log.(SPSM.curve(refmodel, :R)))
        dl = abs(B._loglik_history(history) - ref["loglikelihood"]) / abs(ref["loglikelihood"])
        @info "H3 $label" max_dA = dA max_dp = dp max_dlogR = dR relative_loglikelihood = dl iterations = (history.iterations, ref["iterations"]) best = (history.best_iteration, ref["best_iteration"])
        return (dA = dA, dp = dp, dR = dR, dl = dl)
    end
    viterbi_agreement(model, refpath) =
        mean(B._viterbi(model, Y, Ypast; n2t, rng = Random.Xoshiro(9)) .== Int.(vec(fixarray(refpath))))

    @testset "H3: the spatial EM, with no pair of sites inside the cutoff (pair_fraction = 0.3)" begin
        # the range M-step has no pair to fit: the ranges stay at their start, and the rest follows the paper code
        c = SPSM.coef(out3.spatial.model)
        @test Array{Float64}(c.R) == fixarray(S6["spatial_start"]["R"])
        @test Array{Float64}(coefs(S6["spatial"]).R) == Array{Float64}(c.R)
        d = compare_spatial(out3.spatial.model, out3.spatial.history, S6["spatial"]; label = "pair_fraction = 0.3")
        @test d.dA <= 0.05 && d.dp <= 0.05 && d.dR <= 0.25 && d.dl <= 0.01
        @test viterbi_agreement(out3.spatial.model, S6["viterbi"]) >= 0.95
    end

    @testset "H3: the spatial EM with pairs inside the cutoff (pair_fraction = 0.6)" begin
        out6 = B.fit_occurrences(SWGC.stream(1, :fit, "regimes/K=2"), regs, est(0.6), Occurrence(), Y, Ypast, n2t, h, T;
            solver)
        ref = S6["spatial_tdist06"]
        c = SPSM.coef(out6.spatial.model)
        start = fixarray(S6["spatial_start"]["R"])
        @test maximum(abs, Array{Float64}(c.R) .- start) > 0.3                  # the ranges move: R is fitted
        d = compare_spatial(out6.spatial.model, out6.spatial.history, ref; label = "pair_fraction = 0.6")
        @test d.dA <= 0.05 && d.dp <= 0.05 && d.dR <= 0.25 && d.dl <= 0.01
        @test viterbi_agreement(out6.spatial.model, S6["viterbi_tdist06"]) >= 0.95
        # the ranges of the regimes are in the order of the truth: larger in the wetter regime
        Rc = SPSM.curve(out6.spatial.model, :R)
        @test mean(Rc[1, :]) > mean(Rc[2, :])
    end

    @testset "H4: the fit is the calls of SPSM written out (wiring)" begin
        # the independent HMM was started from `init`, so nothing was drawn from the stream before the spatial EM
        ind = SPSM.fit(SPSM.SeasonalFit, hmm0, Y; n2t, past = (; Y = Ypast), solver, maxiter = 10_000, tol = 1e-3, robust = true)
        @test SPSM.coef(ind.model) == SPSM.coef(out3.independent.model)
        start = B._spatial_start(ind.model, K, T, h, sp, est3, 1)
        direct = SPSM.fit(SPSM.SeasonalFit, start, Y; n2t, past = (; Y = Ypast), solver, maxiter = 20, tol = 1e-3,
            robust = false, tdist = 0.3, QMC_E = 1, maxiters_R = 100, rng = SWGC.stream(1, :fit, "regimes/K=2"))
        @test SPSM.coef(direct.model) == SPSM.coef(out3.spatial.model)
        @test direct.history.logtots == out3.spatial.history.logtots
        @test direct.history.best_iteration == out3.spatial.history.best_iteration
    end

    @testset "H5: the Viterbi path of the reference HMM" begin
        refmodel = spatial_ref(S6["spatial"])
        ẑ = B._viterbi(refmodel, Y, Ypast; n2t, rng = Random.Xoshiro(9))
        refz = Int.(vec(fixarray(S6["viterbi"])))
        @test length(ẑ) == N && all(in(1:K), ẑ)
        @test mean(ẑ .== refz) >= 0.99
        # without a stream the quasi-Monte-Carlo points are drawn by SPSM itself
        @test mean(B._viterbi(refmodel, Y, Ypast; n2t) .== refz) >= 0.99
    end
end
