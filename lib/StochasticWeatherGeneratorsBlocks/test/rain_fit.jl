# the fixture curves as arrays: P[k, s, h, t] and the exponential mixtures [c, t, k, s]
function fixture_pcurves()
    f = CSV.File(joinpath(FIX, "rain_occurrence_curves.csv"))
    P = zeros(2, 3, 2, 366)
    for r in f
        P[r.k, r.STAID, r.h, r.t] = r.p
    end
    return P
end
function fixture_amount_curves()
    f = CSV.File(joinpath(FIX, "rain_amounts_curves.csv"))
    w, sc = zeros(2, 366, 2, 3), zeros(2, 366, 2, 3)
    for r in f
        w[:, r.t, r.k, r.STAID] = [r.weight1, 1 - r.weight1]
        sc[:, r.t, r.k, r.STAID] = [r.scale1, r.scale2]
    end
    return w, sc
end

@testset "rain fits against the legacy fixtures (L1)" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    N = length(z)
    ctx = B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS())
    θ = B.fit_block(Rain(occurrence = Occurrence(from = :data)), ctx)
    @test θ isa B.RainParams && !θ.occurrence.reused && !θ.occurrence.delegate && !θ.occurrence.monthly

    @testset "occurrence" begin
        ref = readfix("rain_occurrence.json")
        θB = permutedims(nestedarray(ref["theta"]), (2, 1, 3, 4))   # K × site × h × coefficient
        @test isapprox(B._hmm_coefs(θ.occurrence.model).B, θB; rtol = 1e-6, atol = 1e-8)
        @test isapprox(θ.occurrence.P, fixture_pcurves(); rtol = 1e-6)
        @test size(θ.occurrence.P) == (2, 3, 2, 366) && θ.occurrence.dof == 2 * 3 * 2 * 3
        @test θ.occurrence.nobs == 3 * (N - 1) && θ.occurrence.thresholds === nothing && θ.occurrence.copula === nothing
        RO = Float64.(wd[:RR] .> 0)
        @test θ.occurrence.pwet ≈ vec(mean(RO[:, 2:end]; dims = 2))
        # the log-likelihood is the sum of the Bernoulli terms
        n2t = [SWGC.period_index(SWGC.Leap366(), d) for d in dates(wd)]
        pr(s, n) = θ.occurrence.P[z[n], s, 1 + Int(RO[s, n-1]), n2t[n]]
        ll = sum(log(RO[s, n] == 1 ? pr(s, n) : 1 - pr(s, n)) for n in 2:N, s in 1:3)
        @test θ.occurrence.loglik ≈ ll
    end

    @testset "amounts" begin
        ref = readfix("rain_amounts.json")
        w, sc = fixture_amount_curves()
        @test isapprox(θ.expmix[1], w; rtol = 1e-4) && isapprox(θ.expmix[2], sc; rtol = 1e-4)
        for s in 1:3, k in 1:2
            c = SPSM.coef(θ.amounts[s, k])
            @test isapprox(vec(c.α), Float64.(ref["alpha"][s][k]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.Y[1:3], Float64.(ref["components"][s][k][1]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.Y[4:6], Float64.(ref["components"][s][k][2]); rtol = 1e-4, atol = 1e-6)
        end
        @test θ.mixtures === nothing && θ.amount_dof == 2 * 3 * 9
        @test θ.amount_nobs == sum(1 for n in 2:N, s in 1:3 if wd[:RR][s, n] > 0)
        @test isapprox(θ.amount_loglik, sum(sum(Float64.(ref["loglikelihood"][s])) for s in 1:3); rtol = 1e-4)
        @test SWGC.loglikelihood(Rain(), θ) ≈ θ.occurrence.loglik + θ.amount_loglik
        @test B.nparams(Rain(), θ) == θ.occurrence.dof + θ.amount_dof
        # the cached laws are the mixtures of the model
        fb = B.FittedBlock(Rain(), θ, 0.0, 0, 0)
        mm = B.marginal(fb, 2, 1, 100)
        @test mm isa MixtureModel && probs(mm) ≈ w[:, 100, 1, 2] && scale.(components(mm)) ≈ θ.expmix[2][:, 100, 1, 2]
    end

    @testset "copula" begin
        ref = readfix("rain_cov.json")
        cop = θ.copula
        RR = Float64.(wd[:RR])
        cors, covs = nestedarray(ref["cor_RR"]), nestedarray(ref["cov_RR"])
        for k in 1:2
            @test isapprox(cop.estimated[k], cors[k, :, :]; rtol = 1e-8)
            s = [std(RR[j, [n for n in 1:N if z[n] == k && RR[j, n] > 0]]) for j in 1:3]
            @test isapprox(cop.estimated[k] .* (s * transpose(s)), covs[k, :, :]; rtol = 1e-8)
        end
        @test cop.by === :regime && cop.independent == (2,)      # `:last` is the driest regime
        @test cop.used[1] == cop.estimated[1] && cop.used[2] == Matrix(1.0I, 3, 3)
        @test all(C -> isposdef(C) && all(diag(C) .≈ 1), cop.estimated)
        θm = B.fit_block(Rain(occurrence = Occurrence(from = :data),
            copula = MultisiteGaussian(by = :month, estimator = PairwiseRank())), ctx)
        @test length(θm.copula.estimated) == 12 && θm.copula.independent == ()
        θp = B.fit_block(Rain(occurrence = Occurrence(from = :data), copula = MultisiteGaussian(by = :pooled)), ctx)
        @test length(θp.copula.estimated) == 1
        θn = B.fit_block(Rain(occurrence = Occurrence(from = :data), copula = nothing), ctx)
        @test θn.copula === nothing
    end

    @testset "block without amounts" begin
        θo = B.fit_block(Rain(occurrence = Occurrence(from = :data), amount = nothing, copula = nothing), ctx)
        @test θo.amounts === nothing && θo.expmix === nothing && θo.amount_loglik == 0.0
        @test isapprox(θo.occurrence.P, θ.occurrence.P)
    end
end

ranks(x) = invperm(sortperm(x))

@testset "PairwiseRank" begin
    rng = Random.Xoshiro(3)
    n = 3000
    Σ = [1.0 0.6 0.2; 0.6 1.0 0.5; 0.2 0.5 1.0]
    X = exp.((Matrix(cholesky(Σ).L * randn(rng, 3, n)) .+ 5) ./ 3)
    mask = trues(3, n)
    dep = MultisiteGaussian(estimator = PairwiseRank())
    C = only(B.fit_dependence(dep, PairwiseRank(), X, mask, [1:n]))
    @test isapprox(C, Σ; atol = 0.08) && isposdef(C) && all(diag(C) .≈ 1)
    # the rank correlation is mapped as 2 sin(π ρₛ / 6)
    ρs = cor(ranks(X[1, :]), ranks(X[2, :]))
    @test isapprox(only(B.fit_dependence(dep, PairwiseRank(), X[1:2, :], mask[1:2, :], [1:n]))[1, 2], 2sin(ρs * π / 6); atol = 1e-6)
    # groups of days
    Cs = B.fit_dependence(dep, PairwiseRank(), X, mask, [1:200, 201:n])
    @test length(Cs) == 2 && Cs[1] != Cs[2]
    # a pair without two joint observations: zero correlation with a warning
    m2 = copy(mask)
    m2[3, :] .= false
    m2[3, 1] = true
    @test_logs (:warn, r"fewer than two joint observations") begin
        C2 = only(B.fit_dependence(dep, PairwiseRank(), X, m2, [1:n]))
        @test abs(C2[3, 1]) < 0.3 && isposdef(C2)
    end
    Xc = copy(X)
    Xc[2, :] .= 1.0   # all ties: the rank correlation is undefined
    @test_logs (:warn, r"undefined rank correlation") begin
        C3 = only(B.fit_dependence(dep, PairwiseRank(), Xc, mask, [1:n]))
        @test isposdef(C3)
    end
    # a single station
    @test only(B.fit_dependence(dep, PairwiseRank(), X[1:1, :], mask[1:1, :], [1:n])) == ones(1, 1)
    @test_throws ArgumentError B.fit_dependence(dep, PairwiseRank(), X, mask, [1:n]; weights = ones(n))
    @test_throws DimensionMismatch B.fit_dependence(dep, PairwiseRank(), X, mask[1:2, :], [1:n])
end

@testset "exponential mixture quantile" begin
    for (w, θs) in (([0.4, 0.6], [3.0, 12.0]), ([0.9, 0.1], [0.5, 40.0]), ([1.0], [2.0]), ([0.2, 0.3, 0.5], [1.0, 5.0, 9.0]),
                    ([0.5, 0.5], [4.0, 4.0 + 1e-9]))
        mix = MixtureModel(Exponential.(θs), w)
        us = vcat(range(1e-4, 1 - 1e-4; length = 2000), [1e-12, 1e-8, 1 - 1e-8, 1 - 1e-12, 0.5])
        qs = [B._expmix_quantile(w, θs, u) for u in us]
        @test all(isfinite, qs)
        # Distributions bisects less precisely in the far tails: compare on the bulk, and check the tails on the laws
        bulk = findall(u -> 1e-6 < u < 1 - 1e-6, us)
        @test isapprox(qs[bulk], quantile.(Ref(mix), us[bulk]); rtol = 1e-10)
        lower, upper = findall(<(0.5), us), findall(>(0.5), us)
        @test isapprox(cdf.(Ref(mix), qs[lower]), us[lower]; rtol = 1e-9)
        @test isapprox(ccdf.(Ref(mix), qs[upper]), 1 .- us[upper]; rtol = 1e-9)
        @test B._quantile(mix, 0.3) == B._expmix_quantile(w, θs, 0.3)
    end
    @test B._expmix_quantile([0.4, 0.6], [3.0, 12.0], 0.0) > 0
    @test isfinite(B._expmix_quantile([0.4, 0.6], [3.0, 12.0], 1.0))
end
