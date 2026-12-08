# Fits of the spliced amounts: the mirror of the paper code (rain_margins.jl), the Seasonal tail and the Rain block.

# the objective and solver of `fit_egpd` of the paper code, written out with the pieces of SPSM it uses
function paper_fit_egpd(y, t, θ0, T; maxiters, penalty = 0.1, reference = θ0, shrinkage = 0.0)
    family = B.egpd_family(T, (length(θ0) ÷ 3 - 1) ÷ 2)
    design = SPSM.PeriodicDesign(family.spec, 1:T)
    groups = SPSM.group_by_time(t, T)
    nll = SPSM.PeriodicNLL(family, design, y, groups)
    w = length.(groups) ./ max(length(y), 1)
    Xκ = design.designs[SPSM.blockindex(family.spec, :κ)]
    ηκ = Vector{float(eltype(θ0))}(undef, size(Xκ, 1))
    loss(θ, _) = nll(θ) + B._κ_penalty(ηκ, Xκ, SPSM.coefs(family.spec, θ, :κ), w, penalty) +
                 sum(shrinkage .* abs2.(θ .- reference))
    return SPSM.fit_loss_optim(loss, y, θ0; solver = NelderMead(), adtype = NoAD(), solve_kwargs = (; maxiters))
end

# the least squares fit of the earlier paper code for the probability of the small amounts
function paper_small_probability(r, t, T, degree, b)
    p = [count(i -> r[i] <= b, days) / length(days) for days in SPSM.group_by_time(t, T)]
    keep = findall(x -> 0 < x < 1, p)
    return SPSM.design_matrix(SPSM.TrigBasis(T, degree), keep) \ B.logit.(p[keep])
end

# `fit_small_rain_probability` of the paper code (d025421), verbatim
function paper_small_rain_probability(r, t, T, degree; b, reference = zeros(2degree + 1), shrinkage = 0.0)
    trials, small = zeros(T), zeros(T)
    for (rᵢ, tᵢ) in zip(r, t)
        trials[tᵢ] += 1
        small[tᵢ] += rᵢ ≤ b
    end
    days = findall(>(0), trials)
    X, m, c = SPSM.design_matrix(SPSM.TrigBasis(T, degree), days), trials[days], small[days]
    objective(θ) = sum(m .* B.log1pexp.(X * θ) .- c .* (X * θ)) + shrinkage * sum(abs2, θ .- reference)
    θ = float.(collect(reference))
    for _ in 1:200
        p = B.logistic.(X * θ)
        gradient = X' * (m .* p .- c) .+ 2shrinkage .* (θ .- reference)
        hessian = X' * (X .* (m .* p .* (1 .- p))) + (2shrinkage + 1e-10) * I
        Δ = hessian \ gradient
        step, current = 1.0, objective(θ)
        while objective(θ .- step .* Δ) > current && step > 1e-12
            step /= 2
        end
        θ .-= step .* Δ
        maximum(abs, step .* Δ) < 1e-10 && break
    end
    return θ
end

# excesses of an EGPD with constant parameters seen on random days
function egpd_sample(rng, n; κ = 1.3, σ = 4.0, ξ = 0.2, T = 366)
    return rand(rng, EGPD(κ, σ, ξ), n), rand(rng, 1:T, n)
end

@testset "spliced amounts: fits" begin
    T = 366

    @testset "the penalty of the paper code is the CurveTarget" begin
        rng = Random.Xoshiro(11)
        for degree in (0, 1, 2), trial in 1:3
            n = 2degree + 1
            family = B.egpd_family(T, degree)
            design = SPSM.PeriodicDesign(family.spec, 1:T)
            t = rand(rng, 1:T, 200)
            w = length.(SPSM.group_by_time(t, T)) ./ length(t)
            Xκ = design.designs[SPSM.blockindex(family.spec, :κ)]
            θ = 0.3 .* randn(rng, 3n)
            paper = B._κ_penalty(zeros(T), Xκ, SPSM.coefs(family.spec, θ, :κ), w, 0.1)
            # the curve of κ as SPSM hands it to an additional loss
            phi = (tt, c) -> (κ = exp.(Xκ[tt, :] * c.κ),)
            bound = B.bind_loss(CurveTarget(:κ; target = 1.0, scale = 0.1), t, T)
            @test bound(phi, (κ = SPSM.coefs(family.spec, θ, :κ),), (; T)) === paper
        end
    end

    @testset "fit_egpd is the Nelder-Mead fit of the paper code (D40)" begin
        y, t = egpd_sample(Random.Xoshiro(1), 120)
        θ0 = [0.0, log(5.0), B.logit(0.8)]
        ref = paper_fit_egpd(y, t, θ0, T; maxiters = 5000)
        u = B.fit_egpd(y, t, θ0, T; maxiters = 5000, solver = NelderMead())
        @test u == ref.u
        spec = Seasonal(EGPD; season = 0, solver = NelderMead(), maxiters = 5000,
            additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1))
        coef, info = B._fit_tail(spec, y, t, θ0, T; maxiters = 5000, solver = nothing)
        @test coef == ref.u && info.iterations == ref.stats.iterations && info.converged
        @test info.iterations < 5000
        # the shrinkage toward a reference, a number or one weight per coefficient, and through the tail of a spec
        θ1 = [0.0, 0.1, 0.0, log(5.0), 0.0, 0.0, B.logit(0.8), 0.0, 0.0]
        refθ = [0.1, 0.0, 0.0, log(4.0), 0.0, 0.0, B.logit(0.3), 0.0, 0.0]
        wts = [fill(1.0, 7); fill(11.0, 2)]
        for λ in (wts, 1.0)
            pref = paper_fit_egpd(y, t, θ1, T; maxiters = 5000, reference = refθ, shrinkage = λ)
            @test pref.stats.iterations < 5000
            @test B.fit_egpd(y, t, θ1, T; maxiters = 5000, solver = NelderMead(), reference = refθ, shrinkage = λ) == pref.u
        end
        spec1 = Seasonal(EGPD; season = 1, solver = NelderMead(), maxiters = 5000, pooled_maxiters = 100, shrinkage = 1.0,
            harmonic_shrinkage = (ξ = 10.0,), additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1))
        @test B._shrinkage_weights(spec1) == wts
        @test first(B._fit_tail(spec1, y, t, θ1, T; maxiters = 5000, solver = nothing, shrink = B._Shrinkage(wts, refθ))) ==
              paper_fit_egpd(y, t, θ1, T; maxiters = 5000, reference = refθ, shrinkage = wts).u
        # the objective of the SmoothDistribution is the average, so the tolerance of the stop rule follows the scale
        mean_scale = B._fit_tail(Seasonal(EGPD; season = 0, solver = NelderMead(), tolerance_scale = :mean,
            additional_loss = CurveTarget(:κ)), y, t, θ0, T; maxiters = 5000, solver = nothing)
        @test mean_scale[2].iterations <= info.iterations
        @test isapprox(mean_scale[1], coef; rtol = 0.05, atol = 0.05)
        # an explicit g_abstol is rescaled the same way
        looser = B._fit_tail(Seasonal(EGPD; season = 0, solver = NelderMead(), solve_kwargs = (g_abstol = 1e-4,),
            additional_loss = CurveTarget(:κ)), y, t, θ0, T; maxiters = 5000, solver = nothing)
        @test looser[2].iterations < info.iterations
    end

    @testset "the tail fit: starts, empty and tiny samples, refusals" begin
        m = Seasonal(EGPD; solver = NelderMead(), maxiters = 300, init = (κ = 1.0, σ = 5.0, ξ = 0.8))
        θ0 = B._init_coefficients(m)
        @test θ0 == [0.0, 0.0, 0.0, log(5.0), 0.0, 0.0, B.logit(0.8), 0.0, 0.0]
        # no excess: the start is kept; one excess is fitted; none of this throws
        c0, i0 = B._fit_tail(m, Float64[], Int[], θ0, T; maxiters = 300, solver = nothing)
        @test c0 == θ0 && c0 !== θ0 && i0 == (converged = true, iterations = 0)
        c1, _ = B._fit_tail(m, [2.5], [100], θ0, T; maxiters = 300, solver = nothing)
        @test length(c1) == 9 && all(isfinite, c1)
        # an explicit start, the zeros, other degrees per parameter
        @test B._init_coefficients(Seasonal(EGPD; init = collect(1.0:9.0))) == collect(1.0:9.0)
        @test B._init_coefficients(Seasonal(EGPD; season = 0)) == zeros(3)
        @test B._init_coefficients(Seasonal(EGPD; season = (κ = 0, σ = 1, ξ = 2), init = (κ = 2.0, σ = 3.0, ξ = 0.5))) ==
              [log(2.0), log(3.0), 0, 0, B.logit(0.5), 0, 0, 0, 0]
        @test_throws ArgumentError B._init_coefficients(Seasonal(EGPD; init = [1.0, 2.0]))
        # a derivative-free family needs a solver of its own
        err = try B._fit_tail(Seasonal(EGPD; season = 0), [2.5, 3.0], [1, 2], zeros(3), T; maxiters = 5, solver = LBFGS()) catch e e end
        @test err isa ArgumentError && occursin("derivative-free", err.msg)
        err = try B._fit_tail(Seasonal(EGPD; season = 0, solver = B.Unsaved("NelderMead()")), [2.5, 3.0], [1, 2], zeros(3), T;
            maxiters = 5, solver = LBFGS()) catch e e end
        @test err isa ArgumentError && occursin("not saved", err.msg) && occursin("NelderMead()", err.msg)
        # a family with a derivative takes the solver of the fit
        g = Seasonal(Gamma; season = 0, init = (α = 1.0, θ = 2.0), maxiters = 200)
        yg = rand(Random.Xoshiro(3), Gamma(2.0, 3.0), 300)
        cg, ig = B._fit_tail(g, yg, rand(Random.Xoshiro(4), 1:T, 300), B._init_coefficients(g), T; maxiters = 200, solver = LBFGS())
        @test ig.converged && isapprox(exp(cg[1]), 2.0; rtol = 0.3) && isapprox(exp(cg[2]), 3.0; rtol = 0.3)
    end

    @testset "the probability of the body" begin
        rng = Random.Xoshiro(5)
        t = rand(rng, 1:T, 4000)
        p(τ) = 0.4 + 0.2cos(2π * τ / T)
        r = [rand(rng) < p(τ) ? 0.5 : 2.0 for τ in t]
        c = B._fit_weight(LogitLeastSquares(), r, t, T, 1; at = 1.0)
        @test length(c) == 3
        @test c == paper_small_probability(r, t, T, 1, 1.0)
        # the paper code's fit is the maximum likelihood, by Newton's method
        cm = B._fit_weight(MaximumLikelihood(), r, t, T, 1; at = 1.0)
        @test cm == paper_small_rain_probability(r, t, T, 1; b = 1.0)
        @test B.fit_small_rain_probability(r, t, T, 1; b = 1.0) == cm
        # both logistic curves follow the true one
        X = SPSM.design_matrix(SPSM.TrigBasis(T, 1), 1:T)
        @test maximum(abs, B.logistic.(X * c) .- p.(1:T)) < 0.1 && maximum(abs, B.logistic.(X * cm) .- p.(1:T)) < 0.1
        # the score vanishes there (to the roundoff of the objective, where the line search of the paper stops), the
        # Bernoulli fit of SPSM finds it too, and so does Newton from another start
        Xt, y = SPSM.design_matrix(SPSM.TrigBasis(T, 1), t), Float64.(r .<= 1.0)
        @test maximum(abs, Xt' * (B.logistic.(Xt * cm) .- y)) < 1e-5
        m0 = SPSM.SmoothDistribution(Bernoulli, T; K = 1, season = 1, init = c)
        byhand = B._first(SPSM.fit_mle(m0, y; n2t = t, solver = LBFGS()))
        @test cm ≈ vec(SPSM.column(byhand.family.spec, SPSM.coef(byhand), 1)) rtol = 1e-5
        @test B._fit_weight(MaximumLikelihood(), r, t, T, 1; at = 1.0, reference = c) ≈ cm rtol = 1e-9
        # the shrinkage: the penalized score vanishes, the fit moves toward the reference, and a huge weight keeps it
        ref = [0.3, -0.2, 0.1]
        for λ in (0.5, 50.0)
            cs = B._fit_weight(MaximumLikelihood(), r, t, T, 1; at = 1.0, reference = ref, shrinkage = λ)
            @test cs == paper_small_rain_probability(r, t, T, 1; b = 1.0, reference = ref, shrinkage = λ)
            @test maximum(abs, Xt' * (B.logistic.(Xt * cs) .- y) .+ 2λ .* (cs .- ref)) < 1e-5
            @test sum(abs2, cs .- ref) < sum(abs2, cm .- ref)
        end
        @test B._fit_weight(MaximumLikelihood(), r, t, T, 1; at = 1.0, reference = ref, shrinkage = 1e12) ≈ ref atol = 1e-8
        # no period with amounts on both sides: a constant with a warning by least squares; by maximum likelihood the
        # maximum is at infinity, and Newton's steps stop at a probability of 0 or 1
        for (rr, expected) in ((fill(0.5, 50), 1.0), (fill(2.0, 50), 0.0))
            tt = rand(rng, 1:T, 50)
            cc = @test_logs (:warn, r"constant") B._fit_weight(LogitLeastSquares(), rr, tt, T, 2; at = 1.0)
            @test cc == [B.logit(clamp(expected, 1e-6, 1 - 1e-6)); zeros(4)]
            cm2 = @test_logs B._fit_weight(MaximumLikelihood(), rr, tt, T, 2; at = 1.0)
            @test all(isfinite, cm2) && cm2 == paper_small_rain_probability(rr, tt, T, 2; b = 1.0)
            @test maximum(abs, B.logistic.(SPSM.design_matrix(SPSM.TrigBasis(T, 2), tt) * cm2) .- expected) < 1e-8
        end
        # no amount at all
        c0 = @test_logs (:warn, r"constant") B._fit_weight(LogitLeastSquares(), Float64[], Int[], T, 1; at = 1.0)
        @test c0 == [0.0; zeros(2)]
        @test B._fit_weight(MaximumLikelihood(), Float64[], Int[], T, 1; at = 1.0) == zeros(3)
        @test B._fit_weight(MaximumLikelihood(), Float64[], Int[], T, 1; at = 1.0, reference = ref, shrinkage = 2.0) == ref
        # fewer usable days than coefficients still gives a least-squares fit
        c3 = B._fit_weight(LogitLeastSquares(), [0.5, 2.0, 0.5, 0.5, 2.0, 2.0], [10, 10, 20, 20, 30, 30], T, 2; at = 1.0)
        @test length(c3) == 5 && all(isfinite, c3)
    end

    @testset "the laws of the paper code" begin
        rng = Random.Xoshiro(6)
        K, D, n = 2, 3, 3
        σ = 0.3 .* randn(rng, K, D, n)
        σ[:, :, 1] .+= log(3.0)
        ξ = 0.2 .* randn(rng, K, D, n)
        ξ[:, :, 1] .-= 1.5
        θ = (p = 0.3 .* randn(rng, K, D, n), κ = 0.1 .* randn(rng, K, D, n), σ = σ, ξ = ξ)
        laws = B.rain_distributions(θ, T; a = 0.1, b = 1.0)
        @test size(laws) == (K, D, T) && eltype(laws) <: B.SplicedDistribution
        X = SPSM.design_matrix(SPSM.TrigBasis(T, 1), 1:T)
        for (k, s, t) in ((1, 1, 1), (2, 3, 60), (1, 2, 366), (2, 1, 200))
            pk = B.logistic(X[t, :]' * θ.p[k, s, :])
            κ, σ_, ξ_ = exp(X[t, :]' * θ.κ[k, s, :]), exp(X[t, :]' * θ.σ[k, s, :]), B.logistic(X[t, :]' * θ.ξ[k, s, :])
            d = laws[k, s, t]
            @test d.p ≈ pk rtol = 1e-12
            @test d.at == 1.0 && d.body == Uniform(0.1, 1.0)
            @test all(params(d.tail) .≈ (κ, σ_, ξ_))
            for r in (0.1, 0.55, 1.0, 1.5, 4.0, 20.0)
                @test cdf(d, r) ≈ (r <= 1.0 ? pk * (r - 0.1) / 0.9 : pk + (1 - pk) * cdf(EGPD(κ, σ_, ξ_), r - 1.0)) rtol = 1e-12
            end
        end
        @test B.MixedUniformEGPD(0.3, EGPD(1.0, 2.0, 0.1), 0.1, 1.0) ==
              B.SplicedDistribution(0.3, Uniform(0.1, 1.0), EGPD(1.0, 2.0, 0.1), 1.0)
        fam = B.egpd_family(T, 2)
        @test SPSM.paramnames(fam.spec) == (:κ, :σ, :ξ) && SPSM.ncoef(fam.spec) == 15
    end

    @testset "fit_rain_margins runs the cells in parallel and gives the serial result" begin
        rng = Random.Xoshiro(7)
        D, K, N = 2, 2, 3000
        z = rand(rng, 1:K, N)
        n2t = rand(rng, 1:T, N)
        R = zeros(D, N)
        for n in 1:N, s in 1:D
            R[s, n] = rand(rng) < 0.3 ? 0.0 : rand(rng) < 0.35 ? round(rand(rng, Uniform(0.1, 1.0)); digits = 1) :
                      1.0 + rand(rng, EGPD(1.2, 3.0 + 2z[n], 0.15))
        end
        θ0 = (κ = zeros(K, D, 1), σ = fill(log(5.0), K, D, 1), ξ = fill(B.logit(0.8), K, D, 1))
        θ = B.fit_rain_margins(R, z, n2t, θ0; T, a = 0.1, b = 1.0, maxiters = 400, solver = NelderMead())
        @test keys(θ) == (:p, :κ, :σ, :ξ) && all(size(v) == (K, D, 1) for v in values(θ))
        for k in 1:K, s in 1:D
            wet = filter(i -> R[s, i] >= 0.1, findall(==(k), z))
            r, t = R[s, wet], n2t[wet]
            @test θ.p[k, s, :] == B.fit_small_rain_probability(r, t, T, 0; b = 1.0)
            above = r .> 1.0
            u = B.fit_egpd(r[above] .- 1.0, t[above], [θ0.κ[k, s, :]; θ0.σ[k, s, :]; θ0.ξ[k, s, :]], T; maxiters = 400,
                solver = NelderMead())
            @test [θ.κ[k, s, 1], θ.σ[k, s, 1], θ.ξ[k, s, 1]] == u
        end
        # the fitted tail is close to the true one in the regime with the larger scale (σ = 7)
        @test isapprox(exp(θ.σ[2, 1, 1]), 7.0; rtol = 0.5)
    end
end
