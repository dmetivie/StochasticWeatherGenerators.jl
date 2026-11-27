# Monthly occurrence tables and MomentMatching: the closed-form tables and the latent correlation of the occurrence chains.

@testset "monthly" begin
    fx = fixture_data()
    wd = fx.wd
    cal = SWGC.calendar(wd)
    n2t = SWGC.period_index.(Ref(cal), dates(wd))
    Y = Matrix{Bool}(wd[:RR] .> 0)
    D, N = size(Y)
    months_of_data = month.(dates(wd))
    quiet(f) = @test_logs min_level = Base.CoreLogging.Error f()

    # the counts of an order-`M` table by regime, station, month and lags (newest first), the slow way
    function naive_table(Yn, Ypast, z, n2t, M)
        wet = Dict{Any,Int}()
        tot = Dict{Any,Int}()
        for n in (Ypast === nothing ? M + 1 : 1):size(Yn, 2), s in 1:size(Yn, 1)
            lags = Tuple(n - i >= 1 ? Yn[s, n-i] : Ypast[s, size(Ypast, 2)+n-i] for i in 1:M)
            key = (z[n], s, B.month_of_index(n2t[n]), lags)
            tot[key] = get(tot, key, 0) + 1
            wet[key] = get(wet, key, 0) + Yn[s, n]
        end
        return wet, tot
    end
    state_index(lags) = 1 + sum((Int(l) << (length(lags) - i) for (i, l) in enumerate(lags)); init = 0)

    @testset "month_of_index follows the calendar" begin
        days = Date(2004, 1, 1):Day(1):Date(2004, 12, 31)
        @test [B.month_of_index(SWGC.period_index(cal, d)) for d in days] == month.(days)
        @test B.month_of_index(60) == 2     # 29 February
        @test B.month_of_index(61) == 3
        @test B.month_of_index(366) == 12
    end

    @testset "legacy counting equals the legacy fit_markov_chain" begin
        for (io, p) in enumerate((1, 4))
            w = readfix("wgen.json")["orders"][io]
            @test w["p"] == p
            P, tot = if p == 1
                @test_logs B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, p, :legacy)
            else
                @test_logs (:warn, r"never observed") B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, p, :legacy)
            end
            @test size(P) == (1, D, 2^p, 12) && size(tot) == size(P)
            P_leg = zeros(1, D, 2^p, 12)
            observed = zeros(1, D, 2^p, 12)
            for s in 1:D, m in 1:12, (si, state) in enumerate(w["states"])
                h = legacy_h(state)
                P_leg[1, s, h, m] = w["p_wet"][s][m][si]
                observed[1, s, h, m] = w["row_total"][s][m][si]
            end
            @test P == P_leg                       # ==, not ≈
            @test Float64.(tot .> 0) == observed   # the fixture's row_total is the row sum of the probabilities
            @test all(P[tot .== 0] .== 0)
            # a month of 6 years is one sequence of 186 days with 186 - p transitions
            @test sum(tot[1, 1, :, 1]) == count(==(1), months_of_data) - p
        end
    end

    @testset "legacy counting with the first days given as Ypast gives the same tables" begin
        for p in (1, 4)
            full = quiet(() -> B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, p, :legacy))
            split = quiet(() -> B._fit_monthly_table(Y[:, p+1:end], Y[:, 1:p], ones(Int, N - p), 1, n2t[p+1:end], p, :legacy))
            @test split == full
        end
        # days before the window come from the preceding period indices: 1 January is preceded by December
        Yb = [true false true true false false]
        P, tot = quiet(() -> B._fit_monthly_table(Yb, Yb[:, 1:2], ones(Int, 6), 1, [1, 2, 3, 4, 5, 6], 2, :legacy))
        @test sum(tot[:, :, :, 12]) == 0 && sum(tot[:, :, :, 1]) == 4
        P, tot = quiet(() -> B._fit_monthly_table(Yb, Yb[:, 5:6], ones(Int, 6), 1, [1, 2, 3, 4, 5, 6], 2, :legacy))
        @test sum(tot[:, :, :, 12]) == 0 && sum(tot[:, :, :, 1]) == 4
        @test_throws DimensionMismatch B._fit_monthly_table(Y, Y[1:1, 1:2], ones(Int, N), 1, n2t, 2, :legacy)
        @test_throws ArgumentError B._fit_monthly_table(Y, Y[:, 1:1], ones(Int, N), 1, n2t, 2, :legacy)
    end

    @testset "calendar counting matches a naive count" begin
        rng = Xoshiro(1)
        for M in (0, 1, 2, 4), K in (1, 3)
            Yr = rand(rng, Bool, 2, 800)
            z = rand(rng, 1:K, 800)
            t = mod1.(180 .+ (1:800), 366)         # the path crosses 29 February
            Yp = rand(rng, Bool, 2, M)
            for Ypast in (nothing, Yp)
                (Ypast === nothing || M > 0) || continue
                P, tot = quiet(() -> B._fit_monthly_table(Yr, Ypast, z, K, t, M, :calendar))
                wet, cnt = naive_table(Yr, Ypast, z, t, M)
                @test sum(tot) == sum(values(cnt))
                @test all(tot[k, s, state_index(lags), m] == c && P[k, s, state_index(lags), m] == wet[(k, s, m, lags)] / c
                          for ((k, s, m, lags), c) in cnt)
            end
        end
    end

    @testset "lags come from Ypast, the newest day last" begin
        t = [1, 2, 3]
        Y1 = [true false true]
        # memory 2, Ypast = [0 1] (older, newer): h = 1 + 2 newest + older
        P, tot = quiet(() -> B._fit_monthly_table(Y1, [false true], ones(Int, 3), 1, t, 2, :calendar))
        @test [tot[1, 1, h, 1] for h in 1:4] == [0, 1, 1, 1]
        @test P[1, 1, 3, 1] == 1.0 && P[1, 1, 4, 1] == 0.0 && P[1, 1, 2, 1] == 1.0
        # without Ypast the first `memory` days only serve as lags
        P, tot = quiet(() -> B._fit_monthly_table(Y1, nothing, ones(Int, 3), 1, t, 2, :calendar))
        @test sum(tot) == 1 && tot[1, 1, 2, 1] == 1 && P[1, 1, 2, 1] == 1.0
        @test_throws ArgumentError B._fit_monthly_table(Y1, fill(true, 1, 1), ones(Int, 3), 1, t, 2, :calendar)
        @test_throws DimensionMismatch B._fit_monthly_table(Y1, [true true; true true], ones(Int, 3), 1, t, 2, :calendar)
    end

    @testset "cross-year transitions: calendar counts the true previous day, legacy joins the months" begin
        days = collect(Date(2001, 1, 1):Day(1):Date(2002, 12, 31))   # `findfirst` on the range itself fails on Julia 1.13.4
        t = SWGC.period_index.(Ref(cal), days)
        Yx = falses(1, length(days))
        Yx[1, findfirst(==(Date(2001, 12, 31)), days)] = true
        Yx[1, findfirst(==(Date(2002, 1, 1)), days)] = true
        z1 = ones(Int, length(days))
        Pc, totc = quiet(() -> B._fit_monthly_table(Yx, nothing, z1, 1, t, 1, :calendar))
        # January 2002: 1 January follows a wet day and is wet, 2 January follows a wet day and is dry
        @test totc[1, 1, 2, 1] == 2 && Pc[1, 1, 2, 1] == 0.5
        # the other January days follow a dry day and are dry (1 January 2001 has no previous day)
        @test totc[1, 1, 1, 1] == 30 + 29 && Pc[1, 1, 1, 1] == 0.0
        # 31 December 2001 follows a dry day and is wet; no December day follows a wet one
        @test totc[1, 1, 1, 12] == 31 + 31 && Pc[1, 1, 1, 12] == 1 / 62 && totc[1, 1, 2, 12] == 0
        Pl, totl = quiet(() -> B._fit_monthly_table(Yx, nothing, z1, 1, t, 1, :legacy))
        # legacy: 1 January 2002 is wet after the dry last day of January 2001, and 2 January is dry after it
        @test totl[1, 1, 2, 1] == 1 && Pl[1, 1, 2, 1] == 0.0
        @test totl[1, 1, 1, 1] == 60 && Pl[1, 1, 1, 1] == 1 / 60
        @test sum(totl) == length(days) - 12   # the first day of each month has no previous day in its sequence
        @test sum(totc) == length(days) - 1
    end

    @testset "29 February" begin
        days = Date(2004, 2, 27):Day(1):Date(2004, 3, 2)
        t = SWGC.period_index.(Ref(cal), days)
        @test t == [58, 59, 60, 61, 62]
        Yd = [true false true true false]
        P, tot = quiet(() -> B._fit_monthly_table(Yd, nothing, ones(Int, 5), 1, t, 1, :calendar))
        @test tot[1, 1, :, 2] == [1, 1]            # 28 and 29 February
        @test tot[1, 1, :, 3] == [0, 2]            # 1 and 2 March
        @test P[1, 1, 2, 3] == 0.5 && P[1, 1, 1, 2] == 1.0 && P[1, 1, 2, 2] == 0.0
    end

    @testset "order 0, unobserved cells and errors" begin
        P, tot = B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, 0, :calendar)
        @test size(P) == (1, D, 1, 12)
        for s in 1:D, m in 1:12
            idx = findall(==(m), months_of_data)
            @test tot[1, s, 1, m] == length(idx) && P[1, s, 1, m] == count(Y[s, idx]) / length(idx)
        end
        @test_logs B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, 1, :calendar)   # every state is observed
        # one month of data: every other month is unobserved
        jan = findall(==(1), months_of_data)
        P, tot = @test_logs (:warn, r"never observed.*month 2") B._fit_monthly_table(Y[:, jan], nothing,
            ones(Int, length(jan)), 1, n2t[jan], 1, :calendar)
        @test all(P[:, :, :, 2:12] .== 0) && all(tot[:, :, :, 2:12] .== 0) && sum(tot[:, :, :, 1]) == D * (length(jan) - 1)
        # a regime without days
        P, tot = @test_logs (:warn, r"never observed.*regime 2") B._fit_monthly_table(Y, nothing, ones(Int, N), 2, n2t, 1, :calendar)
        P1 = B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, 1, :calendar)[1]
        @test all(P[2, :, :, :] .== 0) && P[1:1, :, :, :] == P1
        @test_throws ArgumentError B._fit_monthly_table(Y, nothing, ones(Int, N), 2, n2t, 1, :legacy)
        @test_throws ArgumentError B._fit_monthly_table(Y, nothing, fill(2, N), 1, n2t, 1, :calendar)
        @test_throws ArgumentError B._fit_monthly_table(Y, nothing, ones(Int, N), 1, fill(367, N), 1, :calendar)
        @test_throws ArgumentError B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, 1, :other)
        @test_throws ArgumentError B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, -1, :calendar)
        @test_throws DimensionMismatch B._fit_monthly_table(Y, nothing, ones(Int, N - 1), 1, n2t, 1, :calendar)
    end

    @testset "log-likelihood and degrees of freedom of the tables" begin
        for M in (1, 3)
            P, tot = quiet(() -> B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, M, :calendar))
            ll, dof = B._monthly_loglik(P, tot)
            direct = 0.0
            for n in M+1:N, s in 1:D
                h = 1 + sum(Int(Y[s, n-i]) << (M - i) for i in 1:M)
                p = P[1, s, h, B.month_of_index(n2t[n])]
                direct += log(Y[s, n] ? p : 1 - p)
            end
            @test ll ≈ direct rtol = 1e-10
            @test dof == count(>(0), tot)
        end
        # cells at 0 and 1 have no 0 log 0
        ll, dof = B._monthly_loglik(reshape([0.0, 1.0, 0.25, 0.0], 1, 1, 4, 1), reshape([3, 2, 4, 0], 1, 1, 4, 1))
        @test ll ≈ 3 * log(0.75) + log(0.25) && dof == 3
        @test_throws DimensionMismatch B._monthly_loglik(zeros(1, 1, 2, 12), zeros(Int, 1, 1, 3, 12))
    end

    @testset "MomentMatching" begin
        mm = MomentMatching(nsim = 4000)
        dep = MultisiteGaussian(by = :month, estimator = mm)

        @testset "correlation of counts" begin
            a, b = rand(Xoshiro(2), Bool, 500), rand(Xoshiro(3), Bool, 500)
            Yab = [a'; b']
            @test B._pair_cor(Yab, 1, 2, 1:500) ≈ cor(Float64.(a), Float64.(b)) atol = 1e-12
            @test B._pair_cor(Yab, 1, 2, 100:300) ≈ cor(Float64.(a[100:300]), Float64.(b[100:300])) atol = 1e-12
            @test isnan(B._pair_cor(Y, 1, 2, Int[])) && isnan(B._pair_cor(Y, 1, 2, [1]))
            @test isnan(B._pair_cor(zeros(Bool, 2, 10), 1, 2, 1:10))
        end

        # the chain of the legacy sampler: the state is updated after each day, oldest day first
        function naive_chain(Z, ω, P2, M)
            n = size(Z, 2)
            U = (Z[1, :], ω .* Z[1, :] .+ sqrt(1 - ω^2) .* Z[2, :])
            X = zeros(Bool, 2, n)
            state = [zeros(Int, M), zeros(Int, M)]
            for t in 1:n, j in 1:2
                h = 1 + sum((state[j][i] << (i - 1) for i in 1:M); init = 0)
                X[j, t] = U[j][t] <= quantile(Normal(), P2[j, h])
                M > 0 && (state[j] = [state[j][2:end]; Int(X[j, t])])
            end
            return X
        end

        @testset "chain correlation equals the legacy state update, memory $M" for M in (0, 1, 2, 4)
            for ω in (-0.9, 0.0, 0.5, 0.99)
                rng = Xoshiro(10M + 1)
                P2 = rand(rng, 2, 2^M)
                if M > 0                           # thresholds at -Inf and +Inf
                    P2[1, end] = 0.0
                    P2[2, 2] = 1.0
                end
                Z = randn(rng, 2, 3000)
                c = cor(Float64.(naive_chain(Z, ω, P2, M)'))[1, 2]
                thr = quantile.(Normal(), P2)
                got = B._chain_cor(Z, ω, view(thr, 1, :), view(thr, 2, :), M)
                @test (isnan(c) && isnan(got)) || isapprox(got, c; atol = 1e-12)
            end
        end

        @testset "a latent correlation is recovered, memory $M" for M in (1, 2)
            rng = Xoshiro(100 + M)
            P2 = [0.25 .+ 0.5 * rand(rng, 2^M)'; 0.2 .+ 0.5 * rand(rng, 2^M)']
            ωtrue = 0.6
            Ysim = naive_chain(randn(rng, 2, 12 * 2500), ωtrue, P2, M)
            months = repeat(1:12, inner = 2500)
            P = zeros(1, 2, 2^M, 12)
            for m in 1:12
                P[1, :, :, m] = P2
            end
            Ω = B.fit_dependence(dep, mm, Ysim, P, months, M; rng = Xoshiro(5))
            est = [C[1, 2] for C in Ω]
            @test length(Ω) == 12 && all(C -> size(C) == (2, 2) && C[1, 1] == 1 && C[1, 2] == C[2, 1], Ω)
            @test all(abs.(est .- ωtrue) .< 0.12)
            @test abs(mean(est) - ωtrue) < 0.04
        end

        @testset "same seed, same Ω; the objective is deterministic in ω" begin
            Pl = B._fit_monthly_table(Y, nothing, ones(Int, N), 1, n2t, 1, :legacy)[1]
            fit1(seed) = B.fit_dependence(dep, mm, Y, Pl, months_of_data, 1; rng = Xoshiro(seed))
            Ω = fit1(1)
            @test Ω == fit1(1)
            @test Ω != fit1(2)
            @test all(isposdef, Ω)
            thr = quantile.(Normal(), Pl)
            Z = randn(Xoshiro(3), 2, 4000)
            f(ω) = B._chain_cor(Z, ω, view(thr, 1, 1, :, 1), view(thr, 1, 2, :, 1), 1)
            @test f(0.3) == f(0.3)
            @test f(-0.999) < f(0.0) < f(0.999)
        end

        @testset "edge cases" begin
            P1 = fill(0.4, 1, 2, 2, 12)
            months = repeat(1:12, inner = 40)
            Yr = rand(Xoshiro(7), Bool, 2, 480)
            fit2(Y, P, months, M = 1; est = mm, rng = Xoshiro(1)) = B.fit_dependence(dep, est, Y, P, months, M; rng)
            # a constant series in one month: the pair is independent and the others are fitted
            Yc = copy(Yr)
            Yc[1, months .== 3] .= false
            Ω = @test_logs (:warn, r"undefined.*month 3, pair \(1, 2\)") fit2(Yc, P1, months)
            @test Ω[3] == [1.0 0.0; 0.0 1.0] && Ω[4][1, 2] != 0
            # a month without days
            keep = months .!= 5
            Ω = @test_logs (:warn, r"undefined.*month 5") fit2(Yr[:, keep], P1, months[keep])
            @test Ω[5] == [1.0 0.0; 0.0 1.0]
            # a month with one day
            keep = [1; findall(months .> 1)]
            Ω = @test_logs (:warn, r"undefined.*month 1") fit2(Yr[:, keep], P1, months[keep])
            @test Ω[1] == [1.0 0.0; 0.0 1.0]
            # no sign change: stations that are always wet cannot reach a correlation of 1
            Yx = copy(Yr)
            Yx[2, 1:40] = Yx[1, 1:40]
            Ω = @test_logs (:warn, r"no sign change.*month 1, pair \(1, 2\), ρ = 1\.0") fit2(Yx, ones(1, 2, 2, 12), months)
            @test Ω[1][1, 2] == 0.999
            # bracket and maxiter
            Ω = quiet(() -> fit2(Yr, P1, months; est = MomentMatching(nsim = 500, bracket = (-0.5, 0.5))))
            @test all(C -> abs(C[1, 2]) <= 0.5, Ω)
            Ω = fit2(Yr, P1, months; est = MomentMatching(nsim = 500, maxiter = 1))
            @test all(C -> isapprox(abs(C[1, 2]), 0.4995), Ω)   # one bisection step from (-0.999, 0.999)
            # D = 1 and D = 5
            Ω = fit2(Yr[1:1, :], P1[:, 1:1, :, :], months)
            @test all(C -> C == ones(1, 1), Ω)
            Ω = fit2(rand(Xoshiro(8), Bool, 5, 480), fill(0.4, 1, 5, 2, 12), months)
            @test all(C -> size(C) == (5, 5) && issymmetric(C) && isposdef(C) && all(diag(C) .== 1), Ω)
            # input checks
            @test_throws ArgumentError B.fit_dependence(MultisiteGaussian(by = :pooled, estimator = mm), mm, Yr, P1, months, 1;
                rng = Xoshiro(1))
            @test_throws ArgumentError B.fit_dependence(MultisiteGaussian(by = :month, estimator = mm, independent = (1,)), mm, Yr, P1,
                months, 1; rng = Xoshiro(1))
            @test_throws ArgumentError B.fit_dependence(dep, mm, Yr, P1, months, 1; rng = Xoshiro(1), weights = ones(480))
            @test_throws DimensionMismatch fit2(Yr, P1, months, 2)
            @test_throws DimensionMismatch fit2(Yr, P1, months[1:end-1])
            @test_throws ArgumentError fit2(Yr, P1, fill(13, 480))
        end

        @testset "positive definite step" begin
            bad = [1.0 0.9 0.9; 0.9 1.0 -0.9; 0.9 -0.9 1.0]
            good = [1.0 0.2 0.1; 0.2 1.0 0.3; 0.1 0.3 1.0]
            Ωs = [copy(good), copy(bad)]
            @test !isposdef(bad)
            @test_logs (:warn, r"Ω\[2\] is not positive definite") B._ensure_posdef!(Ωs)
            @test Ωs[1] == good && isposdef(Ωs[2]) && all(diag(Ωs[2]) .≈ 1)
        end
    end
end
