# Transitions of the labels: counts on consecutive days, the cyclic window, levels, the seasonal logit, and simulation.

# the frequencies of the simulated transitions from label i on the days `idx`, and their conditional expectations
function transition_check(zs, t, A, idx, i, K)
    from = [n for n in idx if zs[n] == i]
    isempty(from) && return true
    freq = [count(n -> zs[n+1] == j, from) / length(from) for j in 1:K]
    expected = [mean(A[i, j, t[n]] for n in from) for j in 1:K]
    return all(abs.(freq .- expected) .<= 4 .* sqrt.(expected .* (1 .- expected) ./ length(from)) .+ 1e-3)
end

@testset "transitions" begin
    @testset "counts on consecutive days" begin
        dts = [Date(2000, 2, 28), Date(2000, 2, 29), Date(2000, 3, 1), Date(2000, 12, 31), Date(2001, 1, 1),
            Date(2001, 2, 28), Date(2001, 3, 1), Date(2001, 3, 5), Date(2001, 3, 6)]
        lab = MST.labels((dts, [1, 2, 1, 2, 2, 1, 2, 1, 1]), dts)
        C = MST.transition_counts(lab)
        @test size(C) == (2, 2, 366) && sum(C) == 5           # nothing across the gaps 1 March - 31 December, ...
        @test C[1, 2, 59] == 2                                 # 28 February -> 29 February, and -> 1 March in 2001
        @test C[2, 1, 60] == 1                                 # 29 February -> 1 March
        @test C[2, 2, 366] == 1                                # 31 December -> 1 January
        @test C[1, 1, 65] == 1
        # without any transition there is nothing to estimate
        two = [Date(2000, 1, 1), Date(2000, 1, 5)]
        @test occursin("no transition", message(() -> MST.fit_transitions(Window(3), MST.labels((two, [1, 2]), two))))
    end

    @testset "the cyclic window" begin
        C = zeros(Int, 1, 1, 366)
        C[1, 1, 366] = 1
        @test findall(>(0), MST._window_counts(C, 5)[1, 1, :]) == [1:5; 361:366]     # 31 December next to 1 January
        @test findall(>(0), MST._window_counts(C, 0)[1, 1, :]) == [366]
        @test all(>(0), MST._window_counts(C, 183)[1, 1, :])
        C = zeros(Int, 1, 1, 366)
        C[1, 1, 60] = 1
        @test findall(>(0), MST._window_counts(C, 1)[1, 1, :]) == [59, 60, 61]      # 29 February between its neighbours
        # the window holds as many days at the end of the year as elsewhere
        dts = days_of(2001:2008)
        lab = MST.labels((dts, rand(Xoshiro(1), 1:2, length(dts))), dts)
        W = MST._window_counts(MST.transition_counts(lab), 30)
        @test sum(W[:, :, 1]) == 61 * 8 - 1                    # the last 31 December has no next day
        @test sum(W[:, :, 366]) == 61 * 8 - 1
        @test sum(W[:, :, 183]) == 61 * 8
        @test sum(W[:, :, 60]) == 60 * 8 + 2                   # 29 February in the leap years 2004 and 2008
    end

    @testset "rows sum to 1; empty rows" begin
        dts = days_of(2001:2006)
        rng = Xoshiro(2)
        # label 3 only in summer, label 2 only on the last day
        z = [month(d) in 6:8 ? rand(rng, [1, 3]) : 1 for d in dts]
        z[end] = 2
        lab = MST.labels((dts, z), dts)
        C = MST.transition_counts(lab)
        for spec in (Window(10), Window(0), FOUR, Monthly(), 0, 1, SPSM.CyclicBSplineBasis(366, 5))
            A = MST.fit_transitions(spec, lab)
            @test size(A) == (3, 3, 366) && all(>=(0), A) && all(≈(1), sum(A; dims = 2))
        end
        # a row without counts takes the next-day label frequencies of its window or level
        W = MST._window_counts(C, 10)
        A = MST.fit_transitions(Window(10), lab)
        @test A[3, :, 1] ≈ vec(sum(W[:, :, 1]; dims = 1)) ./ sum(W[:, :, 1])
        @test A[2, :, 1] ≈ A[3, :, 1] && A[2, :, 200] ≈ vec(sum(W[:, :, 200]; dims = 1)) ./ sum(W[:, :, 200])
        @test A[1, :, 1] ≈ W[1, :, 1] ./ sum(W[1, :, 1])
        A = MST.fit_transitions(FOUR, lab)
        djf = [t for t in 1:366 if Blocks.season_of_index(FOUR, t) == 1]
        next = vec(sum(C[:, :, djf]; dims = (1, 3)))
        @test A[3, :, 10] ≈ next ./ sum(next) && A[3, :, 10] == A[3, :, 350]
        # a smooth row without any transition takes the logit of all the next labels
        A = MST.fit_transitions(1, lab; solver = LBFGS())
        @test A[2, :, :] ≈ MST._logit_probabilities(Matrix{Float64}(transpose(dropdims(sum(C; dims = 1); dims = 1))),
            SPSM.design_matrix(Blocks.season_basis(1), 1:366); solver = LBFGS())
        # a next label never seen after a label has probability 0 in the logit; seen once, it is positive there
        @test all(==(0), A[3, 2, :]) && A[1, 2, 365] > 0
    end

    @testset "counts per level are the indicator softmax" begin
        dts = days_of(2001:2012)
        lab = MST.labels((dts, rand(Xoshiro(3), 1:3, length(dts))), dts)
        C = MST.transition_counts(lab)
        for season in (FOUR, Monthly(), 0)
            soft = MST._logit_transitions(C, Blocks.season_basis(season); solver = LBFGS())
            @test maximum(abs.(soft .- MST.fit_transitions(season, lab))) < 1e-4
        end
        total = dropdims(sum(C; dims = 3); dims = 3)
        @test MST.fit_transitions(0, lab)[:, :, 77] ≈ total ./ sum(total; dims = 2)
    end

    @testset "smooth logit, window and truth on a long path" begin
        dts = days_of(1901:1980)
        lab = MST.labels((dts, seasonal_chain(Xoshiro(4), dts, smooth_P)), dts)
        truth = cat((smooth_P(t) for t in 1:366)...; dims = 3)
        As, Aw = MST.fit_transitions(2, lab), MST.fit_transitions(Window(15), lab)
        @test maximum(abs.(As .- truth)) < 0.04
        @test maximum(abs.(As .- Aw)) < 0.1 && mean(abs.(As .- Aw)) < 0.02
        @test mean(abs.(Aw .- truth)) < 0.02
    end

    @testset "FittedRegimes and simulation" begin
        dts = days_of(1951:1990)
        lab = MST.labels((dts, seasonal_chain(Xoshiro(5), dts, smooth_P)), dts)
        R = MST.fitted_regimes(FOUR, lab)
        @test R isa Blocks.FittedRegimes && R.source == MST.WeatherTypes(FOUR, 3) && R.hmm === nothing
        @test R.K == 3 && R.A == MST.fit_transitions(FOUR, lab)
        @test R.path == lab.z && R.pathdates == lab.dates && R.fullpath == lab.z && R.fulldates == lab.dates
        @test all(≈(1), sum(R.clim; dims = 1)) && sum(R.freq) ≈ 1 && size(R.clim) == (3, 366)
        z, t = lab.z, lab.n2t
        @test R.loglikelihood ≈ sum(log(R.A[z[n], z[n+1], t[n]]) for n in 1:length(z)-1)
        @test R.dof == 4 * 3 * 2 && MST.fitted_regimes(Window(30), lab).dof == 0
        @test MST.fitted_regimes(1, lab).dof == 3 * 2 * 3
        @test occursin("WeatherTypes", repr(R))
        # simulated years far from the data keep the seasonal transitions
        sd = days_of(2101:2300)
        st = [SWGC.period_index(SWGC.Leap366(), d) for d in sd]
        ctx = SWGC.SimContext(sd, st, 0, 1, UInt64(0), nothing, (;), [1], SWGC.Leap366())
        for spec in (FOUR, Window(20))
            Rs = MST.fitted_regimes(spec, lab)
            zs = Blocks.simulate_regimes!(Xoshiro(6), zeros(Int, length(sd)), Rs, ctx)
            @test all(in(1:3), zs)
            for m in 1:12, i in 1:3
                @test transition_check(zs, st, Rs.A, [n for n in 1:length(sd)-1 if month(sd[n]) == m], i, 3)
            end
        end
        # one label
        R1 = MST.fitted_regimes(Window(30), MST.labels(nothing, dts))
        @test R1.K == 1 && R1.A == ones(1, 1, 366) && R1.loglikelihood == 0
        @test Blocks.simulate_regimes!(Xoshiro(1), zeros(Int, 10), R1, ctx) == ones(Int, 10)
    end
end
