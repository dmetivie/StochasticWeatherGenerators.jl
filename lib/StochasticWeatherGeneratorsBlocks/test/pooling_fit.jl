# The amount parts with the pooling of their dry cells: Mixture and Spliced against their fits without it.

# 3 stations at 0, 1 and 3 km on a line, 2 regimes in blocks of 10 days, 2 years; wet-day amounts 0.1 + Gamma(2, 2)
# everywhere, except station 1, wet on 3 days of regime 2 with the amounts `own`
function pool_data(; own = [0.3, 1.6, 2.0], coords = true)
    rng = Random.Xoshiro(17)
    dts = collect(Date(2001):Day(1):Date(2002, 12, 31))
    N = length(dts)
    z = [isodd(fld(n - 1, 10)) ? 2 : 1 for n in 1:N]
    RR = [rand(rng) < 0.5 ? 0.1 + rand(rng, Gamma(2, 2)) : 0.0 for s in 1:3, n in 1:N]
    two = findall(==(2), z)
    RR[1, two] .= 0
    RR[1, two[[5, 100, 300]][1:length(own)]] .= own
    xy = coords ? (X = [0.0, 1.0, 3.0], Y = zeros(3)) : nothing
    wd = WeatherData((RR = RR,), dts; coords = xy, crs = :projected)
    return (wd = wd, RR = RR, z = z, N = N, two = two, dist = [0.0 1 3; 1 0 2; 3 2 0])
end

@testset "pooling of dry cells: amount fits" begin
    T = 366
    pd = pool_data()
    ctx(d) = B.FitContext(d.wd; name = :RR, z = d.z, K = 2, solver = LBFGS())
    # the tail of a Spliced: a Gamma of constant parameters
    tailfit = (tail = MaximumLikelihood(init = (α = 1.0, θ = 2.0), maxiters = 300),)
    fit_amounts(m, d, est = m isa Spliced ? tailfit : nothing) =
        B._fit_amounts(m, B._resolve_estimator(m, est, "RR.amount"), ctx(d), d.RR, 1:d.N)
    n2t = ctx(pd).n2t
    owndays = pd.two[pd.RR[1, pd.two] .> 0]
    pooled = B.pooled_values(NearestSites(), pd.RR, 1, pd.two, >(0.0), pd.dist)
    @test pooled[3] == 3 && pooled[4] == 2 && length(pooled[1]) >= 50

    @testset "Mixture" begin
        em = (maxiter = 300, tol = 2e-4, robust = true)
        mem = MixtureEM(; em...)
        m0, mp = Mixture(Exponential, 2), Mixture(Exponential, 2; pool = NearestSites())
        f0, ll0, n0, dof0 = fit_amounts(m0, pd, mem)
        fp, llp, np, dofp = fit_amounts(mp, pd, mem)
        # the other cells are fitted as without pooling, bit for bit
        @test all(B._coef(fp[s, k]) == B._coef(f0[s, k]) for s in 1:3, k in 1:2 if (s, k) != (1, 2))
        # the dry cell is fitted on its values and those of station 2 on the days of regime 2, at their period indices
        v, from = pooled
        direct, _ = B._fit_mixture(B._mixture_start(mp, T), v; n2t = n2t[from], em..., solver = LBFGS())
        @test B._coef(fp[1, 2]) == B._coef(direct)
        # the counts are the station's own: the observations, the degrees of freedom and the loglikelihood
        @test np == n0 && dofp == dof0
        _, hown = B._fit_mixture(B._mixture_start(m0, T), pd.RR[1, owndays]; n2t = n2t[owndays], em..., solver = LBFGS())
        mix = B._mixtures(fp[1, 2])
        @test llp ≈ ll0 - B._loglik_history(hown) + sum(logpdf(mix[n2t[n]], pd.RR[1, n]) for n in owndays)
        # pool = nothing is the default, and a pool whose rule no cell meets changes nothing
        @test Mixture(Exponential, 2; pool = nothing) == m0
        strict = fit_amounts(Mixture(Exponential, 2; pool = NearestSites(min_values = 3)), pd, mem)
        @test all(B._coef(strict[1][j]) == B._coef(f0[j]) for j in eachindex(f0)) && strict[2:4] == (ll0, n0, dof0)
        # the number of stations each (regime, station) cell was fitted on: the dry cell reads 2, without pooling nothing
        @test fit_amounts(mp, pd, mem)[5] == [1 1 1; 2 1 1] && fit_amounts(m0, pd, mem)[5] === nothing && strict[5] == ones(Int, 2, 3)
    end

    @testset "Mixture: a dry cell is stable with pooling" begin
        # one of the 3 values ten times larger: the mean of the cell's law follows it alone, barely with its neighbours
        mem = MixtureEM(maxiter = 300, tol = 2e-4, robust = true)
        pd2 = pool_data(own = [0.3, 1.6, 20.0])
        cellmean(m, d) = mean(B._mixtures(fit_amounts(m, d, mem)[1][1, 2])[100])
        for (m, small) in ((Mixture(Exponential, 2; season = 0), false),
                (Mixture(Exponential, 2; season = 0, pool = NearestSites()), true))
            μ, μ2 = cellmean(m, pd), cellmean(m, pd2)
            change = abs(μ2 - μ) / μ
            @test small ? change < 0.4 : change > 3
            # with its neighbours, the cell's mean is that of the amounts, 4.1
            small && @test abs(μ - 4.1) < 1.0
        end
    end

    @testset "Spliced" begin
        tail = Seasonal(Gamma; season = 0)
        s0 = Spliced(Uniform(0.1, 1.0), tail; at = 1.0)
        sp = Spliced(Uniform(0.1, 1.0), tail; at = 1.0, pool = NearestSites())
        p0, ll0, n0, dof0 = fit_amounts(s0, pd)
        pp, llp, np, dofp = fit_amounts(sp, pd)
        others = [(k, s) for k in 1:2, s in 1:3 if (k, s) != (2, 1)]
        @test all(pp.weight[k, s, :] == p0.weight[k, s, :] && pp.tailcoef[k, s, :] == p0.tailcoef[k, s, :]
                  for (k, s) in others)
        @test pp.weight[2, 1, :] != p0.weight[2, 1, :] && pp.tailcoef[2, 1, :] != p0.tailcoef[2, 1, :]
        @test isempty(pp.fallback) && isempty(p0.fallback)
        # the body and the tail of the dry cell see the pooled amounts: its tail is near the Gamma of station 2's
        q(p, k, s) = quantile(p.laws[k, 200, s], 0.9)
        @test abs(q(pp, 2, 1) - q(pp, 2, 2)) < abs(q(p0, 2, 1) - q(p0, 2, 2))
        # the loglikelihood is that of the station's own amounts under the fitted laws
        @test np == n0 && dofp == dof0
        own = sum(logpdf(pp.laws[pd.z[n], n2t[n], s], pd.RR[s, n]) for s in 1:3 for n in 1:pd.N if pd.RR[s, n] > 0)
        @test llp ≈ own
        # a regime with one wet amount pools instead of taking the station's fit over all regimes
        pd1 = pool_data(own = [3.0])
        p1 = @test_logs (:warn, r"regime 2 has 1 wet day") fit_amounts(s0, pd1)[1]
        @test p1.fallback == [(2, 1)]
        q1 = fit_amounts(sp, pd1)[1]
        @test isempty(q1.fallback) && q1.tailcoef[2, 1, :] != p1.tailcoef[2, 1, :]
        # no wet amount and no site near enough: the cell keeps the fallback
        pd0 = pool_data(own = Float64[])
        far = Spliced(Uniform(0.1, 1.0), tail; at = 1.0, pool = NearestSites(maxdist = 0.5))
        r0, _, _, _, n0far = @test_logs (:warn, r"regime 2 has 0 wet day") fit_amounts(far, pd0)
        @test r0.fallback == [(2, 1)] && r0.tailcoef == @test_logs((:warn,), fit_amounts(s0, pd0))[1].tailcoef
        # the stations each cell was fitted on: a fallback cell reads its own station only
        @test fit_amounts(sp, pd)[5] == [1 1 1; 2 1 1] && fit_amounts(s0, pd)[5] === nothing && n0far == ones(Int, 2, 3)
        # a station with no wet day is refused without a pool, and fitted from its neighbours with one, as a Mixture is
        RRz = copy(pd.RR)
        RRz[1, :] .= 0
        dz = (; pd..., RR = RRz,
            wd = WeatherData((RR = RRz,), dates(pd.wd); coords = (X = [0.0, 1.0, 3.0], Y = zeros(3)), crs = :projected))
        @test_throws ArgumentError fit_amounts(s0, dz)
        pz, _, _, _, nz = fit_amounts(sp, dz)
        @test nz == [2 1 1; 2 1 1] && isempty(pz.fallback) && all(isfinite, pz.weight) && all(isfinite, pz.tailcoef)
        mixz = Mixture(Exponential, 2; pool = NearestSites())
        @test fit_amounts(mixz, dz, MixtureEM(maxiter = 300, tol = 2e-4, robust = true))[5] == nz
        # a cell that cannot pool falls back to its station, which then needs two amounts of its own
        err = try Test.collect_test_logs(() -> fit_amounts(far, dz)); nothing catch e; e end
        @test err isa ArgumentError && occursin("station 1 has 0 wet day", err.msg)
    end

    @testset "the occurrence, the coordinates and the block" begin
        # a cell that pools needs the coordinates of the stations; without a dry cell, none are needed
        nocoords = pool_data(coords = false)
        err = try fit_amounts(Mixture(Exponential, 2; pool = NearestSites()), nocoords); nothing catch e; e end
        @test err isa ArgumentError && occursin("LAT and LON", err.msg)
        @test fit_amounts(Mixture(Exponential, 2; season = 0, pool = NearestSites(min_values = 3)), nocoords)[3] > 0
        # the wet probabilities of the occurrence are the station's own
        function rain(a)
            b = Rain(amount = a, dependence = nothing)
            est = B._resolve_estimator(b, (amount = MixtureEM(maxiter = 50, tol = 2e-4, robust = true),), "RR")
            return B.fit_block(b, B.FitContext(pd.wd; name = :RR, z = pd.z, K = 2, solver = LBFGS(), estimator = est))
        end
        θ0 = rain(Mixture(Exponential, 2; season = 0))
        θp = rain(Mixture(Exponential, 2; season = 0, pool = NearestSites()))
        @test θp.occurrence.P == θ0.occurrence.P && θp.occurrence.loglik == θ0.occurrence.loglik
        @test θp.amount_nobs == θ0.amount_nobs && θp.expmix[2][:, :, 2, 1] != θ0.expmix[2][:, :, 2, 1]
        @test θp.expmix[2][:, :, :, 2:3] == θ0.expmix[2][:, :, :, 2:3]
        # the block records the stations of each cell and saves them; parameters saved before record no pooling
        @test θp.amount_npooled == [1 1 1; 2 1 1] && θ0.amount_npooled === nothing
        @test SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(θp)))).amount_npooled == θp.amount_npooled
        tree = SWGC.to_plain(θp)
        delete!(tree["fields"], "amount_npooled")
        @test SWGC.from_plain(tree).amount_npooled === nothing
    end
end
