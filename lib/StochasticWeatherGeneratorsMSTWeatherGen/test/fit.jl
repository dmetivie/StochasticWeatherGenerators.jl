# The generator end to end: fit on data from a known MSTWeatherGen, simulate, read out, save and load, and the errors.

# the Gneiting-Matérn of label k of the synthetic MST: label 2 has shorter ranges and less memory
function synthetic_structure(k)
    θ = merge(ST.default_start(MultivariateGneitingMatern, 2),
        (a₁ = 2.0, α₁ = 0.5, a₂ = 2.0, α₂ = 0.5, β = 0.5, d₁ = 2.0, ε₁ = 0.5, d₂ = 2.0, ε₂ = 0.5, δ = 0.5,
         g₁ = 2.0, λ₁ = 0.5, g₂ = 2.0, λ₂ = 0.5, μ = 0.5, c_1 = 30.0, c_2 = 50.0, ν_1 = 1.0, ν_2 = 1.5,
         A_1 = 0.3, A_2 = 0.3, B_1 = 0.3, B_2 = 0.3, C_1 = 0.3, C_2 = 0.3, w_1 = 0.2, w_2 = 0.3, π¹_1_2 = 0.5,
         π²_1_2 = 0.4))
    k == 2 && (θ = merge(θ, (c_1 = 15.0, c_2 = 25.0, a₁ = 1.0, d₁ = 1.0, g₁ = 1.0)))
    return MultivariateGneitingMatern(θ)
end

# D sites × the days of `years` of a known MST with 2 labels: RR, zero-inflated Gamma with dry probability 0.6 and 0.3,
# and TX, Normal with a seasonal mean; returns the WeatherData and the label path
function synthetic_data(rng; D = 8, years = 2000:2001)
    dts = days_of(years)
    N = length(dts)
    co = line_coords(D)
    h = SWGC.distances(SWGC.WeatherData((TX = zeros(D, 2),), dts[1:2]; coords = co))
    P = [0.8 0.2; 0.3 0.7]
    z = ones(Int, N)
    for n in 2:N
        z[n] = rand(rng) < P[z[n-1], 1] ? 1 : 2
    end
    regs = [ST._regressions(ST.lag_covariances(synthetic_structure(k), h, 1)) for k in 1:2]
    L0, L1 = ([cholesky(Symmetric(regs[k][m][2])).L for k in 1:2] for m in 1:2)
    Z = zeros(2D, N)
    Z[:, 1] = L0[z[1]] * randn(rng, 2D)
    for n in 2:N
        Z[:, n] = regs[z[n]][2][1] * Z[:, n-1] + L1[z[n]] * randn(rng, 2D)
    end
    p0 = [0.6, 0.3]
    t = [SWGC.period_index(SWGC.Leap366(), d) for d in dts]
    u = cdf.(Normal(), Z[1:D, :])
    RR = [u[s, n] <= p0[z[n]] ? 0.0 : quantile(Gamma(0.7, 6.0), (u[s, n] - p0[z[n]]) / (1 - p0[z[n]])) for s in 1:D, n in 1:N]
    TX = [12 - 8cospi(2t[n] / 366) + 2(z[n] - 1) + 4Z[D+s, n] for s in 1:D, n in 1:N]
    return SWGC.WeatherData((RR = RR, TX = TX), dts; coords = co), (dts, z)
end

# the members of a simulation, as an array stations × days × members per variable
simarrays(sims) = map(v -> sims[v], (:RR, :TX))

const FAST = PairwiseCensored(pairs = SampledPairs(ncenters = 3, npartners = 3), maxlag = 1, maxiters = 3)

@testset "generator" begin
    data, path = synthetic_data(Xoshiro(1))
    dts = SWGC.dates(data)
    D = 8
    season_of(d) = Blocks.season_of_index(FOUR, SWGC.period_index(SWGC.Leap366(), d))
    fits = Dict{Any,Any}()

    @testset "fit and simulate: season = $(repr(season))" for season in (FOUR, Monthly(), 1)
        smooth = season isa Integer
        # Monthly(): a Parametric margin on the season of the model, through save and load
        variables = (RR = ZeroInflated(Parametric(Gamma; season = 1); season = smooth ? 1 : nothing),
                     TX = smooth ? Parametric(Normal; season = 1) : season isa Monthly ? Parametric(Normal) : Empirical())
        model = MSTWeatherGen(; regimes = path, season, variables)
        g = SWGC.fit(model, data, MSTFit(covariance = FAST); seed = 1, verbose = false)
        fits[season] = g
        @test SWGC.fitinfo(g).likelihood.covariance.objective === :composite && isfinite(SWGC.loglikelihood(g)) && SWGC.dof(g) > 0
        @test SWGC.fitalgorithm(g) == MSTFit(covariance = FAST) && SWGC.default_algorithm(model) == MSTFit()
        @test_throws ArgumentError SWGC.bic(g)
        @test SWGC.nregimes(g) == 2 && size(SWGC.transitions(g)) == (2, 2, 366)
        @test all(sum(SWGC.transitions(g); dims = 2) .≈ 1)
        sims = SWGC.simulate(g, 2000:2009; nsim = 4, seed = 2)
        RR, TX = simarrays(sims)
        @test all(>=(0), RR) && all(isfinite, TX)
        # per (season, site): the wet frequency and the TX quantiles of the data, within Monte Carlo error
        sdts = SWGC.dates(sims)
        for l in 1:4, s in 1:D
            dd = findall(d -> season_of(d) == l, dts)
            ds = findall(d -> season_of(d) == l, sdts)
            wet, swet = data[:RR][s, dd] .> 0, vec(RR[s, ds, :] .> 0)
            # the days of a season are correlated: a margin of 4 standard errors on a third of the days
            se = sqrt(mean(wet) * (1 - mean(wet)) / (length(dd) / 3))
            @test abs(mean(swet) - mean(wet)) < 4se + 0.02
            for q in (0.1, 0.5, 0.9)
                x, y = quantile(data[:TX][s, dd], q), quantile(vec(TX[s, ds, :]), q)
                @test abs(x - y) < 1.5
            end
        end
        # the wet amounts per site over the year: 2 years are too few for their quantiles per season
        for s in 1:D, q in (0.5, 0.9)
            x, y = quantile(filter(>(0), data[:RR][s, :]), q), quantile(filter(>(0), vec(RR[s, :, :])), q)
            @test abs(x - y) < 0.25x
        end
        # the same seed gives the same members whatever the number of threads, and the regimes are those of the labels
        season == FOUR && @test simarrays(SWGC.simulate(g, 2000:2001; nsim = 3, seed = 5, threads = false)) ==
                                simarrays(SWGC.simulate(g, 2000:2001; nsim = 3, seed = 5, threads = true))
        @test all(in(1:2), SWGC.regimes(sims))
        # saved and loaded, the generator simulates the same members
        io = IOBuffer()
        SWGC.save_generator(io, g)
        g2 = SWGC.load_generator(IOBuffer(take!(io)))
        @test g2.spec == g.spec && SWGC.params(g2).covariance.β == SWGC.params(g).covariance.β
        @test simarrays(SWGC.simulate(g2, 2000:2001; nsim = 2, seed = 7)) ==
              simarrays(SWGC.simulate(g, 2000:2001; nsim = 2, seed = 7))
        @test SWGC.params(g2).factors.cell == SWGC.params(g).factors.cell
    end

    g = fits[FOUR]
    model = g.spec

    @testset "the variables drawn by blocks of days" begin
        # any block length gives the same values, for runs shorter than the order, than a block, and across blocks
        p = SWGC.params(g)
        for N in (1, 2, 50, 731)
            t = [SWGC.period_index(SWGC.Leap366(), d) for d in Date(2000, 2, 20):Day(1):Date(2000, 2, 20)+Day(N - 1)]
            z = [mod1(n ÷ 9, 2) for n in 1:N]
            F = MST._with_cells(p.factors, p.covariance, p.distances, z, t)
            field(block) = MST._field_values!(Xoshiro(N), (zeros(D, N), zeros(D, N)), p.margins, F, z, t; block)
            ref = field(N)
            @test all(Y -> all(isfinite, Y), ref)
            for block in (1, 2, 7, 365, max(N - 1, 1), N + 5)
                @test field(block) == ref
            end
        end
        @test_throws "at least 1 day" MST._field_values!(Xoshiro(1), (zeros(D, 2), zeros(D, 2)), p.margins, p.factors,
            [1, 1], [1, 1]; block = 0)
    end

    @testset "switch = :carryover" begin
        p = SWGC.params(g)
        @test p.switch === :transport && !isempty(p.factors.maps)
        pc = MST.MSTParams(p.regimes, p.margins, p.covariance, p.distances, p.order, p.nodes, :carryover)
        @test isempty(pc.factors.maps) && pc.factors.cell == p.factors.cell &&
              MST.factor_bytes(pc.factors) < MST.factor_bytes(p.factors)
        saved = SWGC.from_plain(SWGC.to_plain(pc))
        @test saved.switch === :carryover && isempty(saved.factors.maps)
        # parameters saved before `switch` transport the state
        tree = SWGC.to_plain(pc)
        delete!(tree["fields"], "switch")
        @test SWGC.from_plain(tree).switch === :transport
    end

    @testset "read-outs" begin
        C = MST.covariance(g, 1, 100)
        @test size(C) == (2D, 2D) && C ≈ transpose(C) && all(diag(C) .≈ 1) && isposdef(Symmetric(C))
        C1 = MST.covariance(g, 2, 100; lag = 1)
        @test size(C1) == (2D, 2D) && all(abs.(C1) .< 1)
        θ = MST.parameters(g, 2)
        @test length(θ.c_1) == 366 && θ.c_1[1] == θ.c_1[59] && θ.c_1[1] != θ.c_1[200]
        @test MST.covariance(g, 1, 10) ≈ ST.lag_covariances(MultivariateGneitingMatern(map(x -> x[10], MST.parameters(g, 1))),
            SWGC.distances(g), 0)[1]
        st = SWGC.stations(g)[3]
        d = MST.marginal(g, :RR; regime = 2, station = st, t = 200)
        p0 = SWGC.params(g).margins.RR.p0[2, 200, 3]
        @test cdf(d, -1.0) == 0 && cdf(d, 0.0) == p0 && 0.0 < p0 < 1
        @test quantile(d, p0 / 2) == 0 && cdf(d, quantile(d, 0.9)) ≈ 0.9 && cdf(d, quantile(d, (1 + p0) / 2)) ≈ (1 + p0) / 2
        e = MST.marginal(g, "TX"; station = st, t = 1)
        @test cdf(e, quantile(e, 0.3)) ≈ 0.3 atol = 1e-6
        @test quantile(e, 0.0) < quantile(e, 1.0)
        @test_throws "no variable PR" MST.marginal(g, :PR; station = st, t = 1)
        @test_throws "no station" MST.marginal(g, :RR; station = "nowhere", t = 1)
        @test_throws "label must be an integer in 1:2" MST.parameters(g, 3)
        @test_throws "period index in 1:366" MST.covariance(g, 1, 0)
        @test occursin("latent factors: 8 (label, node) cells of order 1", repr(MIME"text/plain"(), g))
    end

    @testset "given label path, no past" begin
        sdts = collect(Date(2005):Day(1):Date(2005, 12, 31))
        z = [month(d) in 6:8 ? 2 : 1 for d in sdts]
        sims = SWGC.simulate(g, sdts; nsim = 2, seed = 3, given = (regime = z,))
        @test all(SWGC.regimes(sims) .== z) && SWGC.provenance(sims).burnin == 0
        @test SWGC.simulate(g, sdts; nsim = 2, seed = 3, given = (regime = z,), threads = false)[:RR] == sims[:RR]
        @test_throws DimensionMismatch SWGC.simulate(g, sdts; nsim = 1, seed = 3, given = (regime = z[1:end-1],))
        @test_throws "values must be in 1:2" SWGC.simulate(g, sdts; nsim = 1, seed = 3,
            given = (regime = fill(3, length(z)),))
        @test_throws "given = (regime = z,)" SWGC.simulate(g, sdts; nsim = 1, seed = 3,
            given = (regime = z, TX = zeros(D, length(z))))
        # past is refused, as data or as a date, with or without given
        for past in (Date(2004, 12, 31), data[Date(2001, 12, 25):Day(1):Date(2001, 12, 31)])
            @test_throws "MSTWeatherGen does not use `past`" SWGC.simulate(g, sdts; nsim = 1, seed = 3, past)
            @test_throws "MSTWeatherGen does not use `past`" SWGC.simulate(g, sdts; nsim = 1, seed = 3, past,
                given = (regime = z,))
            @test_throws "MSTWeatherGen does not use `past`" rand(g, sdts; seed = 3, past)
        end
        # without burn-in, the first label follows the label climatology of the first day
        R = SWGC.params(g).regimes
        s1 = SWGC.simulate(g, Date(2001, 7, 1):Day(1):Date(2001, 7, 1); nsim = 4000, seed = 3, burnin = 0)
        c = R.clim[2, SWGC.period_index(SWGC.Leap366(), Date(2001, 7, 1))]
        @test abs(count(==(2), SWGC.regimes(s1)) / 4000 - c) < 4 * sqrt(c * (1 - c) / 4000) + 1e-12
    end

    @testset "saved seasons" begin
        TVP = SPSM.TimeVaryingParameters
        for b in (SPSM.TrigBasis(366, 2), TVP.CyclicBSplineBasis(366, 6), TVP.BSplineBasis(1.0, 366.0, 5; degree = 2),
                TVP.PolynomialBasis(2; center = 183.0, scale = 100.0), SPSM.ConstantBasis(),
                Blocks.season_basis(FOUR), Blocks.season_basis(Monthly()))
            plain = SWGC.from_plain(SWGC.to_plain(MST._encode_season((c = b, w = 1))))
            d = MST._decode_season(plain)
            @test d.w == 1 && SPSM.design_matrix(Blocks.season_basis(d.c), 1:366) == SPSM.design_matrix(b, 1:366)
        end
        @test MST._encode_season(Blocks.season_basis(FOUR)) == FOUR
        @test_throws "use Seasons(…) or Monthly()" MST._encode_season(SPSM.IndicatorBasis(t -> t > 100, [false, true]))
    end

    @testset "errors" begin
        short = (path[1][1:400], path[2][1:400])
        @test_throws "no label for 331 data days" SWGC.fit(MSTWeatherGen(; regimes = short, variables = model.variables),
            data, MSTFit(covariance = FAST); seed = 1, verbose = false)
        winter = [month(d) in (12, 1, 2) ? 1 : path[2][n] for (n, d) in enumerate(dts)]
        @test_throws "every label must occur in every month" SWGC.fit(MSTWeatherGen(; regimes = (dts, winter),
            season = 1, variables = (RR = ZeroInflated(Parametric(Gamma; season = 1); season = 1),
            TX = Parametric(Normal; season = 1))), data, MSTFit(covariance = FAST); seed = 1, verbose = false)
        @test_throws "months 6, 7, 8, 9, 10, 11 are in no group" MSTWeatherGen(; season = Seasons(DJF = (12, 1, 2), MAM = 3:5),
            variables = model.variables)
        nocoords = SWGC.WeatherData((RR = data[:RR], TX = data[:TX]), dts)
        @test_throws "needs the coordinates of the stations" SWGC.fit(model, nocoords; seed = 1, verbose = false)
        @test_logs (:warn, r"order = 1") match_mode = :any SWGC.fit(MSTWeatherGen(; regimes = path, season = 0, variables = model.variables),
            data[Date(2000):Day(1):Date(2000, 12, 31)], MSTFit(covariance = PairwiseCensored(pairs = SampledPairs(ncenters = 2,
            npartners = 2), maxlag = 2, maxiters = 1)); seed = 1, verbose = false)
        # the algorithm is checked against the model before the fit
        @test_throws "names WIND, which is not a variable" SWGC.fit(model, data, MSTFit(shrinkage = (WIND = Shrink(1.0),));
            seed = 1, verbose = false)
    end
end
