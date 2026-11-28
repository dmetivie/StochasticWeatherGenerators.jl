# dependences of the amounts defined by a user: one with the defaults of the protocol and one that is composite
struct _NoDep end
struct _FlatDep <: B.AbstractDependence end
struct _CompDep <: B.AbstractDependence end
B.amount_dependence(::_FlatDep) = true
B.amount_dependence(::_CompDep) = true
B.dependence_likelihood_kind(::_CompDep) = :composite
B.dependence_capabilities(::_CompDep) = (sequential_only = true,)

# a dependence that needs the dry probabilities and keeps what the block hands it
struct _PdryDep <: B.AbstractDependence end
const _SEEN = Ref{Any}(nothing)
B.amount_dependence(::_PdryDep) = true
B.needs_pdry(::_PdryDep) = true
B.fit_amount_dependence(::_PdryDep, ctx, a) = (data = a, ctx = ctx)
function B.simulate_amount_levels!(rng, U, ::_PdryDep, θ, s)
    _SEEN[] = s
    for n in axes(U, 2), i in axes(U, 1)
        U[i, n] = s.O[i, s.M+n] ? 0.5 : NaN
    end
    return U
end
# a dependence whose check refuses the data
struct _CheckDep <: B.AbstractDependence end
B.amount_dependence(::_CheckDep) = true
B.check_amount_dependence(::_CheckDep, rain, data) = throw(ArgumentError("_CheckDep refuses this data"))

# the sampler of the amounts of version 1.0, on a stream
function levels_of_1_0(rng, O, M, cop, z, n2t)
    D, L = size(O, 1), size(O, 2) - M
    x, U = zeros(D), fill(NaN, D, L)
    for n in 1:L
        any(view(O, :, M + n)) || continue
        cop !== nothing ? B.draw!(rng, x, cop, B.group_index(cop, z[n], n2t[n])) : randn!(rng, x)
        for s in 1:D
            O[s, M+n] && (U[s, n] = cdf(Normal(), x[s]))
        end
    end
    return U
end

@testset "amount-dependence protocol" begin

    @testset "defaults" begin
        @test !B.amount_dependence(nothing) && !B.amount_dependence(_NoDep()) && B.amount_dependence(MultisiteGaussian())
        @test !B.needs_pdry(nothing) && !B.needs_pdry(MultisiteGaussian()) && !B.needs_pdry(_FlatDep())
        @test B.dependence_likelihood_kind(nothing) === :conditional && B.dependence_likelihood_kind(MultisiteGaussian()) === :conditional
        @test B.dependence_capabilities(nothing) == (;) && B.dependence_capabilities(MultisiteGaussian()) == (;)
        @test B.check_amount_dependence(MultisiteGaussian(), Rain(), nothing) === nothing
        err = try B.fit_amount_dependence(_FlatDep(), nothing, nothing) catch e e end
        @test err isa ArgumentError && occursin("_FlatDep", err.msg)
        err = try B.simulate_amount_levels!(Random.Xoshiro(1), zeros(1, 1), _FlatDep(), nothing, nothing) catch e e end
        @test err isa ArgumentError && occursin("_FlatDep", err.msg)
        err = try B.dependence_correlation(_NoDep()) catch e e end
        @test err isa ArgumentError && occursin("not available", err.msg)
        ctx = B.FitContext(fixture_data().wd; name = :RR, solver = nothing)
        @test B.fit_solver(ctx) isa typeof(SWGC.default_solver())
        @test B.fit_solver(B.FitContext(fixture_data().wd; name = :RR, solver = LBFGS())) isa LBFGS
    end

    @testset "a Rain takes any dependence of the amounts" begin
        r = Rain(copula = _FlatDep())
        @test r.copula isa _FlatDep
        @test_throws ArgumentError Rain(copula = _NoDep())
        @test_throws ArgumentError Rain(copula = LogitLeastSquares())
        @test_throws ArgumentError Rain(copula = MultisiteGaussian(estimator = PearsonResiduals()))
        # the kind and the capabilities of the block come from its dependence
        @test SWGC.likelihood_kind(Rain()) === :conditional && SWGC.likelihood_kind(r) === :conditional
        @test SWGC.capabilities(Rain()) == (;)
        @test SWGC.likelihood_kind(Rain(copula = _CompDep())) === :composite
        @test SWGC.capabilities(Rain(copula = _CompDep())) == (sequential_only = true,)
        @test SWGC.likelihood_kind(Rain(copula = nothing)) === :conditional
        # the generator is as weak as its weakest block, and :composite is weaker than :plugin and :conditional
        @test SWGC.likelihood_kind(ProductGenerator(; RR = Rain(copula = _CompDep()))) === :composite
        @test SWGC.likelihood_kind(ProductGenerator(Regimes(K = 2); RR = Rain(copula = _CompDep()))) === :composite
        @test SWGC.likelihood_kind(ProductGenerator(Regimes(K = 2); RR = Rain())) === :plugin
        # K is resolved for the dependences that do not know about it
        res = B._resolve_product(ProductGenerator(Regimes(K = 3); RR = Rain(copula = _FlatDep())), fixture_data().wd)
        @test res.blocks.RR.copula isa _FlatDep
    end

    @testset "the Gaussian and independent paths draw as version 1.0 did" begin
        rng0 = Random.Xoshiro(21)
        D, L, M, K = 4, 40, 2, 3
        O = rand(rng0, Bool, D, M + L)
        O[:, M+7] .= false                                         # a day without a wet site draws nothing
        z, n2t = rand(rng0, 1:K, L), rand(rng0, 1:366, L)
        C = [Matrix(1.0I, D, D) + 0.3 * (ones(D, D) - I) for _ in 1:K]
        for dep in (MultisiteGaussian(by = :regime), nothing)
            θ = dep === nothing ? nothing : B.GaussianDependenceParams(:regime, C, ())
            U = fill(NaN, D, L)
            r1 = Random.Xoshiro(5)
            B.simulate_amount_levels!(r1, U, dep, θ, B.AmountSimData(O, M, nothing, z, n2t, nothing))
            r2 = Random.Xoshiro(5)
            ref = levels_of_1_0(r2, O, M, θ, z, n2t)
            @test isequal(U, ref) && rand(r1) == rand(r2)           # the same levels and the same number of draws
            @test all(isnan, U[:, 7]) && all(isnan(U[s, n]) == !O[s, M+n] for s in 1:D, n in 1:L)
            # a given noise replaces the draws and consumes nothing
            X = randn(Random.Xoshiro(6), D, L)
            r3 = Random.Xoshiro(5)
            U3 = fill(NaN, D, L)
            B.simulate_amount_levels!(r3, U3, dep, θ, B.AmountSimData(O, M, nothing, z, n2t, X))
            @test all(U3[s, n] == cdf(Normal(), X[s, n]) for n in 1:L, s in 1:D if O[s, M+n]) && rand(r3) == rand(Random.Xoshiro(5))
            # a generator as the noise is drawn from instead of the stream of the block
            r4, r5 = Random.Xoshiro(5), Random.Xoshiro(9)
            U4 = fill(NaN, D, L)
            B.simulate_amount_levels!(r4, U4, dep, θ, B.AmountSimData(O, M, nothing, z, n2t, r5))
            @test isequal(U4, levels_of_1_0(Random.Xoshiro(9), O, M, θ, z, n2t)) && rand(r4) == rand(Random.Xoshiro(5))
        end
        # a day that is never wet: nothing is drawn at all
        Odry = falses(D, M + L) |> Matrix{Bool}
        Ud = fill(NaN, D, L)
        rd = Random.Xoshiro(2)
        B.simulate_amount_levels!(rd, Ud, nothing, nothing, B.AmountSimData(Odry, M, nothing, z, n2t, nothing))
        @test all(isnan, Ud) && rand(rd) == rand(Random.Xoshiro(2))
    end

    @testset "a Rain block hands the dry probabilities to its dependence" begin
        fd = fixture_data()
        wd, z = fd.wd, fd.z
        N = length(z)
        for M in (1, 2)
            b = Rain(occurrence = Occurrence(memory = M, from = :data), copula = _PdryDep())
            ctx = B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS())
            θ = B.fit_block(b, ctx)
            a = θ.copula.data
            @test a isa B.AmountFitData && a.days == (M+1):N && a.K == 2 && a.T == 366 && a.amount === b.amount
            @test a.RR == Matrix{Float64}(wd[:RR]) && a.wet == (a.RR .> 0) && a.z == z && a.n2t == ctx.n2t
            @test a.caches.expmix !== nothing && a.caches.laws === nothing && θ.copula.ctx === ctx
            @test all(isnan, a.pdry[:, 1:M]) && !any(isnan, a.pdry[:, (M+1):N])
            # the dry probability by hand from the wet probabilities of the occurrence
            Y = a.RR .> 0
            P = θ.occurrence.P
            for n in (M+1):37:N, s in 1:3
                h = 1 + sum(Y[s, n-i] * 2^(M - i) for i in 1:M)
                @test a.pdry[s, n] == 1 - P[z[n], s, h, ctx.n2t[n]]
            end
        end
        # the first days are the lags when there is no past, and the past gives the lags otherwise
        past = (RR = Float64.(wd[:RR][:, 1:2]),)
        wd2 = WeatherData((RR = Matrix{Float64}(wd[:RR][:, 3:end]),), dates(wd)[3:end]; stations = stations(wd))
        b2 = Rain(occurrence = Occurrence(memory = 2, from = :data), copula = _PdryDep())
        θ2 = B.fit_block(b2, B.FitContext(wd2; name = :RR, z = z[3:end], K = 2, past, solver = LBFGS()))
        a2 = θ2.copula.data
        @test a2.days == 1:(N-2) && !any(isnan, a2.pdry)
        P2, Y2 = θ2.occurrence.P, wd[:RR] .> 0
        for n in (1, 2, 500), s in 1:3
            h = 1 + Y2[s, n+1] * 2 + Y2[s, n]
            @test a2.pdry[s, n] == 1 - P2[z[n+2], s, h, a2.n2t[n]]
        end
        # monthly tables are indexed by the month
        bm = Rain(occurrence = Occurrence(season = Monthly(), from = :data), copula = _PdryDep())
        ctx1 = B.FitContext(wd; name = :RR, z = ones(Int, N), K = 1, solver = LBFGS())
        θm = B.fit_block(bm, ctx1)
        am = θm.copula.data
        Ym = am.RR .> 0
        @test size(θm.occurrence.P, 4) == 12 && !any(isnan, am.pdry[:, 2:end])
        for n in (2, 300, 1500), s in 1:3
            @test am.pdry[s, n] == 1 - θm.occurrence.P[1, s, 1+Ym[s, n-1], B.month_of_index(am.n2t[n])]
        end
    end

    @testset "the simulation computes the dry probabilities and gives them to its dependence" begin
        fd = fixture_data()
        wd, z = fd.wd, fd.z
        b = Rain(occurrence = Occurrence(memory = 2, from = :data), copula = _PdryDep())
        θ = B.fit_block(b, B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS()))
        dts = Date(2007, 1, 1):Day(1):Date(2007, 3, 31)
        L = length(dts)
        t = [SWGC.period_index(SWGC.Leap366(), d) for d in dts]
        zs = rand(Random.Xoshiro(1), 1:2, L)
        past = (RR = Float64.(wd[:RR][:, end-1:end]),)
        out = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, name = :RR)
        O = out.derived[:occurrence]
        pd = out.derived[:pdry]
        @test size(pd) == (3, L) && !any(isnan, pd) && all(0 .<= pd .<= 1)
        s = _SEEN[]
        @test s isa B.AmountSimData && s.M == 2 && s.pdry === pd && s.z == zs && s.n2t == t && s.noise === nothing
        @test s.O[:, 1:2] == (past.RR .> 0) && s.O[:, 3:end] == O
        Oall = [past.RR .> 0 O]
        for n in (1, 2, 30, L), i in 1:3
            h = 1 + Oall[i, n+1] * 2 + Oall[i, n]
            @test pd[i, n] == 1 - θ.occurrence.P[zs[n], i, h, t[n]]
        end
        # the amounts are the quantiles of their laws at the level the dependence gave
        for i in findall(O)
            ss, n = Tuple(i)
            @test out.values.RR[i] == B._amount_quantile(θ, zs[n], t[n], ss, 0.5)
        end
        @test all(out.values.RR[.!O] .== 0)
        # a block without a dependence that needs them leaves them out
        @test !haskey(B.simulate_block_noise(Rain(occurrence = Occurrence(memory = 2, from = :data)), B.fit_block(
            Rain(occurrence = Occurrence(memory = 2, from = :data)), B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS()));
            dates = dts, z = zs, past, name = :RR).derived, :pdry)
    end

    @testset "a Bool occurrence is the occurrence" begin
        fd = fixture_data()
        wd, z = fd.wd, fd.z
        b = Rain(occurrence = Occurrence(from = :data), copula = MultisiteGaussian(independent = :last))
        θ = B.fit_block(b, B.FitContext(wd; name = :RR, z, K = 2, solver = LBFGS()))
        dts = Date(2007, 1, 2):Day(1):Date(2007, 2, 20)
        L = length(dts)
        zs = rand(Random.Xoshiro(1), 1:2, L)
        past = (RR = Float64.(wd[:RR][:, end:end]),)
        Ob = rand(Random.Xoshiro(2), Bool, 3, L)
        X = randn(Random.Xoshiro(3), 3, L)
        out = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, noise = (occurrence = BitMatrix(Ob), amount = X), name = :RR)
        @test out.derived[:occurrence] == Ob && all((out.values.RR .> 0) .== Ob)
        # the same as the uniforms that give this occurrence
        U = ifelse.(Ob, 0.0, 1.0)
        out2 = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, noise = (occurrence = U, amount = X), name = :RR)
        @test out2.derived[:occurrence] == Ob && out2.values.RR == out.values.RR
        # without the amount noise the amounts come from the stream of the block
        out3 = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, noise = (occurrence = Matrix{Bool}(Ob),), name = :RR)
        @test out3.derived[:occurrence] == Ob && count(>(0), out3.values.RR) == count(Ob)
        # the noise of the amounts alone leaves the occurrence to the stream
        out4 = B.simulate_block_noise(b, θ; dates = dts, z = zs, past, noise = (amount = X,), name = :RR)
        @test size(out4.derived[:occurrence]) == (3, L)
        @test_throws DimensionMismatch B.simulate_block_noise(b, θ; dates = dts, z = zs, past,
            noise = (occurrence = trues(3, L - 1),), name = :RR)
        # a Bool occurrence also replaces the draws of a spatial occurrence
        rng = Random.Xoshiro(2)
        K, D = 2, 3
        sp = SPSM.SmoothARPeriodicHMMSpatial(fill(0.5, K), 0.5 .* randn(rng, K, K - 1, 3), 0.5 .* randn(rng, K, D, 2, 3),
            0.3 .* randn(rng, K, 3), 366, [0.0 1 2; 1 0 1; 2 1 0]; QMC_m = 5)
        n = 120
        src = Regimes(sp, (DATE = collect(dates(wd))[1:n], z = rand(rng, 1:K, n)); stations = ["1", "2", "3"])
        g = SWGC.fit(wd[dates(wd)[1]:Day(1):dates(wd)[n]], ProductGenerator(src; RR = Rain(amount = nothing, copula = nothing));
            seed = 1, solver = LBFGS(), verbose = false)
        bs = g[:RO].spec
        @test g[:RO].occurrence.delegate
        Os = rand(Random.Xoshiro(4), Bool, 3, 10)
        outs = B.simulate_block_noise(bs, g[:RO].θ; dates = Date(2007, 1, 1):Day(1):Date(2007, 1, 10), z = ones(Int, 10), K = 2,
            noise = (occurrence = Os,), name = :RR)
        @test outs.derived[:occurrence] == Os && outs.values.RO == Float64.(Os)
    end

    @testset "resolve asks the dependence to check the data" begin
        wd = fixture_data().wd
        err = try SWGC.resolve(ProductGenerator(; RR = Rain(copula = _CheckDep())), wd) catch e e end
        @test err isa ArgumentError && occursin("_CheckDep refuses", err.msg)
        # a dependence without a check accepts the data
        @test SWGC.resolve(ProductGenerator(; RR = Rain(copula = _PdryDep())), wd) isa ProductGenerator
        @test SWGC.resolve(ProductGenerator(; RR = Rain()), wd) isa ProductGenerator
    end

    @testset "dry probability" begin
        rng = Random.Xoshiro(4)
        K, D, L = 2, 3, 12
        for M in (0, 1, 2)
            H = 1 << M
            P = 0.2 .+ 0.6 .* rand(rng, K, D, H, 366)
            O = rand(rng, Bool, D, M + L)
            z, n2t = rand(rng, 1:K, L), rand(rng, 1:366, L)
            pd = B.dry_probability(P, O, M, z, n2t)
            @test size(pd) == (D, L) && eltype(pd) == Float64
            for n in 1:L, s in 1:D
                h = 1 + sum(O[s, M+n-i] * 2^(M - i) for i in 1:M; init = 0)          # the newest day is the most significant bit
                @test pd[s, n] == 1 - P[z[n], s, h, n2t[n]]
            end
        end
        # monthly tables are read by the month of the period index
        Pm = 0.2 .+ 0.6 .* rand(rng, K, D, 2, 12)
        O = rand(rng, Bool, D, 1 + L)
        z, n2t = rand(rng, 1:K, L), rand(rng, 1:366, L)
        pm = B.dry_probability(Pm, O, 1, z, n2t; monthly = true)
        @test all(pm[s, n] == 1 - Pm[z[n], s, 1 + O[s, n], B.month_of_index(n2t[n])] for n in 1:L, s in 1:D)
        # the paper code of one day of memory, on the evaluated K×T×D×2 array
        Bk = permutedims(0.2 .+ 0.6 .* rand(rng, K, D, 2, 366), (1, 4, 2, 3))
        Y, Yp = rand(rng, Bool, D, L), rand(rng, Bool, D, 1)
        pp = B.dry_probability(Bk, z, Y, Yp, n2t)
        @test pp == B.dry_probability(permutedims(Bk, (1, 3, 4, 2)), [Yp Y], 1, z, n2t)
        # a mismatch of sizes is refused
        @test_throws DimensionMismatch B.dry_probability(Pm, O[:, 1:end-1], 1, z, n2t; monthly = true)
        @test_throws ArgumentError B.dry_probability(permutedims(0.5 .* ones(K, D, 4, 366), (1, 4, 2, 3)), z, Y, Yp, n2t)
    end

    @testset "data carriers" begin
        a = B.AmountFitData(ones(2, 5), trues(2, 5), 2:5, fill(0.5, 2, 5), ones(Int, 5), ones(Int, 5), 1, 366,
            nothing, nothing, (laws = nothing, expmix = nothing, mixtures = nothing))
        @test a.days == 2:5 && size(a.RR) == (2, 5) && a.K == 1 && a.T == 366
        s = B.AmountSimData(trues(2, 6), 1, nothing, ones(Int, 5), ones(Int, 5), nothing)
        @test size(s.O) == (2, 6) && s.M == 1 && s.pdry === nothing
    end
end
