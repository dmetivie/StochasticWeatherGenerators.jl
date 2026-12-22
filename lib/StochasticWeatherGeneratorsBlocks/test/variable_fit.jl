# the curves of ar1_curves.csv as K×T×D arrays, for one variable
function fixture_ar1_curves(var::AbstractString; K = 2, D = 3)
    f = CSV.File(joinpath(FIX, "ar1_curves.csv"))
    μ, ρ, σ = (zeros(K, 366, D) for _ in 1:3)
    for r in f
        r.var == var || continue
        k = max(r.k, 1)   # the fit without states is stored as k = 0
        μ[k, r.t, r.STAID], ρ[k, r.t, r.STAID], σ[k, r.t, r.STAID] = r.mu, r.rho, r.sigma
    end
    return μ, ρ, σ
end

# AR1Params built from the coefficients of ar1.json, K = 2 states and 3 stations
function fixture_ar1_params(iv::Integer; clip = nothing)
    ref = readfix("ar1.json")
    spec = B._ar1_spec(1, 366)
    models = Any[]
    for s in 1:3
        m = B._ar1_model(spec, 366, 2, (μ = zeros(3), ρ = 0.0, σ = 1.0))
        c = SPSM.coef(m)
        for k in 1:2
            c.μ[:, k] .= Float64.(ref["mu"][iv][s][k])
            c.ρ[:, k] .= Float64.(ref["rho"][iv][s][k])
            c.σ[:, k] .= Float64.(ref["sigma"][iv][s][k])
        end
        push!(models, m)
    end
    μ, ρ, σ = (zeros(2, 366, 3) for _ in 1:3)
    for s in 1:3
        μ[:, :, s], ρ[:, :, s], σ[:, :, s] = B._curve_kt(models[s], :μ, 2), B._curve_kt(models[s], :ρ, 2), B._curve_kt(models[s], :σ, 2)
    end
    return B.AR1Params(models, μ, ρ, σ, Any[], nothing, clip, 0.0, 0, 0)
end

@testset "AR(1) fits against the legacy fixtures (L1)" begin
    fd = fixture_data()
    wd, z = fd.wd, fd.z
    N = length(z)
    ref = readfix("ar1.json")
    n2t = [SWGC.period_index(SWGC.Leap366(), d) for d in dates(wd)]
    for (iv, v) in enumerate((:TX, :QQ, :ETPP))
        ctx = B.FitContext(wd; name = v, z, K = 2, solver = LBFGS())
        θ = B.fit_block(Temperature(), ctx)
        @test θ isa B.AR1Params && θ.clip === nothing && θ.dependence.by === :regime && θ.dependence.independent == ()
        μ, ρ, σ = fixture_ar1_curves(String(v))
        @test isapprox(θ.μ, μ; rtol = 1e-4, atol = 1e-6) && isapprox(θ.ρ, ρ; rtol = 1e-4, atol = 1e-6)
        @test isapprox(θ.σ, σ; rtol = 1e-4)
        for s in 1:3, k in 1:2
            c = SPSM.coef(θ.models[s])
            @test isapprox(c.μ[:, k], Float64.(ref["mu"][iv][s][k]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.ρ[:, k], Float64.(ref["rho"][iv][s][k]); rtol = 1e-4, atol = 1e-6)
            @test isapprox(c.σ[:, k], Float64.(ref["sigma"][iv][s][k]); rtol = 1e-4, atol = 1e-6)
        end
        @test θ.nobs == 3 * (N - 1) && θ.dof == 3 * 18 && isfinite(θ.loglik)
        @test length(θ.init) == 3 && all(i -> keys(i) == (:μ, :ρ, :σ), θ.init)

        # the residuals of the fixture curves, with a zero first column, are the legacy residuals of cov_ar1
        X = Float64.(wd[v])
        covref = readfix("ar1_cov.json")["cov"][iv]
        εl, maskl = B._ar1_residuals(μ, ρ, σ, X, nothing, z, n2t)
        @test !any(maskl[:, 1]) && all(maskl[:, 2:end]) && all(εl[:, 1] .== 0)
        for k in 1:2
            @test isapprox(cov(permutedims(εl[:, findall(==(k), z)])), nestedarray(covref)[k, :, :]; rtol = 1e-10)
        end
        # the same with the fitted curves, to the precision of the fit
        εf, maskf = B._ar1_residuals(θ.μ, θ.ρ, θ.σ, X, nothing, z, n2t)
        for k in 1:2
            @test isapprox(cov(permutedims(εf[:, findall(==(k), z)])), nestedarray(covref)[k, :, :]; rtol = 1e-4)
        end
        # the stored correlation is the correlation of the residuals without the zero first one (fixed defect)
        for k in 1:2
            days = [n for n in findall(==(k), z) if n > 1]
            S = cov(permutedims(εf[:, days]))
            @test isapprox(θ.dependence.estimated[k], S ./ sqrt.(diag(S) * transpose(diag(S))); rtol = 1e-12)
        end
    end

    @testset "TX_no_z: one state" begin
        ctx = B.FitContext(wd; name = :TX, K = 1, solver = LBFGS())
        θ = B.fit_block(Temperature(dependence = nothing), ctx)
        μ, ρ, σ = fixture_ar1_curves("TX_no_z"; K = 1, D = 1)
        @test size(θ.μ) == (1, 366, 3) && θ.dependence === nothing
        @test isapprox(θ.μ[:, :, 1], μ[:, :, 1]; rtol = 1e-4, atol = 1e-6) && isapprox(θ.ρ[:, :, 1], ρ[:, :, 1]; rtol = 1e-4, atol = 1e-6)
        @test isapprox(θ.σ[:, :, 1], σ[:, :, 1]; rtol = 1e-4)
    end

    @testset "the day before the window is the previous value (D9)" begin
        d = dates(wd)
        win = B.FitContext(wd[d[11]:Day(1):d[end]]; name = :TX, z = z[11:end], K = 2, solver = LBFGS(),
            past = (TX = Float64.(wd[:TX][:, 10:10]),))
        θw = B.fit_block(Temperature(dependence = nothing), win)
        @test θw.nobs == 3 * (N - 10)
        nopast = B.FitContext(wd[d[11]:Day(1):d[end]]; name = :TX, z = z[11:end], K = 2, solver = LBFGS())
        @test B.fit_block(Temperature(dependence = nothing), nopast).nobs == 3 * (N - 11)
    end

    @testset "season as a NamedTuple, degree 2, and a regime without days (D10)" begin
        ctx = B.FitContext(wd; name = :TX, z, K = 2, solver = LBFGS())
        θ = B.fit_block(Temperature(season = (μ = 2, ρ = 1, σ = 1), dependence = nothing), ctx)
        @test length(SPSM.coef(θ.models[1]).μ) == 5 * 2 && length(SPSM.coef(θ.models[1]).ρ) == 3 * 2 && θ.dof == 3 * (10 + 6 + 6)
        z3 = [k == 2 ? 3 : 1 for k in z]
        ctx3 = B.FitContext(wd; name = :TX, z = z3, K = 3, solver = LBFGS())
        θ3 = @test_logs (:warn, r"regime\(s\) 2 have fewer than 2 days") match_mode = :any B.fit_block(Temperature(), ctx3)
        # the regime without days takes the fit of all days
        θp = B.fit_block(Temperature(dependence = nothing), B.FitContext(wd; name = :TX, K = 1, solver = LBFGS()))
        @test isapprox(θ3.μ[2, :, :], θp.μ[1, :, :]; rtol = 1e-6, atol = 1e-8)
        @test isapprox(θ3.ρ[2, :, :], θp.ρ[1, :, :]; rtol = 1e-6, atol = 1e-8)
        @test size(θ3.dependence.estimated[2]) == (3, 3) && all(isfinite, θ3.dependence.estimated[2])
    end
end

@testset "AR(1) sampler against the legacy pathwise simulation (L2)" begin
    sim = fixture_sim()
    ref = readfix("sim_pathwise.json")
    for (iv, v) in enumerate((:TX, :QQ, :ETPP))
        θ = fixture_ar1_params(iv; clip = v === :TX ? nothing : 0.0)
        μ, ρ, σ = fixture_ar1_curves(String(v))
        @test isapprox(θ.μ, μ; rtol = 1e-12, atol = 1e-14) && isapprox(θ.ρ, ρ; rtol = 1e-12) && isapprox(θ.σ, σ; rtol = 1e-12)
        eps = sim.col(Symbol("eps_", v == :TX ? "TX" : String(v)))
        X = sim.col(v)
        y1 = reshape(Float64.(ref["y1"][String(v)]), 3, 1)
        dts = sim.dates[2:end]
        out = B.simulate_block_noise(Temperature(clip = v === :TX ? nothing : 0.0, dependence = nothing), θ; dates = dts,
            z = sim.z[2:end], past = NamedTuple{(v,)}((y1,)), noise = eps[:, 2:end], name = v)
        @test isapprox(out.values[v], max.(X[:, 2:end], v === :TX ? -Inf : 0.0); rtol = 1e-12)
        @test out.innovations == eps[:, 2:end]
    end

    @testset "the clip leaves the recursion unclipped" begin
        θ = fixture_ar1_params(1)
        L = 200
        dts = Date(2007, 1, 2):Day(1):Date(2007, 1, 2) + Day(L - 1)
        ε = randn(Random.Xoshiro(1), 3, L)
        past = (TX = fill(-3.0, 3, 1),)
        free = B.simulate_block_noise(Temperature(dependence = nothing), θ; dates = dts, z = ones(Int, L), past, noise = ε, name = :TX)
        c = median(free.values.TX)
        clipped = B.simulate_block_noise(Temperature(clip = c, dependence = nothing), fixture_ar1_params(1; clip = c); dates = dts, z = ones(Int, L), past,
            noise = ε, name = :TX)
        @test clipped.values.TX == max.(free.values.TX, c) && any(free.values.TX .< c)
        @test clipped.innovations == ε && free.innovations == ε
    end

    @testset "burn-in start follows the first regime (D15)" begin
        # states differing by σ only: the first value has the stationary law of the state of the first day
        spec = B._ar1_spec(1, 366)
        m = B._ar1_model(spec, 366, 2, (μ = zeros(3), ρ = 0.5, σ = 1.0))
        c = SPSM.coef(m)
        c.σ[1, 1] = log(0.1)
        c.σ[1, 2] = log(5.0)
        kt(p) = reshape(B._curve_kt(m, p, 2), 2, 366, 1)
        θ = B.AR1Params([m], kt(:μ), kt(:ρ), kt(:σ), Any[], nothing, nothing, 0.0, 0, 0)
        function first_value(k, i)
            core = SWGC.SimContext([Date(2007, 1, 2)], [2], 0, 1, UInt64(i), nothing, (;), [1], SWGC.Leap366())
            ctx = B.BlockSimContext(core, [2], [k], 2, (;), (;), nothing)
            o = B.simulate_block!(SWGC.stream(core, "TX"), B.BlockOutput((TX = fill(NaN, 1, 1),)), Temperature(dependence = nothing), θ, ctx)
            return o.values.TX[1]
        end
        for k in 1:2
            sd = θ.σ[k, 2, 1] / sqrt(1 - θ.ρ[k, 2, 1]^2)
            ys = [first_value(k, i) for i in 1:4000]
            @test isapprox(std(ys), sd; rtol = 0.08) && abs(mean(ys)) < 4 * sd / sqrt(4000)
        end
    end
end
