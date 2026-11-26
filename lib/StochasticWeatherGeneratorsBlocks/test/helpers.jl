# Shared test helpers: the legacy reference fixtures, a JSON reader and the legacy memory-state index.

const FIX = normpath(joinpath(@__DIR__, "..", "..", "..", "test", "reference", "fixtures"))

# the fixture data (3 stations, 2001-2006) and its true regime per day
function fixture_data()
    f = CSV.File(joinpath(FIX, "data.csv"))
    wd = WeatherData(f; variables = [:RR, :TX, :TN, :QQ, :ETPP], verbose = false)
    first_station = first(stations(wd))
    rows = [(r.DATE, r.z) for r in f if r.STAID == first_station]
    sort!(rows; by = first)
    @assert [r[1] for r in rows] == dates(wd)
    return (wd = wd, z = Int[r[2] for r in rows])
end

readfix(name) = JSON.parsefile(joinpath(FIX, name))

# index h of a legacy WGEN state vector (oldest day first), as `1 + Σ s[p-i+1] 2^(p-i)`
legacy_h(state) = (p = length(state); 1 + sum(state[p-i+1] * 2^(p - i) for i in 1:p))

# a fitted generator assembled by hand, for tests of the read-outs
function manual_fit(spec, blocks::NamedTuple; K = 1, history = (;), loglikelihood = -100.0, dof = 10, nobs = 1000,
        source = nothing, path = nothing)
    wd = fixture_data().wd
    src = source === nothing ? B.NoRegimes() : source
    hmm = K > 1 ? SPSM.SmoothARPeriodicHMM(K, length(stations(wd)), 366; memory = 1, season = (A = 1, B = 1)) : nothing
    pth = path === nothing ? ones(Int, 5) : path
    dts = collect(dates(wd))[1:length(pth)]
    R = B.FittedRegimes(src, hmm, K, fill(1 / K, K, K, 366), pth, dts, pth, dts, fill(1 / K, K, 366), fill(1 / K, K),
        nothing, 0, nothing, false)
    fb = map(b -> B.FittedBlock(b, (marker = 1,), -10.0, 2, 100), blocks)
    params = B.ProductParams(R, fb, collect(keys(blocks)), 1, nothing)
    info = SWGC.FitInfo(wd; loglikelihood, dof, nobs, history)
    return SWGC.FittedGenerator(spec, params, info)
end

# spec objects of every type, for the printing and persistence round trips
function spec_examples()
    return Any[
        Occurrence(), Occurrence(memory = 2, season = 3, from = :data, counting = :legacy),
        Occurrence(season = Monthly(), copula = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 100))),
        Mixture(Exponential, 2), Mixture(Gamma, 3; season = 2), Mixture(Exponential, Gamma; season = 2),
        Mixture(Weibull, LogNormal, Exponential; em = (maxiter = 50, tol = 1e-3, robust = false)),
        Rain(), Rain(amount = nothing, copula = nothing), Rain(occurrence = Occurrence(memory = 2), amount = Mixture(Gamma, 2)),
        Rain(copula = MultisiteGaussian(by = :month, estimator = PairwiseRank(), independent = (1, 3))),
        Temperature(), Temperature(season = 2), Temperature(season = (μ = 2, ρ = 1, σ = 1)),
        Temperature(season = (μ = 2, ρ = 0, σ = 1)), Temperature(season = 0), Occurrence(memory = 0, season = 0),
        Regimes(season = 0), Difference(:TX; season = 0, coupling_season = 0), Mixture(Exponential, 2; season = 0),
        Temperature(copula = nothing), Variable(Normal; clip = 0.0), Variable(Normal; clip = 0.0, season = 3),
        Difference(:TX), Difference(:TN, Gamma; season = 2, coupling_season = 2),
        Difference(:TX; season = (α = 1, θ = 2)),
        MultisiteGaussian(), MultisiteGaussian(by = :month), MultisiteGaussian(by = :pooled, estimator = PearsonResiduals()),
        MultisiteGaussian(independent = :last), MultisiteGaussian(independent = (2, 4)),
        PairwiseRank(), PearsonResiduals(), MomentMatching(), MomentMatching(nsim = 50, maxiter = 10, bracket = (-0.9, 0.9)),
        Monthly(), AR1(), NoRegimes(), TwoStage(), B.Unstructured(), B.Viterbi(), B.BIC(), B.BaumWelch(),
        Regimes(), Regimes(K = 2), Regimes(K = 2:6), Regimes(K = 3, season = 2, order_by = :none, ref_station = 2),
        Regimes(em = (maxiter = 100, tol = 1e-4, robust = false)),
        Regimes(init = SPSM.SliceEM([0], 2, 0.5)),
        ProductGenerator(), ProductGenerator(NoRegimes(); RR = Rain(), TX = Temperature()),
        ProductGenerator(Regimes(K = 3); RR = Rain(), TX = Temperature(season = 2), TN = Difference(:TX)),
    ]
end

# an array from nested JSON vectors, `x[i][j][k]` becoming `A[i, j, k]`
function nestedarray(x)
    dims = Int[]
    v = x
    while v isa AbstractVector
        push!(dims, length(v))
        v = v[1]
    end
    A = Array{Float64}(undef, dims...)
    for I in CartesianIndices(A)
        e = x
        for i in Tuple(I)
            e = e[i]
        end
        A[I] = e
    end
    return A
end

# the pathwise simulation of the fixtures: dates, regimes and a column accessor (stations Ã— days)
function fixture_sim()
    f = CSV.File(joinpath(FIX, "sim_pathwise.csv"))
    dts = sort(unique(f.DATE))
    L = length(dts)
    col(name) = (M = zeros(3, L); for r in f; M[r.STAID, Dates.value(r.DATE - first(dts)) + 1] = getproperty(r, name); end; M)
    z = zeros(Int, L)
    for r in f
        z[Dates.value(r.DATE - first(dts)) + 1] = r.z
    end
    return (dates = dts, z = z, col = col)
end
