# Shared test helpers: toy weather data for the resolution of the blocks.

const FIX = normpath(joinpath(@__DIR__, "..", "..", "..", "test", "reference", "fixtures"))

readfix(name) = JSON.parsefile(joinpath(FIX, name))

# weather data of 2 stations over 10 days, one random matrix per variable; `kinds` declares the extra columns
function toy_data(vars::Symbol...; kinds = (;))
    dts = Date(2001, 1, 1):Day(1):Date(2001, 1, 10)
    rng = Xoshiro(1)
    values = NamedTuple{vars}(ntuple(_ -> 1.0 .+ rand(rng, 2, length(dts)), length(vars)))
    return WeatherData(values, dts; kinds)
end

# ---------------------------------------------------------------- the legacy fixtures (3 stations, 2001-2006, 2 regimes)

# the fixture data and its true regime per day
function fixture_data()
    f = CSV.File(joinpath(FIX, "data.csv"))
    wd = WeatherData(f; variables = [:RR, :TX, :TN, :QQ, :ETPP], verbose = false)
    first_station = first(stations(wd))
    rows = sort!([(r.DATE, r.z) for r in f if r.STAID == first_station]; by = first)
    @assert [r[1] for r in rows] == dates(wd)
    return (wd = wd, z = Int[r[2] for r in rows])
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
        A[I] = e === nothing ? NaN : e   # null stands for NaN
    end
    return A
end

# the emission HMM of the legacy fit and its starting point
function fixture_hmm(key = nothing)
    ref = readfix("hmm_occurrence.json")
    r = key === nothing ? ref : ref[key]
    return SPSM.SmoothARPeriodicHMM(Float64.(r["a"]), nestedarray(r["theta_A"]), nestedarray(r["theta_B"]), 366)
end

# the legacy fit, as a generator: frozen true regimes, every other block by default, the rain occurrence refitted
fixture_spec() = (fd = fixture_data();
    RegimeHMM(regimes = Regimes(fixture_hmm(), (DATE = collect(dates(fd.wd)), z = fd.z)), RR = Rain()))
const FIXTURE_ALG = TwoStage(RR = (occurrence = OccurrenceFit(from = :data),))

const FIXTURE_FIT = Ref{Any}(nothing)
function fixture_fit()
    FIXTURE_FIT[] === nothing && (FIXTURE_FIT[] = fit(fixture_spec(), fixture_data().wd, FIXTURE_ALG; solver = LBFGS(),
        seed = 1, verbose = false))
    return FIXTURE_FIT[]
end

function fixture_pcurves()
    P = zeros(2, 3, 2, 366)
    for r in CSV.File(joinpath(FIX, "rain_occurrence_curves.csv"))
        P[r.k, r.STAID, r.h, r.t] = r.p
    end
    return P
end

function fixture_amount_curves()
    w, sc = zeros(2, 366, 2, 3), zeros(2, 366, 2, 3)
    for r in CSV.File(joinpath(FIX, "rain_amounts_curves.csv"))
        w[:, r.t, r.k, r.STAID] = [r.weight1, 1 - r.weight1]
        sc[:, r.t, r.k, r.STAID] = [r.scale1, r.scale2]
    end
    return w, sc
end

# the curves of ar1_curves.csv as K×T×D arrays, for one variable
function fixture_ar1_curves(var::AbstractString; K = 2, D = 3)
    μ, ρ, σ = (zeros(K, 366, D) for _ in 1:3)
    for r in CSV.File(joinpath(FIX, "ar1_curves.csv"))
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
        μ[:, :, s], ρ[:, :, s], σ[:, :, s] = B._curve_kt(models[s], :μ, 2), B._curve_kt(models[s], :ρ, 2),
            B._curve_kt(models[s], :σ, 2)
    end
    return B.AR1Params(models, μ, ρ, σ, Any[], nothing, clip, 0.0, 0, 0)
end

# the curves of tn_curves.csv as K×T×D arrays
function fixture_tn_curves()
    α, θ, ρ = (zeros(2, 366, 3) for _ in 1:3)
    for r in CSV.File(joinpath(FIX, "tn_curves.csv"))
        α[r.k, r.t, r.STAID], θ[r.k, r.t, r.STAID], ρ[r.k, r.t, r.STAID] = r.alpha, r.theta, r.rho_TX_DT
    end
    return α, θ, ρ
end

# DifferenceParams built from the coefficients of tn.json and cor_txtn.json
function fixture_difference_params()
    tn, cr = readfix("tn.json"), readfix("cor_txtn.json")
    models = Any[]
    u = zeros(3, 2, 3)
    for s in 1:3
        m = B._distribution_model(Gamma, 366, 2, 1)
        c = SPSM.coef(m)
        for k in 1:2
            c.α[:, k] .= Float64.(tn["alpha"][s][k])
            c.θ[:, k] .= Float64.(tn["theta"][s][k])
            u[:, k, s] = Float64.(cr["u"][s][k])
        end
        push!(models, m)
    end
    shape, scale, ρ = (zeros(2, 366, 3) for _ in 1:3)
    for s in 1:3
        shape[:, :, s], scale[:, :, s] = B._curve_kt(models[s], :α, 2), B._curve_kt(models[s], :θ, 2)
        for k in 1:2
            ρ[k, :, s] = [B._rho_t(t / 366, u[:, k, s]) for t in 1:366]
        end
    end
    return B.DifferenceParams(models, shape, scale, u, ρ, 0.0, 0, 0)
end

# the pathwise simulation of the fixtures: dates, regimes and a column accessor (stations × days)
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
