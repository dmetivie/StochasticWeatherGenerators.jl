# Legacy golden fixtures: synthetic data, then the fits and samplers of legacy SWG 1.4.0
# (commit bb4d8bf) with SmoothPeriodicStatsModels 4.1.0, written to `fixtures/`.
#
#   julia --project=test/reference test/reference/make_legacy.jl
#
# No network. Every draw comes from a seeded `StableRNG`, so a second run writes the same bytes.
# `README.md` describes each output file.

using StochasticWeatherGenerators
using SmoothPeriodicStatsModels
using SmoothPeriodicStatsModels: AR1, SmoothAR1, SmoothARPeriodicHMM, ARPeriodicHMM, parameters,
    component_coefs, mixtures, ρₜ, curve, fit_mle, viterbi
using Optimization, SimpleNonlinearSolve, OptimizationOptimJL
using CSV, DataFrames, DataFramesMeta, Dates
using Distributions, LinearAlgebra, Random, Statistics
using JSON, SHA, StableRNGs, TOML
using Logging: with_logger, Warn
using Test: TestLogger

const SWG = StochasticWeatherGenerators
const SPSM = SmoothPeriodicStatsModels
const EXT = Base.get_extension(SWG, :SmoothPeriodicStatsModelsExt)
const OUT = joinpath(@__DIR__, "fixtures")

# # Settings

const K = 2                     # regimes
const T = 366                   # period, t = dayofyear_Leap(date)
const DEG = 1                   # degree of every trigonometric polynomial
const ORDER = 1                 # memory of the rain occurrences
const SOLVER = LBFGS()
const STAID = [1, 2, 3]
const D = length(STAID)
const DATES = Date(2001, 1, 1):Day(1):Date(2006, 12, 31)
const SIM_DATES = Date(2007, 1, 1):Day(1):Date(2008, 12, 31)
const NSIM = 300                # members of the simulated ensemble (summary statistics)
const SEED = (regimes=101, occurrence=102, rain=103, tx=104, tn=105, qq=106, etpp=107,
    wgen_fit=201, wgen_month=202, wgen_years=203, member=1000)
const ω = 2π / T

isdir(OUT) || mkpath(OUT)

# # Output helpers

# a `K × T × …` array as nested vectors, first index outermost
nest(A::AbstractVector) = collect(A)
nest(A::AbstractArray) = [nest(selectdim(A, 1, i)) for i in axes(A, 1)]

function write_json(name, x)
    open(joinpath(OUT, name), "w") do io
        JSON.json(io, x; pretty=2, inline_limit=100_000)
        println(io)
    end
    return name
end

write_csv(name, df) = (CSV.write(joinpath(OUT, name), df); name)

# # Synthetic data

logistic(x) = 1 / (1 + exp(-x))
Φ(x) = cdf(Normal(), x)

# `D` standard normals with correlation `ρ` between any two: a common factor plus noise
correlated_normals(rng, ρ) = (c = randn(rng); [sqrt(ρ) * c + sqrt(1 - ρ) * randn(rng) for _ in 1:D])

# regime path: two-state Markov chain, `z[1] = 2`, the step leaving `t` uses `t`
function regime_path(rng, n2t)
    z = zeros(Int, length(n2t))
    z[1] = 2
    for n in 2:length(n2t)
        s = cos(ω * (n2t[n-1] - 15))
        p_stay = z[n-1] == 1 ? 0.70 + 0.10s : 0.80 - 0.10s
        z[n] = rand(rng) < p_stay ? z[n-1] : 3 - z[n-1]
    end
    return z
end

const GEN = (
    occ_state=(0.3, -1.5), occ_site=(0.0, -0.3, 0.2), occ_memory=0.8, occ_season=0.5,
    rain_cor=(0.6, 0.3), rain_weight=(0.7, 0.8), rain_scale1=(2.0, 1.0), rain_scale2=(12.0, 6.0),
    tx_site=(11.0, 13.0, 15.0), tx_amplitude=8.0, tx_state=(-1.5, 1.0), tx_sd=(2.5, 2.0),
    tx_ar=0.7, tx_cor=(0.8, 0.7),
    dt_shape=(4.0, 6.0), dt_scale=(1.5, 1.6), dt_cor=(0.5, 0.6),
    qq_state=(0.55, 0.95), qq_ar=0.5, qq_sd=0.2, qq_cor=0.6,
    etpp_state=(0.7, 1.1), etpp_qq=0.8, etpp_sd=0.1,
)

p_wet(k, j, prev, t) = logistic(GEN.occ_state[k] + GEN.occ_site[j] + GEN.occ_memory * prev +
                                GEN.occ_season * cos(ω * (t - 30)))

rain_weight(k, t) = GEN.rain_weight[k] + 0.1sin(ω * t)
rain_scales(k, t) = (1 + 0.3cos(ω * (t - 250))) .* (GEN.rain_scale1[k], GEN.rain_scale2[k])

# quantile of `α Exp(θ₁) + (1 - α) Exp(θ₂)` by bisection
function mixture_quantile(u, α, θ₁, θ₂)
    F(r) = 1 - α * exp(-r / θ₁) - (1 - α) * exp(-r / θ₂)
    lo, hi = 0.0, -max(θ₁, θ₂) * log1p(-u)
    for _ in 1:200
        mid = (lo + hi) / 2
        F(mid) < u ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

tx_mean(j, k, t) = GEN.tx_site[j] + GEN.tx_amplitude * cos(ω * (t - 200)) + GEN.tx_state[k]
tx_sd(k, t) = GEN.tx_sd[k] + 0.5cos(ω * t)
dt_law(k, t) = Gamma(GEN.dt_shape[k] + cos(ω * (t - 180)), GEN.dt_scale[k])
qq_clear(t) = 16.0 + 11.0cos(ω * (t - 172))
etpp_season(t) = 2.6 + 2.2cos(ω * (t - 190))

function synthetic_data()
    n2t = dayofyear_Leap.(DATES)
    N = length(DATES)
    z = regime_path(StableRNG(SEED.regimes), n2t)
    rng_occ, rng_rain = StableRNG(SEED.occurrence), StableRNG(SEED.rain)
    rng_tx, rng_tn = StableRNG(SEED.tx), StableRNG(SEED.tn)
    rng_qq, rng_etpp = StableRNG(SEED.qq), StableRNG(SEED.etpp)
    RO, RR = zeros(Int, D, N), zeros(D, N)
    TX, TN, QQ, ETPP = zeros(D, N), zeros(D, N), zeros(D, N), zeros(D, N)
    a_tx, b_qq = zeros(D), zeros(D)   # AR(1) anomalies, 0 before the first day
    for n in 1:N
        k, t = z[n], n2t[n]
        # rain occurrence, dry before the first day
        for j in 1:D
            prev = n == 1 ? 0 : RO[j, n-1]
            RO[j, n] = rand(rng_occ) < p_wet(k, j, prev, t) ? 1 : 0
        end
        # rain amounts on wet days, Gaussian copula across sites
        g = correlated_normals(rng_rain, GEN.rain_cor[k])
        α, (θ₁, θ₂) = rain_weight(k, t), rain_scales(k, t)
        for j in 1:D
            RO[j, n] == 1 || continue
            u = clamp(Φ(g[j]), 1e-12, 1 - 1e-12)
            RR[j, n] = max(0.1, round(mixture_quantile(u, α, θ₁, θ₂), digits=1))
        end
        # TX: seasonal mean + AR(1) anomaly with correlated innovations
        e = correlated_normals(rng_tx, GEN.tx_cor[k])
        for j in 1:D
            a_tx[j] = GEN.tx_ar * a_tx[j] + sqrt(1 - GEN.tx_ar^2) * tx_sd(k, t) * e[j]
            TX[j, n] = round(tx_mean(j, k, t) + a_tx[j], digits=1)
        end
        # TN = TX - ΔT, ΔT Gamma, Gaussian dependence on the TX innovation
        for j in 1:D
            ρ = GEN.dt_cor[k]
            u = Φ(ρ * e[j] + sqrt(1 - ρ^2) * randn(rng_tn))
            ΔT = max(0.1, round(quantile(dt_law(k, t), u), digits=1))
            TN[j, n] = round(TX[j, n] - ΔT, digits=1)
        end
        # QQ: clear-sky curve × regime factor × exp(AR(1) anomaly)
        h = correlated_normals(rng_qq, GEN.qq_cor)
        for j in 1:D
            b_qq[j] = GEN.qq_ar * b_qq[j] + sqrt(1 - GEN.qq_ar^2) * GEN.qq_sd * h[j]
            QQ[j, n] = max(0.1, round(qq_clear(t) * GEN.qq_state[k] * exp(b_qq[j]), digits=1))
        end
        # ETPP: seasonal curve × regime factor × exp(QQ anomaly + noise)
        for j in 1:D
            η = randn(rng_etpp)
            ETPP[j, n] = max(0.1, round(etpp_season(t) * GEN.etpp_state[k] *
                                        exp(GEN.etpp_qq * b_qq[j] + GEN.etpp_sd * η), digits=1))
        end
    end
    @assert all(TN .< TX)
    @assert all((RR .> 0) .== (RO .== 1))
    @assert all(QQ .> 0) && all(ETPP .> 0)
    @assert z[1] == 2 && Date(2004, 2, 29) ∈ DATES
    return (; z, n2t, RO, RR, TX, TN, QQ, ETPP)
end

dat = synthetic_data()
const N = length(DATES)
dfs = [DataFrame(:DATE => collect(DATES), :STAID => fill(STAID[j], N), :z => dat.z,
    :RO => dat.RO[j, :], :RR => dat.RR[j, :], :TX => dat.TX[j, :], :TN => dat.TN[j, :],
    :QQ => dat.QQ[j, :], :ETPP => dat.ETPP[j, :]) for j in 1:D]
files = String[]
push!(files, write_csv("data.csv", reduce(vcat, dfs)))
println("data: $N days × $D sites")

# # Rain occurrence: `fit_mle_RO`

# legacy SWG exports `fit_mle_RO` without defining it; the DataFrame method is the extension's
ro = [SPSM.fit_mle_RO(df, ORDER, DEG, K, T; solver=SOLVER) for df in dfs]
p_RO = [succprob.(ro[j][1][k, t, 1, h]) for k in 1:K, t in 1:T, j in 1:D, h in 1:2^ORDER]
push!(files, write_json("rain_occurrence.json", (
    call="SmoothPeriodicStatsModels.fit_mle_RO(df, $ORDER, $DEG, $K, $T; solver = LBFGS())",
    layout="theta[site][k][h][coefficient]; h = 1 + previous day wet",
    theta=[nest(ro[j][2][:, 1, :, :]) for j in 1:D],
)))
push!(files, write_csv("rain_occurrence_curves.csv", DataFrame(
    [(STAID=STAID[j], k=k, h=h, t=t, p=p_RO[k, t, j, h]) for j in 1:D for k in 1:K for h in 1:2^ORDER for t in 1:T])))
println("fit_mle_RO done")

# # Rain amounts: `fit_mle_RR`, `cor_RR`, `cov_RR`

mix_allE = [fit_mle_RR(df, ORDER; solver=SOLVER, mix₀=mix_ini(T)) for df in dfs]

# the same `fit_mle` calls as inside `fit_mle_RR`, to read the coefficients
function rain_amount_fits(df)
    dfs_ = df[1+ORDER:end, :]
    n2t_rain = [dayofyear_Leap.(@subset(dfs_, :z .== k, :RR .> 0).DATE) for k in 1:K]
    R = [dfs_.RR[dfs_.z.==k] for k in 1:K]
    mix₀ = mix_ini(T)
    return [fit_mle(mix₀, filter(!iszero, R[k]); n2t=n2t_rain[k], maxiter=5000, tol=2e-4,
        robust=true, display=:none, solver=SOLVER) for k in 1:K]
end
rr_fits = rain_amount_fits.(dfs)
for j in 1:D, k in 1:K
    again = mixtures(rr_fits[j][k][1])
    @assert all(probs(again[t]) == probs(mix_allE[j][k, t]) &&
                scale.(components(again[t])) == scale.(components(mix_allE[j][k, t])) for t in 1:T)
end
cor_rr = cor_RR(dfs, K)
cov_rr = cov_RR(dfs, K)
push!(files, write_json("rain_amounts.json", (
    call="fit_mle_RR(df, $ORDER; solver = LBFGS(), mix₀ = mix_ini($T))",
    layout="[site][k][coefficient]; alpha = parameters(m).α of SPSM 4.1 (weight of component 1), " *
           "components[c] = component_coefs(m, c) (log scale of Exponential c)",
    alpha=[[collect(vec(parameters(rr_fits[j][k][1]).α)) for k in 1:K] for j in 1:D],
    components=[[[collect(component_coefs(rr_fits[j][k][1], c)) for c in 1:2] for k in 1:K] for j in 1:D],
    converged=[[rr_fits[j][k][2].converged for k in 1:K] for j in 1:D],
    iterations=[[rr_fits[j][k][2].iterations for k in 1:K] for j in 1:D],
    loglikelihood=[[rr_fits[j][k][2].loglik for k in 1:K] for j in 1:D],
)))
push!(files, write_csv("rain_amounts_curves.csv", DataFrame(
    [(STAID=STAID[j], k=k, t=t, weight1=probs(mix_allE[j][k, t])[1],
        scale1=scale(components(mix_allE[j][k, t])[1]), scale2=scale(components(mix_allE[j][k, t])[2]))
     for j in 1:D for k in 1:K for t in 1:T])))
push!(files, write_json("rain_cov.json", (
    call="cor_RR(dfs, $K), cov_RR(dfs, $K)",
    layout="[k][site][site]",
    cor_RR=[nest(Matrix{Float64}(S)) for S in cor_rr],
    cov_RR=[nest(Matrix{Float64}(S)) for S in cov_rr],
)))
println("fit_mle_RR, cor_RR, cov_RR done")

# # AR(1) variables: `fit_AR1`, `cov_ar1`

const AR_VARS = (:TX, :QQ, :ETPP)
ar1s = Dict(v => [fit_AR1(df, v, DEG, T; solver=SOLVER) for df in dfs] for v in AR_VARS)

# the same `fit_mle` call as inside `fit_AR1`, to read the start and the coefficients
function ar1_fit(df, v)
    y, z, n2t = df[:, v], df.z, dayofyear_Leap.(df.DATE)
    init = EXT._ar1_init(y, n2t, DEG, T)
    m, h = fit_mle(SmoothAR1(DEG, T; K, init), y, z; n2t, solver=SOLVER)
    return (; init, m, h)
end
ar1_coefs = Dict(v => [ar1_fit(df, v) for df in dfs] for v in AR_VARS)
for v in AR_VARS, j in 1:D
    a, b = AR1(ar1_coefs[v][j].m), ar1s[v][j]
    @assert a.μ == b.μ && a.ρ == b.ρ && a.σ == b.σ
end
# the other branch of `fit_AR1`: no `z` column, one AR(1) for the whole series
ar1_single = fit_AR1(select(dfs[1], Not(:z)), :TX, DEG, T; solver=SOLVER)
cov_ar = Dict(v => cov_ar1(dfs, ar1s[v], v) for v in AR_VARS)

push!(files, write_json("ar1.json", (
    call="fit_AR1(df, var, $DEG, $T; solver = LBFGS())",
    layout="[var][site][k][coefficient]; links: μ identity, " *
           "ρ IntervalLink(-1, 1), σ log",
    vars=string.(AR_VARS),
    init=[[(μ=collect(c.init.μ), ρ=c.init.ρ, σ=c.init.σ) for c in ar1_coefs[v]] for v in AR_VARS],
    mu=[[nest(permutedims(parameters(c.m).μ)) for c in ar1_coefs[v]] for v in AR_VARS],
    rho=[[nest(permutedims(parameters(c.m).ρ)) for c in ar1_coefs[v]] for v in AR_VARS],
    sigma=[[nest(permutedims(parameters(c.m).σ)) for c in ar1_coefs[v]] for v in AR_VARS],
    converged=[[c.h.converged for c in ar1_coefs[v]] for v in AR_VARS],
)))
ar1_rows = [(var=string(v), STAID=STAID[j], k=k, t=t, mu=ar1s[v][j].μ[k, t], rho=ar1s[v][j].ρ[k, t],
    sigma=ar1s[v][j].σ[k, t]) for v in AR_VARS for j in 1:D for k in 1:K for t in 1:T]
single_rows = [(var="TX_no_z", STAID=STAID[1], k=0, t=t, mu=ar1_single.μ[t], rho=ar1_single.ρ[t],
    sigma=ar1_single.σ[t]) for t in 1:T]
push!(files, write_csv("ar1_curves.csv", DataFrame(vcat(ar1_rows, single_rows))))
push!(files, write_json("ar1_cov.json", (
    call="cov_ar1(dfs, ar1s, var)",
    layout="[var][k][site][site]",
    vars=string.(AR_VARS),
    cov=[[nest(S) for S in cov_ar[v]] for v in AR_VARS],
)))
println("fit_AR1, cov_ar1 done")

# # TN: `fit_TN`, `cor_groupbyTXTN`

tn_fits = [fit_TN(df, DEG, T; solver=SOLVER) for df in dfs]
txtn_cor = [cor_groupbyTXTN(df, T; solver=SOLVER) for df in dfs]
push!(files, write_json("tn.json", (
    call="fit_TN(df, $DEG, $T; solver = LBFGS())",
    layout="[site][k]; ΔT = TX - TN ~ Gamma(α(t), θ(t)), log links; fits in sorted regime order",
    regimes=[sort(unique(df.z)) for df in dfs],
    alpha=[[collect(coef(f, :α)) for f in tn_fits[j]] for j in 1:D],
    theta=[[collect(coef(f, :θ)) for f in tn_fits[j]] for j in 1:D],
    retcode=[[string(f.solution.retcode) for f in tn_fits[j]] for j in 1:D],
)))
push!(files, write_csv("tn_curves.csv", DataFrame(
    [(STAID=STAID[j], k=k, t=t, alpha=curve(tn_fits[j][k], :α, t:t)[1], theta=curve(tn_fits[j][k], :θ, t:t)[1],
        rho_TX_DT=ρₜ(t / T, txtn_cor[j][k].u)) for j in 1:D for k in 1:K for t in 1:T])))
push!(files, write_json("cor_txtn.json", (
    call="cor_groupbyTXTN(df, $T; solver = LBFGS())",
    layout="[site][k]; ρ(t) = ρₜ(t / T, u) = 2 logistic(u₁ + u₂ cos(2πt/T) + u₃ sin(2πt/T)) - 1",
    u=[[collect(s.u) for s in txtn_cor[j]] for j in 1:D],
    retcode=[[string(s.retcode) for s in txtn_cor[j]] for j in 1:D],
)))
println("fit_TN, cor_groupbyTXTN done")

# # WGEN: `fit_markov_chain`, `fit_wgen`

Y = dat.RO   # D × N
idx_months = [findall(month.(DATES) .== m) for m in 1:12]
wgen_out = map((1, 4)) do p
    tp = with_logger(() -> fit_markov_chain(Y, idx_months, p), TestLogger())
    # the warnings of `fit_wgen`, in call order: unobserved states, then the root finds of `fit_Ω`
    # (months 1:12, pairs (1, 2), (1, 3), (2, 3)) that did not succeed
    logger = TestLogger(min_level=Warn)
    model = with_logger(() -> fit_wgen(StableRNG(SEED.wgen_fit + p), Y, idx_months, p), logger)
    @assert model.transition_probs == tp
    states = SWG.MarkovStateSpace(p)
    wet = [[[tp[j, m][s][[s[2:p]; 1]] for s in states] for m in 1:12] for j in 1:D]
    total = [[[sum(values(tp[j, m][s])) for s in states] for m in 1:12] for j in 1:D]
    warnings = [string(l.message) for l in logger.logs]
    (; p, tp, model, states, wet, total, warnings)
end
push!(files, write_json("wgen.json", (
    call="fit_markov_chain(Y, idx_months, p); fit_wgen(StableRNG($(SEED.wgen_fit) + p), Y, idx_months, p)",
    layout="per order p: p_wet[site][month][state], state = the p previous days (oldest first), " *
           "in the order of `states`; row_total is 0 for a state never observed; Omega[month][site][site]; " *
           "warnings of fit_wgen in call order",
    orders=[(p=w.p, states=w.states, p_wet=w.wet, row_total=w.total,
        Omega=[nest(Ω) for Ω in w.model.Ω], warnings=w.warnings) for w in wgen_out],
)))
println("WGEN done")

# # Occurrence HMM, SPSM 4.1: `fit_mle`, `viterbi`

Yb = BitMatrix(Y .== 1)
Y_past, Yh, n2t_h = Yb[:, 1:ORDER], Yb[:, 1+ORDER:end], dat.n2t[1+ORDER:end]
a0 = [0.5, 0.5]
θᴬ0 = zeros(K, K - 1, 2DEG + 1)
θᴬ0[1, 1, 1], θᴬ0[2, 1, 1] = 1.0, -1.0
θᴮ0 = zeros(K, D, 2^ORDER, 2DEG + 1)
for j in 1:D, h in 1:2^ORDER
    θᴮ0[1, j, h, 1] = 0.5 + 0.5(h - 1)
    θᴮ0[2, j, h, 1] = -1.5 + 0.5(h - 1)
end
hmm_smooth, hmm_hist = fit_mle(SmoothARPeriodicHMM(a0, θᴬ0, θᴮ0, T), Yh, Y_past; n2t=n2t_h,
    solver=SOLVER, maxiter=1000, tol=1e-8, robust=true)
hmm = ARPeriodicHMM(hmm_smooth)
ẑ = viterbi(hmm_smooth, Yh, Y_past; n2t=n2t_h)
agreement = mean(ẑ .== dat.z[1+ORDER:end])
# the simulation below uses the fitted transitions with the regimes of the data
@assert mean(succprob.(hmm.B[1, :, :, :])) > mean(succprob.(hmm.B[2, :, :, :])) "regime labels swapped"
push!(files, write_json("hmm_occurrence.json", (
    call="fit_mle(SmoothARPeriodicHMM(a0, θᴬ0, θᴮ0, $T), Y, Y_past; n2t, solver = LBFGS(), " *
         "maxiter = 1000, tol = 1e-8, robust = true); viterbi(hmm, Y, Y_past; n2t)",
    layout="theta_A[k][l][coefficient], l < K, softmax with regime K as reference; " *
           "theta_B[k][site][h][coefficient], logistic; Y_past = the first day",
    init=(a=a0, theta_A=nest(θᴬ0), theta_B=nest(θᴮ0)),
    a=hmm.a,
    theta_A=nest(parameters(hmm_smooth).A),
    theta_B=nest(parameters(hmm_smooth).B),
    converged=hmm_hist.converged,
    iterations=hmm_hist.iterations,
    logtots=hmm_hist.logtots,
    viterbi_agreement_with_true_z=agreement,
)))
push!(files, write_csv("hmm_viterbi.csv", DataFrame(DATE=DATES[1+ORDER:end], z=dat.z[1+ORDER:end], z_hat=ẑ)))
println("HMM done: $(hmm_hist.iterations) iterations, converged = $(hmm_hist.converged), viterbi agreement $(round(agreement, digits=3))")

# # Samplers

const n2t_sim = dayofyear_Leap.(SIM_DATES)
const N_sim = length(SIM_DATES)
B_ro = Array{Bernoulli{Float64}}(undef, K, T, D, 2^ORDER)
for j in 1:D
    B_ro[:, :, j, :] = ro[j][1][:, :, 1, :]
end
a_sim = zeros(K)
a_sim[dat.z[1]] = 1.0
hmm_sim = ARPeriodicHMM(a_sim, hmm.A, B_ro)   # as in tuto_add_station_variable
Y_past_sim = Bool.(Y[:, end:end])
z_ini = dat.z[end]
ini = (TX=dat.TX[:, end], QQ=dat.QQ[:, end], ETPP=dat.ETPP[:, end])
indicatrix(x) = x > zero(x) ? x : zero(x)

# one member of the legacy chain, as in tuto_add_station_variable, one RNG for all steps
function simulate_member(seed)
    rng = StableRNG(seed)
    z, y = rand(rng, hmm_sim, n2t_sim; Y_past=Y_past_sim, z_ini, seq=true)
    rr = rand_RR(rng, mix_allE, n2t_sim, z, y, cov_rr)
    tx, ϵ_tx = rand(rng, ar1s[:TX], n2t_sim, z, cov_ar[:TX]; y₁=ini.TX, output_ϵ=true)
    η = zeros(D, N_sim)
    Δ = zeros(D, N_sim)
    for j in 1:D
        rc = copy(rng)
        η[j, :] = [randn(rc) for _ in 1:N_sim]   # the draws of `rand_cond`, one per day
        Δ[j, :] = rand_cond(rng, ϵ_tx[j, :], z, tn_fits[j], txtn_cor[j], n2t_sim, T)
    end
    qq, ϵ_qq = rand(rng, ar1s[:QQ], n2t_sim, z, cov_ar[:QQ]; y₁=ini.QQ, output_ϵ=true)
    et, ϵ_et = rand(rng, ar1s[:ETPP], n2t_sim, z, cov_ar[:ETPP]; y₁=ini.ETPP, output_ϵ=true)
    return (; z, y, rr, tx, ϵ_tx, η, Δ, tn=tx - Δ, qq, ϵ_qq, et, ϵ_et)
end

# ## Pathwise (L2): outputs given the saved noise

sim = simulate_member(SEED.member + 1)
for (v, x, ϵ) in ((:TX, sim.tx, sim.ϵ_tx), (:QQ, sim.qq, sim.ϵ_qq), (:ETPP, sim.et, sim.ϵ_et))
    @assert rand(StableRNG(0), ar1s[v], ϵ, n2t_sim, sim.z, cov_ar[v]; y₁=ini[v]) == x
end
# `rand(rng, Normal(μ, σ))` is `muladd(σ, randn(rng), μ)` in Distributions 0.25
function dt_again(j, n, t)
    k = sim.z[n]
    ρ = ρₜ(t / T, txtn_cor[j][k])
    return quantile(tn_fits[j][k](t), Φ(muladd(sqrt(1 - ρ^2), sim.η[j, n], ρ * sim.ϵ_tx[j, n])))
end
@assert [dt_again(j, n, t) for j in 1:D, (n, t) in enumerate(n2t_sim)] == sim.Δ

# WGEN, one month: thresholds of the saved Gaussian draws `U`
w4 = wgen_out[2]
Y_past_w = Y[:, end-3:end]
N_jan = daysinmonth(SIM_DATES[1])
U = rand(copy(StableRNG(SEED.wgen_month)), MvNormal(zeros(D), w4.model.Ω[1]), N_jan)
X = simulate_markov_gaussian(StableRNG(SEED.wgen_month), N_jan, w4.model.Ω[1], w4.tp[:, 1]; Y_past=Y_past_w)
function threshold_again(U, tp, Y_past, p)
    states = [collect(r) for r in eachrow(Y_past)]
    X = falses(size(U))
    for n in axes(U, 2), j in axes(U, 1)
        s = states[j]
        X[j, n] = U[j, n] ≤ quantile(Normal(), tp[j][s][[s[2:p]; 1]])
        states[j] = [s[2:end]; X[j, n]]
    end
    return X
end
@assert threshold_again(U, w4.tp[:, 1], Y_past_w, 4) == X

push!(files, write_csv("sim_pathwise.csv", DataFrame(
    [(DATE=SIM_DATES[n], STAID=STAID[j], z=sim.z[n], eps_TX=sim.ϵ_tx[j, n], TX=sim.tx[j, n],
        eta_TN=sim.η[j, n], DT=sim.Δ[j, n], TN=sim.tn[j, n], eps_QQ=sim.ϵ_qq[j, n], QQ=sim.qq[j, n],
        eps_ETPP=sim.ϵ_et[j, n], ETPP=sim.et[j, n]) for j in 1:D for n in 1:N_sim])))
push!(files, write_json("sim_pathwise.json", (
    seed=SEED.member + 1,
    y1=(TX=ini.TX, QQ=ini.QQ, ETPP=ini.ETPP),
    note="AR(1): rand(ARs, ϵ, n2t, z, Σ; y₁) reproduces TX, QQ, ETPP exactly (QQ, ETPP before clipping at 0); " *
         "TN: DT = quantile(fit_TN[k](t), Φ(muladd(√(1-ρ²), η, ρ ϵ_TX))), ρ = ρₜ(t/T, u), reproduces DT exactly",
    wgen=(p=4, month=1, seed=SEED.wgen_month, Y_past=nest(Y_past_w), Omega=nest(w4.model.Ω[1]),
        U=nest(U), X=nest(Int.(X)),
        note="simulate_markov_gaussian(rng, $N_jan, Ω[1], tp[:, 1]; Y_past); U = rand(copy(rng), MvNormal(0, Ω[1]), $N_jan); " *
             "X[j, n] = U[j, n] ≤ Φ⁻¹(P(wet | previous p days))"),
)))
println("pathwise samplers done")

# ## Seed only: the whole chain and WGEN for two years

Y_wgen = rand(StableRNG(SEED.wgen_years), w4.model, year(SIM_DATES[1]):year(SIM_DATES[end]); Y_past=Y_past_w)
push!(files, write_csv("sim_seeded.csv", DataFrame(
    [(DATE=SIM_DATES[n], STAID=STAID[j], z=sim.z[n], RO=Int(sim.y[j, n]), RR=sim.rr[j, n],
        TX=sim.tx[j, n], TN=sim.tn[j, n], QQ=indicatrix(sim.qq[j, n]), ETPP=indicatrix(sim.et[j, n]),
        RO_wgen4=Int(Y_wgen[j, n])) for j in 1:D for n in 1:N_sim])))

# # Summary statistics: data, and the ensemble of NSIM members

nanmean(x) = (v = filter(!isnan, collect(x)); isempty(v) ? NaN : mean(v))
tojson(x::Real) = isnan(x) ? nothing : x
tojson(x::AbstractArray) = tojson.(x)

function spells(z, k)
    lengths, run = Int[], 0
    for zₙ in z
        if zₙ == k
            run += 1
        elseif run > 0
            push!(lengths, run)
            run = 0
        end
    end
    run > 0 && push!(lengths, run)
    return lengths
end

# per site and month, per pair of sites, per regime
function statistics(dates, z, RO, RR, TX, TN, QQ, ETPP)
    m = month.(dates)
    sm(f) = [f(j, findall(m .== mo)) for j in 1:D, mo in 1:12]
    wetwet(j, idx) = (i = filter(n -> n > 1 && RO[j, n-1] == 1, idx); isempty(i) ? NaN : mean(RO[j, i]))
    pairs = [(j1, j2) for j1 in 1:D for j2 in j1+1:D]
    wet_both(j1, j2) = findall((RO[j1, :] .== 1) .& (RO[j2, :] .== 1))
    return (
        wet_freq=sm((j, i) -> mean(RO[j, i])),
        p_wet_after_wet=sm(wetwet),
        mean_RR_wet=sm((j, i) -> nanmean(RR[j, i[RO[j, i].==1]])),
        mean_TX=sm((j, i) -> mean(TX[j, i])),
        mean_TN=sm((j, i) -> mean(TN[j, i])),
        mean_DT=sm((j, i) -> mean(TX[j, i] - TN[j, i])),
        sd_TX=sm((j, i) -> std(TX[j, i])),
        mean_QQ=sm((j, i) -> mean(QQ[j, i])),
        mean_ETPP=sm((j, i) -> mean(ETPP[j, i])),
        cor_RO=[cor(RO[j1, :], RO[j2, :]) for (j1, j2) in pairs],
        cor_RR_wet_both=[(i = wet_both(j1, j2); length(i) > 1 ? cor(RR[j1, i], RR[j2, i]) : NaN) for (j1, j2) in pairs],
        cor_TX=[cor(TX[j1, :], TX[j2, :]) for (j1, j2) in pairs],
        regime_freq=[mean(z[m.==mo] .== k) for k in 1:K, mo in 1:12],
        mean_spell=[(s = spells(z, k); isempty(s) ? NaN : mean(s)) for k in 1:K],
    )
end

stats_data = statistics(DATES, dat.z, dat.RO, dat.RR, dat.TX, dat.TN, dat.QQ, dat.ETPP)
members = [i == 1 ? sim : simulate_member(SEED.member + i) for i in 1:NSIM]
stats_sim = [statistics(SIM_DATES, s.z, Int.(s.y), s.rr, s.tx, s.tn, indicatrix.(s.qq), indicatrix.(s.et)) for s in members]
# `f` over the members, entry by entry
function ens(f, name)
    x = [getproperty(s, name) for s in stats_sim]
    return [f([xᵢ[I] for xᵢ in x]) for I in CartesianIndices(x[1])]
end
stat_names = keys(stats_data)
push!(files, write_json("summary.json", (
    layout="site × month arrays as [site][month]; pairs (1,2), (1,3), (2,3); regime_freq [k][month]; " *
           "simulations: mean and sd over the members of the statistic of each member, NaN skipped, null if none",
    statistics=collect(string.(stat_names)),
    data=(dates=[first(DATES), last(DATES)], values=NamedTuple(n => tojson(nest(getproperty(stats_data, n))) for n in stat_names)),
    simulation=(dates=[first(SIM_DATES), last(SIM_DATES)], nsim=NSIM, seeds="StableRNG($(SEED.member) + i), i = 1:$NSIM",
        mean=NamedTuple(n => tojson(nest(ens(nanmean, n))) for n in stat_names),
        sd=NamedTuple(n => tojson(nest(ens(x -> (v = filter(!isnan, x); length(v) > 1 ? std(v) : NaN), n))) for n in stat_names)),
)))
println("summary statistics done ($NSIM members)")

# # Metadata and checksums

manifest = TOML.parsefile(joinpath(@__DIR__, "Manifest.toml"))
entry(name) = only(manifest["deps"][name])
VERSION == VersionNumber(manifest["julia_version"]) ||
    @warn "Julia $VERSION, the Manifest was resolved with $(manifest["julia_version"]): the fixtures may differ"
swg = entry("StochasticWeatherGenerators")
push!(files, write_json("meta.json", (
    script="test/reference/make_legacy.jl",
    julia_version=manifest["julia_version"],
    StochasticWeatherGenerators=(version=swg["version"], commit=swg["repo-rev"], tree=swg["git-tree-sha1"]),
    packages=NamedTuple(Symbol(p) => entry(p)["version"] for p in ["SmoothPeriodicStatsModels", "Distributions",
        "Copulas", "Optimization", "OptimizationOptimJL", "Optim", "SimpleNonlinearSolve", "NonlinearSolve",
        "ExpectationMaximization", "HiddenMarkovModels", "NearestCorrelationMatrix", "StableRNGs", "JSON", "CSV"]),
    settings=(K=K, T=T, degree=DEG, memory=ORDER, solver="LBFGS()", STAID=STAID,
        dates=[first(DATES), last(DATES)], sim_dates=[first(SIM_DATES), last(SIM_DATES)], nsim=NSIM,
        t="dayofyear_Leap(date)", sim_initial=(z_ini=z_ini, Y_past="RO on $(last(DATES))", y1="values on $(last(DATES))")),
    seeds=SEED,
    generator=GEN,
)))
sort!(files)
write_json("checksums.json", NamedTuple(Symbol(f) => bytes2hex(open(sha256, joinpath(OUT, f))) for f in files))
println("wrote ", length(files) + 1, " files to ", OUT)
