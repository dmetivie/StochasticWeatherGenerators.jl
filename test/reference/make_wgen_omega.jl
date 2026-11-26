# High-precision reference of the WGEN latent correlation Ω, from the legacy sampler of SWG 1.4.0 (commit bb4d8bf).
#
#   julia --project=test/reference -t auto test/reference/make_wgen_omega.jl
#
# For each order p = 1, 4, month and pair of sites, Ω is the root of "correlation of 200 000 simulated days minus the
# observed correlation", found by bisection on (-0.999, 0.999). Every evaluation draws from a fresh
# `StableRNG(9000 + 100m + 10i + j)`, so the objective is a deterministic function of ω (common random numbers).
# The transition probabilities are those of `fit_markov_chain(Y, idx_months, p)` on `fixtures/data.csv`.
# Writes `fixtures/wgen_omega_ref.json` and `fixtures/checksums_wgen_omega.json`; `make_legacy.jl` is untouched.

using StochasticWeatherGenerators
using CSV, DataFrames, Dates, JSON, SHA, StableRNGs, Statistics
using LinearAlgebra: I
using Logging: with_logger, NullLogger

const FIX = joinpath(@__DIR__, "fixtures")
const NSIM = 200_000
const BRACKET = (-0.999, 0.999)
const TOL = 1e-5
const ORDERS = (1, 4)

# D × N occurrences, sites in the order of `STAID`
function read_occurrences()
    df = sort(CSV.read(joinpath(FIX, "data.csv"), DataFrame), [:STAID, :DATE])
    dates = sort(unique(df.DATE))
    Y = reduce(vcat, [permutedims(collect(g.RO)) for g in groupby(df, :STAID)])
    @assert size(Y, 2) == length(dates)
    return Y, dates
end

# bisection of `f` on the bracket: the root, and whether `f` changes sign on it
function bisect(f; bracket = BRACKET, tol = TOL)
    lo, hi = bracket
    flo, fhi = f(lo), f(hi)
    (flo > 0 || fhi < 0) && return (abs(flo) < abs(fhi) ? lo : hi), false
    while hi - lo > tol
        mid = (lo + hi) / 2
        f(mid) <= 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2, true
end

function omega_reference(Y, dates, p)
    D = size(Y, 1)
    idx_months = [findall(month.(dates) .== m) for m in 1:12]
    tp = with_logger(() -> fit_markov_chain(Y, idx_months, p), NullLogger())
    jobs = [(m, i, j) for m in 1:12 for i in 1:D-1 for j in i+1:D]
    out = Vector{NamedTuple}(undef, length(jobs))
    Threads.@threads for k in eachindex(jobs)
        m, i, j = jobs[k]
        ρ = cor(permutedims(Y[[i, j], idx_months[m]]))[1, 2]
        f(ω) = cor(permutedims(simulate_markov_gaussian(StableRNG(9000 + 100m + 10i + j), NSIM, [1.0 ω; ω 1.0],
            tp[[i, j], m]; Y_past = zeros(Int, 2, p))))[1, 2] - ρ
        ω, bracketed = isnan(ρ) ? (0.0, false) : bisect(f)
        out[k] = (; m, i, j, ρ, ω, bracketed)
    end
    Ω = [Matrix{Float64}(I, D, D) for _ in 1:12]
    ρobs = [Matrix{Float64}(I, D, D) for _ in 1:12]
    bracketed = [trues(D, D) for _ in 1:12]
    for r in out
        Ω[r.m][r.i, r.j] = Ω[r.m][r.j, r.i] = r.ω
        ρobs[r.m][r.i, r.j] = ρobs[r.m][r.j, r.i] = r.ρ
        bracketed[r.m][r.i, r.j] = bracketed[r.m][r.j, r.i] = r.bracketed
    end
    return (; p, Omega = nest.(Ω), rho = nest.(ρobs), bracketed = nest.(bracketed))
end

nest(A::AbstractVector) = collect(A)
nest(A::AbstractArray) = [nest(selectdim(A, 1, i)) for i in axes(A, 1)]

function main()
    Y, dates = read_occurrences()
    orders = [omega_reference(Y, dates, p) for p in ORDERS]
    path = joinpath(FIX, "wgen_omega_ref.json")
    open(path, "w") do io
        JSON.json(io, (
            call = "bisection of cor(simulate_markov_gaussian(StableRNG(9000 + 100m + 10i + j), $NSIM, [1 ω; ω 1], tp[[i, j], m]; " *
                   "Y_past = zeros(Int, 2, p))) - rho, tp = fit_markov_chain(Y, idx_months, p), on (-0.999, 0.999) down to $TOL",
            layout = "orders[p]: Omega[month][site][site], rho[month][site][site] (observed correlation of the occurrences), " *
                     "bracketed[month][site][site] (false when the objective has no sign change on the bracket: Omega is then " *
                     "the bracket end closer to the target); Omega is not made positive definite",
            nsim = NSIM, bracket = collect(BRACKET), tol = TOL, orders = orders); pretty = 2, inline_limit = 100_000)
        println(io)
    end
    open(joinpath(FIX, "checksums_wgen_omega.json"), "w") do io
        JSON.json(io, NamedTuple([Symbol("wgen_omega_ref.json") => bytes2hex(open(sha256, path))]); pretty = 2)
        println(io)
    end
    println("wrote ", path)
end

main()
