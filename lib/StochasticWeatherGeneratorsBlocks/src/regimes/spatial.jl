# The spatial emission of the learned regimes: stations tied by a latent Gaussian field, with a range per regime.
#
# Mirrors david_proj/fit_real_data.jl:58-100 (HMM_Spatial_codepaper d025421, sha256 5f55b180…): `dry_probability`,
# `fit_independent` (`_fit_independent` in fit.jl) and `fit_occurrences`, written for any memory and with the pieces of the
# engine.

"""
    Spatial(; R0 = 500.0, QMC_m = 30, tdist = 0.3, maxiter = 20, maxiters_R = 100, tol = 1e-3, QMC_E = 1,
            robust = false, season = nothing, distances = nothing, solver = nothing, finish = nothing)

The emission of [`Regimes`](@ref) that ties the stations of each regime by a latent Gaussian field of range `R` km,
fitted by EM from the independent-station HMM.

`R0` is the starting range, `QMC_m` and `QMC_E` the quasi-Monte-Carlo budget of the likelihood in the fit and in the
E-step, `tdist` the fraction of the largest distance below which pairs enter the range fit, `maxiter` and `tol` the EM
limits and `maxiters_R` the solver iterations of the range fit. `season` is the degree of the range curve, by default
that of the regimes, and `distances` the D×D distance matrix in the order of the stations, by default from the
coordinates. `solver = nothing` takes the solver of the fit.

`finish = DirectLoglikelihood(; maxiters, rounds)` then maximizes the loglikelihood of the HMM in all its coefficients
at once, with the solver; with `maxiter = 0` it replaces the EM.
"""
struct Spatial{S,F}
    R0::Float64
    QMC_m::Int
    tdist::Float64
    maxiter::Int
    maxiters_R::Int
    tol::Float64
    QMC_E::Int
    robust::Bool
    season::Union{Nothing,Int}
    distances::Union{Nothing,Matrix{Float64}}
    solver::S
    finish::F
end

function Spatial(; R0 = 500.0, QMC_m = 30, tdist = 0.3, maxiter = 20, maxiters_R = 100, tol = 1e-3, QMC_E = 1,
        robust = false, season = nothing, distances = nothing, solver = nothing, finish = nothing)
    finish === nothing || _check_finish(finish)
    (R0 isa Real && isfinite(R0) && R0 > 0) || throw(ArgumentError("R0 must be a positive range in km, got $(repr(R0))"))
    # without the EM, the direct fit starts from the independent HMM, or from `init`
    lo_maxiter = finish === nothing ? 1 : 0
    for (name, v, lo) in ((:QMC_m, QMC_m, 1), (:maxiter, maxiter, lo_maxiter), (:maxiters_R, maxiters_R, 1), (:QMC_E, QMC_E, 1))
        (v isa Integer && !(v isa Bool) && v >= lo) ||
            throw(ArgumentError("$name must be an integer of at least $lo, got $(repr(v))"))
    end
    (tdist isa Real && 0 < tdist <= 1) || throw(ArgumentError("tdist must be in (0, 1], got $(repr(tdist))"))
    (tol isa Real && tol > 0) || throw(ArgumentError("tol must be positive, got $(repr(tol))"))
    robust isa Bool || throw(ArgumentError("robust must be true or false, got $(repr(robust))"))
    season === nothing || (season = _check_degree(season, "season of Spatial"))
    distances === nothing || (distances = _check_distances(distances))
    return Spatial(Float64(R0), Int(QMC_m), Float64(tdist), Int(maxiter), Int(maxiters_R), Float64(tol), Int(QMC_E), robust,
        season, distances, solver, finish)
end

# a finish of the spatial HMM: a `DirectLoglikelihood` whose objective is a `FixedQMC`, the one with a gradient
function _check_finish(f)
    HAS_DIRECT || throw(ArgumentError(
        "Spatial(finish = …) needs SmoothPeriodicStatsModels with `DirectLoglikelihood`, after version 4.2.0"))
    _is_direct(f) || throw(ArgumentError("finish must be nothing or a DirectLoglikelihood(…), got a $(typeof(f))"))
    (f.emission === nothing || f.emission isa SPSM.FixedQMC) || throw(ArgumentError(
        "the direct fit of the spatial HMM needs a FixedQMC objective, got DirectLoglikelihood(emission = " *
        "$(nameof(typeof(f.emission)))(…))"))
    return f
end

# a matrix of distances between stations: square, finite, symmetric with a zero diagonal
function _check_distances(h)
    (h isa AbstractMatrix{<:Real} && size(h, 1) == size(h, 2) && size(h, 1) >= 1) || throw(ArgumentError(
        "distances must be a square matrix of the distances between the stations, got $(h isa AbstractMatrix ? size(h) : typeof(h))"))
    all(isfinite, h) || throw(ArgumentError("distances must be finite"))
    all(iszero, diag(h)) || throw(ArgumentError("distances must have a zero diagonal"))
    isapprox(h, h'; rtol = 1e-12, atol = 0) || throw(ArgumentError("distances must be symmetric"))
    all(>=(0), h) || throw(ArgumentError("distances must be nonnegative"))
    return Matrix{Float64}(h)
end

# the D×D distances of a spatial emission: those of the spec, else those of the coordinates of the data
function _spatial_distances(sp::Spatial, data)
    D = length(SWGC.stations(data))
    if sp.distances === nothing
        SWGC.coords(data) === nothing && throw(ArgumentError(
            "Regimes(emission = Spatial()) needs the coordinates of the stations (the columns LAT and LON) " *
            "or `Spatial(distances = …)`"))
        return SWGC.distances(data)
    end
    size(sp.distances) == (D, D) || throw(ArgumentError(
        "Spatial(distances = …) has size $(size(sp.distances)), but the data has $D stations: " *
        "it must be the $D×$D matrix in the order of the stations"))
    return sp.distances
end

# the spatial HMM that starts the EM: the independent fit `ind` with the range `sp.R0` and a range curve of degree `dR`
function _spatial_start(ind, K::Int, T::Int, h::AbstractMatrix, sp::Spatial, dR::Int)
    c = _hmm_coefs(ind)
    θR = [j == 1 ? log(sp.R0) : 0.0 for _ in 1:K, j in 1:2dR+1]
    return _new_spatial_hmm(fill(1 / K, K), c.A, c.B, θR, T, h; QMC_m = sp.QMC_m, basis_A = ind.basis_A,
        basis_B = ind.basis_B, basis_R = _trig(T, dR))
end

"""
    fit_occurrences(rng, src::Regimes, sp::Spatial, occ::Occurrence, Y, Ypast, n2t, h, T; solver)

Return `(spatial, independent)`: the spatial HMM of the occurrences `Y` fitted by EM from the best of `src.starts` HMMs
with independent stations, and that HMM's fit (`nothing` when `src.init` is a spatial HMM).
"""
function fit_occurrences(rng::AbstractRNG, src::Regimes, sp::Spatial, occ::Occurrence, Y::AbstractMatrix{Bool},
        Ypast::AbstractMatrix{Bool}, n2t::AbstractVector{<:Integer}, h::AbstractMatrix, T::Integer; solver)
    K, D, M = src.K, size(Y, 1), occ.memory
    dR = something(sp.season, src.season)
    _check_saved_solver(sp.solver, "Spatial")
    ind = nothing
    if src.init isa SPSM.SmoothARPeriodicHMMSpatial
        m = src.init
        size(m)[1:3] == (K, D, T) && _hmm_memory(m) == M || throw(ArgumentError(
            "init has $(size(m)[1]) regimes, $(size(m)[2]) stations and memory $(_hmm_memory(m)); " *
            "Regimes(K = $K) on this data needs $K, $D and $M"))
        _check_init_seasons(m, (A = src.season, B = occ.season, R = dR), T)
        c = _spatial_parts(m)
        start = _new_spatial_hmm(c.a, c.A, c.B, c.R, T, h; QMC_m = sp.QMC_m, basis_A = m.basis_A, basis_B = m.basis_B,
            basis_R = m.basis_R)
    else
        ind = _fit_independent(rng, src, K, D, T, M, occ, Y, n2t, Ypast; solver)
        start = _spatial_start(ind.model, K, T, h, sp, dR)
    end
    spatial = _fit_spatial_hmm(start, Y; n2t, past = (; Y = Ypast), solver = something(sp.solver, solver),
        maxiter = sp.maxiter, tol = sp.tol, robust = sp.robust, tdist = sp.tdist, QMC_E = sp.QMC_E,
        maxiters_R = sp.maxiters_R, rng, additional_loss = src.additional_loss, finish = sp.finish)
    return (spatial = spatial, independent = ind)
end

"""
    dry_probability(P, O, M, z, n2t; monthly = false)

Return the D×L probabilities that each station is dry on each day of the regimes `z`, given its previous `M` days.

`P` is the K×D×H×T array of wet probabilities by regime, station, memory category and period (K×D×H×12 with `monthly`),
and `O` the D×(M+L) occurrences with the `M` lags first.
"""
function dry_probability(P::AbstractArray{<:Real,4}, O::AbstractMatrix{Bool}, M::Integer, z::AbstractVector{<:Integer},
        n2t::AbstractVector{<:Integer}; monthly::Bool = false)
    D, L = size(O, 1), length(z)
    size(O, 2) == M + L || throw(DimensionMismatch("O has $(size(O, 2)) columns for $M lags and $L days"))
    length(n2t) == L || throw(DimensionMismatch("n2t has $(length(n2t)) values for $L days"))
    pdry = Matrix{Float64}(undef, D, L)
    lag(s, n, i) = O[s, M+n-i]
    for n in 1:L, s in 1:D
        pdry[s, n] = 1 - P[z[n], s, _hindex(lag, s, n, M), monthly ? month_of_index(n2t[n]) : n2t[n]]
    end
    return pdry
end

# the paper code of one day of memory, on the K×T×D×2 array `B` of the evaluated spatial HMM
function dry_probability(B::AbstractArray{<:Real,4}, z, Y, Y_past, n2t)
    size(B, 4) == 2 || throw(ArgumentError("this method is written for one day of memory"))
    previous = [Y_past[:, end] Y[:, 1:(end-1)]]
    return [1 - B[z[n], n2t[n], s, previous[s, n]+1] for s in axes(Y, 1), n in axes(Y, 2)]
end
