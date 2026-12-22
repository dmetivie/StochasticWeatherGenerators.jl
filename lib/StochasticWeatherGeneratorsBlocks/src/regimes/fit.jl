# Fitting the regime source: none, frozen, or learned by Baum-Welch or spatial EM, then relabelled.

_datevec(dts::Vector{Date}) = dts
_datevec(dts) = Date[]

# frequency of each regime by period index (`clim`, K×T) and overall (`freq`)
function _climatology(path::Vector{Int}, pdates::Vector{Date}, K::Integer, T::Integer)
    cal = SWGC.Leap366()
    counts = zeros(K, T)
    for (k, d) in zip(path, pdates)
        counts[k, SWGC.period_index(cal, d)] += 1
    end
    freq = vec(sum(counts; dims = 2)) ./ max(length(path), 1)
    clim = similar(counts)
    for t in 1:T
        s = sum(view(counts, :, t))
        clim[:, t] = s > 0 ? counts[:, t] ./ s : freq
    end
    return clim, freq
end

"""
    fit_regimes(source, estimator, data, past, rain; seed, solver, verbose, occurrence_fit) -> (R::FittedRegimes, idx)

Return the regimes of `source` fitted by `estimator` and the indices `idx` of the effective window within `dates(data)`.

`rain` is the `name => Rain` pair of the single rain block, or `nothing`, and `occurrence_fit` the
[`OccurrenceFit`](@ref) of its occurrence.
"""
function fit_regimes(src::NoRegimes, est, data, past, rain; seed = 0, solver = nothing, verbose::Bool = false,
        occurrence_fit = nothing)
    dts = SWGC.dates(data)
    N, T = length(dts), SWGC.period(SWGC.calendar(data))
    pd = _datevec(dts)
    R = FittedRegimes(src, nothing, 1, ones(1, 1, T), ones(Int, N), pd, ones(Int, N), pd, ones(1, T), [1.0], nothing,
        0, false)
    return R, 1:N
end

function fit_regimes(src::FrozenRegimes, est, data, past, rain; seed = 0, solver = nothing, verbose::Bool = false,
        occurrence_fit = nothing)
    cal = SWGC.calendar(data)
    cal isa SWGC.Leap366 || throw(ArgumentError(
        "frozen regimes are defined on the Leap366() calendar, but the data uses $(cal)"))
    dts = SWGC.dates(data)
    N, T = length(dts), SWGC.period(cal)
    a, b = first(src.dates), last(src.dates)
    inside = findall(d -> a <= d <= b, dts)
    isempty(inside) && throw(ArgumentError(
        "frozen regimes cover $a … $b, the data $(first(dts)) … $(last(dts)): no overlap"))
    idx = first(inside):last(inside)
    if idx != 1:N && verbose
        @info "Regimes cover $a … $b: fitting on the overlap $(dts[first(idx)]) … $(dts[last(idx)]) " *
              "($(N - length(idx)) days not used)"
    end
    pdates = Date.(dts[idx])
    off = Dates.value(a)
    path = Int[src.path[Dates.value(d) - off + 1] for d in pdates]
    clim, freq = _climatology(src.path, src.dates, _hmm_K(src.hmm), T)
    R = FittedRegimes(src, src.hmm, _hmm_K(src.hmm), Array{Float64}(_hmm_A(src.hmm)), path, pdates, src.path, src.dates,
        clim, freq, nothing, 0, false)
    return R, idx
end

# the start of a Baum-Welch fit: a SliceEM initialization, or the given HMM after a size and season check
function _regimes_start(rng, src::Regimes, bw::BaumWelch, K, D, T, m, occ, Y, n2t, Ypast)
    m0 = _new_hmm(K, D, T; memory = m, season = (A = src.season, B = occ.season))
    if _is_sliceem(bw.init)
        return _initialize(rng, m0, Y; n2t, past = (; Y = Ypast), method = bw.init, robust = bw.robust,
            ref_station = src.ref_station)
    end
    h = bw.init
    size(h)[1:3] == (K, D, T) && _hmm_memory(h) == m || throw(ArgumentError(
        "init has $(size(h)[1]) regimes, $(size(h)[2]) stations and memory $(_hmm_memory(h)); " *
        "Regimes(K = $K) on this data needs $K, $D and $m"))
    _check_init_seasons(h, (A = src.season, B = occ.season), T)
    return h
end

# the degrees `want` of the curves of a given HMM init `h` of period T, e.g. (A = 1, B = 1), checked against its bases
function _check_init_seasons(h, want::NamedTuple, T)
    have = map(k -> _trig_degree(getproperty(h, Symbol(:basis_, k)), T), keys(want))
    have == values(want) && return nothing
    seasons(v) = "(" * join(("$k = $(something(d, "another basis"))" for (k, d) in zip(keys(want), v)), ", ") * ")"
    throw(ArgumentError("init has the seasons $(seasons(have)) and this fit asks for $(seasons(values(want))) " *
        "(A from Regimes(season), B from Occurrence(season)" *
        (haskey(want, :R) ? ", R from Spatial(season), by default the season of Regimes" : "") *
        "): give these seasons the init's degrees, or fit the init with them"))
end

# the HMM with independent stations fitted from `bw.starts` starts drawn in turn from `rng`, the one of largest
# loglikelihood (the first of ties)
function _fit_independent(rng, src::Regimes, bw::BaumWelch, K, D, T, m, occ, Y, n2t, Ypast; solver)
    best, ℓbest = nothing, NaN
    for _ in 1:bw.starts
        start = _regimes_start(rng, src, bw, K, D, T, m, occ, Y, n2t, Ypast)
        sf = _fit_hmm(start, Y; n2t, past = (; Y = Ypast), solver, maxiter = bw.maxiter, tol = bw.tol,
            robust = bw.robust, additional_loss = bw.additional_loss)
        ℓ = SWGC.loglikelihood(sf)
        if best === nothing || isnan(ℓbest) || ℓ > ℓbest
            best, ℓbest = sf, ℓ
        end
    end
    return best
end

function fit_regimes(src::Regimes, est, data, past, rain; seed, solver = nothing, verbose::Bool = false,
        occurrence_fit = OccurrenceFit())
    rain === nothing && throw(ArgumentError(
        "Regimes(K = …) learns the regimes from rain occurrence: add an RR column, or use NoRegimes() or " *
        "Regimes(pretrained(...))"))
    name, r = rain
    r isa Rain || not_available("Regimes learned from a $(nameof(typeof(r))) block (a Rain block only)")
    occ = r.occurrence
    occ.season isa Integer || not_available("learned Regimes with Occurrence(season = Monthly())")
    solver = solver === nothing ? SWGC.default_solver() : solver
    dts = SWGC.dates(data)
    N, T = length(dts), SWGC.period(SWGC.calendar(data))
    m = occ.memory
    Y = Matrix{Bool}(Matrix{Float64}(data[name]) .> 0)
    D = size(Y, 1)
    D < 8 && @warn "regimes learned from $D stations are weakly identified; consider Regimes(pretrained(...))"
    pm = past === nothing ? nothing : get(past, name, nothing)
    if pm !== nothing && size(pm, 2) >= m
        Ypast, idx = Matrix{Bool}(pm[:, end-m+1:end] .> 0), 1:N
    else
        Ypast, idx = Y[:, 1:m], (m+1):N
        verbose && @info "Regimes learned without $m days of past: the first $m day(s) serve as past for every block"
    end
    Yfit = Y[:, idx]
    cal = SWGC.calendar(data)
    n2t = Int[SWGC.period_index(cal, d) for d in dts[idx]]
    K = src.K
    sp = src.emission
    independent = nothing
    rng = SWGC.stream(seed, :fit, "regimes/K=$K")
    if sp isa Spatial
        h = _spatial_distances(sp, data)
        stages = SWGC.stages(est)
        finish = length(stages) == 2 ? stages[2] : nothing
        out = fit_occurrences(rng, src, first(stages), occ, Yfit, Ypast, n2t, h, T; solver, finish)
        sf, independent = out.spatial, out.independent
    else
        sf = _fit_independent(rng, src, est, K, D, T, m, occ, Yfit, n2t, Ypast; solver)
    end
    model = sf.model
    if src.order_by === :wetness
        w = [mean(view(_hmm_p(model), k, :, 1, :)) for k in 1:K]
        perm = sortperm(w; rev = true)
        perm == 1:K || (model = _relabel(model, perm))
    end
    ẑ = sp isa Spatial ? _viterbi(model, Yfit, Ypast; n2t, rng = SWGC.stream(seed, :fit, "regimes/viterbi")) :
        _viterbi(model, Yfit, Ypast; n2t)
    pdates = Date.(dts[idx])
    clim, freq = _climatology(ẑ, pdates, K, T)
    ccl = sp isa Spatial ?
        _complete_loglikelihood(model, Yfit, Ypast, ẑ; n2t, rng = SWGC.stream(seed, :fit, "regimes/complete")) :
        _complete_loglikelihood(model, Yfit, Ypast, ẑ; n2t)
    hist = (converged = _converged(sf.history), iterations = _iterations(sf.history),
        loglikelihood = SWGC.loglikelihood(sf), complete_loglikelihood = ccl)
    if sp isa Spatial
        ih = independent === nothing ? nothing : (converged = _converged(independent.history),
            iterations = _iterations(independent.history), loglikelihood = SWGC.loglikelihood(independent))
        hist = merge(hist, (best_iteration = sf.history.best_iteration, logtots = Vector{Float64}(sf.history.logtots),
            independent = ih))
    end
    R = FittedRegimes(src, model, K, Array{Float64}(_hmm_A(model)), ẑ, pdates, ẑ, pdates, clim, freq,
        SWGC.loglikelihood(sf), SWGC.dof(sf), occurrence_fit.from === :regimes, hist)
    return R, idx
end

# the transition coefficients `A` (K×(K-1)×nA) of the regimes relabelled by `perm`, referenced to the last new regime
function _rereference(A::AbstractArray{<:Real,3}, perm::AbstractVector{<:Integer})
    K = length(perm)
    nA = size(A, 3)
    full = zeros(K, K, nA)
    full[:, 1:K-1, :] .= A
    A′ = zeros(K, K - 1, nA)
    for i in 1:K, j in 1:K-1
        A′[i, j, :] = full[perm[i], perm[j], :] .- full[perm[i], perm[K], :]
    end
    return A′
end

# relabel the regimes of an emission HMM by `perm`, re-referencing the transition coefficients (D19)
function _relabel(model, perm::AbstractVector{<:Integer})
    c, a = _hmm_coefs(model), _hmm_a(model)
    new = _hmm_build(a[perm], _rereference(c.A, perm), c.B[perm, :, :, :], model.nT; basis_A = model.basis_A,
        basis_B = model.basis_B)
    isapprox(_hmm_A(new), _hmm_A(model)[perm, perm, :]; rtol = 1e-10, atol = 1e-300) &&
        isapprox(_hmm_p(new), _hmm_p(model)[perm, :, :, :]; rtol = 1e-10, atol = 1e-300) ||
        error("relabelling the regimes changed the model: this is a bug")
    return new
end

# the same for a spatial HMM: the ranges follow their regimes
function _relabel(model::SPSM.SmoothARPeriodicHMMSpatial, perm::AbstractVector{<:Integer})
    c = _spatial_parts(model)
    new = _new_spatial_hmm(c.a[perm], _rereference(c.A, perm), c.B[perm, :, :, :], c.R[perm, :], model.nT, c.h;
        QMC_m = c.QMC_m, basis_A = model.basis_A, basis_B = model.basis_B, basis_R = model.basis_R)
    isapprox(_hmm_A(new), _hmm_A(model)[perm, perm, :]; rtol = 1e-10, atol = 1e-300) &&
        isapprox(_hmm_p(new), _hmm_p(model)[perm, :, :, :]; rtol = 1e-10, atol = 1e-300) &&
        isapprox(SPSM.curve(new, :R), SPSM.curve(model, :R)[perm, :]; rtol = 1e-10, atol = 1e-300) ||
        error("relabelling the regimes changed the model: this is a bug")
    return new
end
