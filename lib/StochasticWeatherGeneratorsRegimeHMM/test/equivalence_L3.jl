# L3: the ensemble statistics of RegimeHMM against those of the legacy ensemble (summary.json, 300 members).

# the mean of the finite values, NaN when there are none
nanmean(x) = (v = filter(!isnan, collect(x)); isempty(v) ? NaN : mean(v))

# lengths of the runs of regime k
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

# the statistics of one member: per station and month, per pair of stations, per regime (`statistics` of make_legacy.jl)
function member_statistics(dates, z, RO, RR, TX, TN, QQ, ETPP; K = 2)
    D = size(RO, 1)
    m = month.(dates)
    sm(f) = [f(j, findall(m .== mo)) for j in 1:D, mo in 1:12]
    wetwet(j, idx) = (i = filter(n -> n > 1 && RO[j, n-1] == 1, idx); isempty(i) ? NaN : mean(RO[j, i]))
    prs = [(j1, j2) for j1 in 1:D for j2 in j1+1:D]
    wet_both(j1, j2) = findall((RO[j1, :] .== 1) .& (RO[j2, :] .== 1))
    return (
        wet_freq = sm((j, i) -> mean(RO[j, i])),
        p_wet_after_wet = sm(wetwet),
        mean_RR_wet = sm((j, i) -> nanmean(RR[j, i[RO[j, i] .== 1]])),
        mean_TX = sm((j, i) -> mean(TX[j, i])),
        mean_TN = sm((j, i) -> mean(TN[j, i])),
        mean_DT = sm((j, i) -> mean(TX[j, i] - TN[j, i])),
        sd_TX = sm((j, i) -> std(TX[j, i])),
        mean_QQ = sm((j, i) -> mean(QQ[j, i])),
        mean_ETPP = sm((j, i) -> mean(ETPP[j, i])),
        cor_RO = [cor(RO[j1, :], RO[j2, :]) for (j1, j2) in prs],
        cor_RR_wet_both = [(i = wet_both(j1, j2); length(i) > 1 ? cor(RR[j1, i], RR[j2, i]) : NaN) for (j1, j2) in prs],
        cor_TX = [cor(TX[j1, :], TX[j2, :]) for (j1, j2) in prs],
        regime_freq = [mean(z[m .== mo] .== k) for k in 1:K, mo in 1:12],
        mean_spell = [(s = spells(z, k); isempty(s) ? NaN : mean(s)) for k in 1:K],
    )
end

# the z-score of the new ensemble mean against the legacy one, entry by entry; NaN where a side is undefined
function ensemble_zscores(new_stats, ref, nsim)
    out = Pair{Symbol,Array{Float64}}[]
    for name in keys(new_stats[1])
        mleg, sdleg = nestedarray(ref["simulation"]["mean"][String(name)]), nestedarray(ref["simulation"]["sd"][String(name)])
        mnew, sdnew = similar(mleg), similar(mleg)
        for I in CartesianIndices(mleg)
            v = filter(!isnan, [getfield(s, name)[I] for s in new_stats])
            mnew[I] = isempty(v) ? NaN : mean(v)
            sdnew[I] = length(v) > 1 ? std(v) : NaN
        end
        zs = map(mnew, mleg, sdnew, sdleg) do a, b, s1, s2
            (isnan(a) || isnan(b) || isnan(s1) || isnan(s2)) && return NaN
            den = sqrt((s1^2 + s2^2) / nsim)
            den == 0 ? (a == b ? 0.0 : Inf) : (a - b) / den
        end
        push!(out, name => zs)
    end
    return out
end

@testset "L3: ensemble statistics against the legacy ensemble" begin
    ref = readfix("summary.json")
    nsim = ref["simulation"]["nsim"]
    @test nsim == 300
    g = fixture_generator()
    sdates = Date(2007, 1, 1):Day(1):Date(2008, 12, 31)
    # the last observed week: the past observations set the start, the first regime follows the climatology
    past = fixture_data().wd[Date(2006, 12, 25):Day(1):Date(2006, 12, 31)]
    sims = simulate(g, sdates; nsim, seed = 2007, past)
    @test size(sims[:RR]) == (3, length(sdates), nsim) && size(sims[:regime]) == (length(sdates), nsim)
    @test all(in(1:2), sims[:regime])

    new_stats = [member_statistics(collect(sdates), sims[:regime][:, i], Int.(sims[:RR][:, :, i] .> 0), sims[:RR][:, :, i],
        sims[:TX][:, :, i], sims[:TN][:, :, i], sims[:QQ][:, :, i], sims[:ETPP][:, :, i]) for i in 1:nsim]
    @test collect(String.(keys(new_stats[1]))) == ref["statistics"]
    zs = ensemble_zscores(new_stats, ref, nsim)

    finite = [(name, I, z) for (name, Z) in zs for (I, z) in pairs(Z) if !isnan(z)]
    @test length(finite) > 300
    over4 = [(n, Tuple(I), round(z; digits = 2)) for (n, I, z) in finite if abs(z) >= 4]
    over6 = [(n, Tuple(I), round(z; digits = 2)) for (n, I, z) in finite if abs(z) >= 6]
    byname = Dict(name => count(abs(z) >= 4 for (n, I, z) in finite if n == name) for (name, _) in zs)
    @info "L3: $(length(finite)) finite statistics, $(length(over4)) with |z| ≥ 4, $(length(over6)) with |z| ≥ 6" byname
    isempty(over4) || @info "statistics with |z| ≥ 4" over4
    @test length(over4) <= 0.01 * length(finite)
    @test isempty(over6)

    # the same seed gives the same ensemble, whatever the threads
    s2 = simulate(g, sdates[1:30]; nsim = 4, seed = 2007, past, threads = false)
    s3 = simulate(g, sdates[1:30]; nsim = 4, seed = 2007, past)
    @test s2[:TX] == s3[:TX] && s2[:RR] == s3[:RR] && s2[:regime] == s3[:regime]
end
