# L1: the latent correlation Ω of the fit against the legacy fit and the high-precision legacy reference.

const with_logger = Base.CoreLogging.with_logger

# fit `spec` by the legacy counting with `seed`, and return the fitted generator with the warnings it logged
function fit_logged(wd, spec, seed)
    logger = Test.TestLogger(min_level = Base.CoreLogging.Warn)
    g = with_logger(() -> fit(spec, wd, LEGACY; seed, verbose = false), logger)
    return g, [string(l.message) for l in logger.logs]
end

omegas(g) = g[:RO].occurrence.dependence.estimated

@testset "L1: Ω against the legacy fit" begin
    wd = rr_data()
    ref = isfile(joinpath(FIX, "wgen_omega_ref.json")) ? readfix("wgen_omega_ref.json") : nothing
    nseeds = 10
    for (io, p) in enumerate((1, 4))
        @testset "order $p" begin
            Pleg, Ωleg = legacy_tables(io)
            fits = [fit_logged(wd, Wilks1998(order = p), seed) for seed in 1:nseeds]
            Ωs = [omegas(g) for (g, _) in fits]
            # the tables are the legacy ones
            @test all(g[:RO].occurrence.P == Pleg for (g, _) in fits)
            @test all(g[:RO].occurrence isa B.MonthlyOccurrenceParams for (g, _) in fits)
            @test all(length(Ω) == 12 && all(C -> size(C) == (3, 3) && all(diag(C) .== 1) && issymmetric(C) && isposdef(C), Ω)
                      for Ω in Ωs)

            # per (m, i, j): |mean_new - Ω_leg| ≤ 4 sd_new √(1 + 1/10); the legacy value is one more draw
            failures = String[]
            checked = 0
            for m in 1:12, i in 1:2, j in i+1:3
                (p == 4 && m == 10) && continue      # the legacy root find failed there (see wgen.json) and Ω was projected
                v = [Ωs[s][m][i, j] for s in 1:nseeds]
                checked += 1
                abs(mean(v) - Ωleg[m][i, j]) <= 4 * std(v) * sqrt(1 + 1 / nseeds) ||
                    push!(failures, "month $m pair ($i, $j): new $(round(mean(v); digits = 3)) ± $(round(std(v); digits = 3)), " *
                                    "legacy $(round(Ωleg[m][i, j]; digits = 3))")
            end
            @test checked == (p == 4 ? 33 : 36)
            @test isempty(failures)
            isempty(failures) || println.(failures)

            # a pair without sign change warns, with the observed correlation of the legacy warning
            if p == 4
                warned = [any(occursin("no sign change", w) && occursin("month 10", w) for w in ws) for (_, ws) in fits]
                @test any(warned)
                @test any(w -> occursin(r"ρ = 0\.186986", w), reduce(vcat, [ws for (_, ws) in fits]))
                for ((_, ws), Ω) in zip(fits, Ωs)
                    # the other warnings are the unobserved states and the positive definite step
                    @test all(w -> occursin("never observed", w) || occursin("no sign change", w) ||
                                   occursin("not positive definite", w), ws)
                end
            else
                @test all(isempty(ws) for (_, ws) in fits)
            end

            # the high-precision reference: |Ω_new(seed 1) - Ω_ref| ≤ 4 sd_new, where the objective changes sign
            if ref !== nothing
                r = ref["orders"][io]
                @test r["p"] == p
                refail = String[]
                nref = 0
                for m in 1:12, i in 1:2, j in i+1:3
                    r["bracketed"][m][i][j] || continue
                    v = [Ωs[s][m][i, j] for s in 1:nseeds]
                    nref += 1
                    abs(Ωs[1][m][i, j] - r["Omega"][m][i][j]) <= 4 * std(v) ||
                        push!(refail, "month $m pair ($i, $j): seed 1 $(round(Ωs[1][m][i, j]; digits = 3)), " *
                                      "reference $(round(r["Omega"][m][i][j]; digits = 3)), sd $(round(std(v); digits = 3))")
                end
                @test nref == (p == 4 ? 34 : 36)
                @test isempty(refail)
                isempty(refail) || println.(refail)
            end
        end
    end
end
