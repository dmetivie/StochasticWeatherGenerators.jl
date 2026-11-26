# The migration guide (docs/src/migration.md) has a row for every name exported by SWG 1.3.1, SWG 1.4.0 and SPSM 4.1.0.
# It reads the saved lists of names in docs/migration, and needs no network.
@testset "migration guide" begin
    migration = joinpath(pkgdir(SWG), "docs", "migration")
    page = replace(read(joinpath(pkgdir(SWG), "docs", "src", "migration.md"), String), "\r\n" => "\n")

    readnames(file) = [strip(l) for l in readlines(joinpath(migration, file)) if !isempty(strip(l))]

    # the first cells of the table rows under a `## ` heading
    function rows(heading)
        start = findfirst("\n## $heading\n", page)
        @test start !== nothing
        body = page[last(start):end]
        stop = findnext("\n## ", body, 2)
        body = stop === nothing ? body : body[1:first(stop)]
        statuses = ("kept", "renamed", "moved", "removed")
        out = Dict{String,String}()
        for line in split(body, '\n')
            startswith(line, "| `") || continue
            cells = split(strip(line, ['|', ' ']), " | ")
            status = findfirst(c -> c in statuses, cells)
            @test status !== nothing
            out[strip(cells[1], '`')] = cells[status]
        end
        return out
    end

    swg_rows = rows("Names exported by SWG 1.3.1 and 1.4.0")
    spsm_rows = rows("Names exported by SPSM 4.1.0")

    @testset "lists of names" begin
        @test length(readnames("names_swg_1.3.1.txt")) == 45
        @test length(readnames("names_swg_1.4.0.txt")) == 52
        @test length(readnames("names_spsm_4.1.0.txt")) == 94
        @test "fit_mle_RO" in readnames("names_swg_1.4.0.txt") && "fit_mle_RO" in readnames("names_spsm_4.1.0.txt")
    end

    @testset "every old export has a row" begin
        swg_old = union(readnames("names_swg_1.3.1.txt"), readnames("names_swg_1.4.0.txt"))
        @test isempty(setdiff(swg_old, keys(swg_rows)))
        @test isempty(setdiff(keys(swg_rows), swg_old))
        @test isempty(setdiff(readnames("names_spsm_4.1.0.txt"), keys(spsm_rows)))
        @test isempty(setdiff(keys(spsm_rows), readnames("names_spsm_4.1.0.txt")))
    end

    @testset "statuses follow the exports of this package" begin
        for n in keys(swg_rows)
            swg_rows[n] == "kept" && @test Base.isexported(SWG, Symbol(n))
            swg_rows[n] == "moved" && @test Base.ispublic(SWG, Symbol(n)) && !Base.isexported(SWG, Symbol(n))
            swg_rows[n] in ("removed", "renamed") && @test !Base.isexported(SWG, Symbol(n)) && !Base.ispublic(SWG, Symbol(n))
        end
        @test swg_rows["longuest_spell"] == "renamed" && Base.isexported(SWG, :longest_spell)
        @test all(n -> swg_rows[n] == "removed", ["fit_mle_RO", "fit_mle_RR", "fit_AR1", "fit_TN", "rand_RR", "wgen", "fit_wgen"])
    end

    @testset "call forms and fixed defects" begin
        for form in ("fit_mle(m, Ys, Y_pasts)", "fit_mle(m, Ys; past = Y_pasts)", "rand(m, n2t; z_ini, Y_past, seq = true)",
                     "viterbi(m, Ys, Y_pasts)", "viterbi(m, Y; n2t, past, seq_ends)", "## Fixed defects")
            @test occursin(form, page)
        end
    end
end
