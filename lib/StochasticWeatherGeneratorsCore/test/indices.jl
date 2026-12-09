@testset "climate indices" begin
    @testset "spells" begin
        @test longest_spell(Int[]) == 0
        @test longest_spell([1, 1, 1]) == 0                       # the value is absent
        @test longest_spell([1, 1, 1]; value = 1) == 3            # all equal
        @test longest_spell([1, 0, 0, 1, 0, 0, 0]) == 3           # spell at the end
        @test longest_spell([0.0, 0.0, 1.0]) == 2 && longest_spell([0.0, 0.0, 1.0]) isa Int
        @test longest_spell(Bool[1, 0, 1, 1]; value = true) == 2
        @test longest_spell([0 0; 1 0]) == 2                      # linear order
        @test_throws "missing" longest_spell([0, missing, 0])
        y = [0, 0, 1, 0, 1, 1, 1, 0]
        @test pmf_spell(y, 0) == [2, 1, 1] && pmf_spell(y, 1) == [1, 3]
        @test pmf_spell(Int[], 0) == Int[] && pmf_spell([1, 1], 0) == Int[]
        @test sum(pmf_spell(y, 0)) == count(==(0), y) && maximum(pmf_spell(y, 1)) == longest_spell(y; value = 1)
        @test_throws "missing" pmf_spell([0, missing], 0)
    end

    @testset "VCX3" begin
        y = collect(1.0:10.0)
        @test VCX3(y, [1:5, 6:10]) == [4.0, 9.0]
        @test VCX3(y, [1:5, 6:10], 2) == VCX3(y, [1:5, 6:10]; nb = 2) == [4.5, 9.5]
        @test VCX3(y, [1:3]) == [2.0]                              # group of exactly nb days
        @test_throws "group 1 has 2 values, fewer than nb = 3" VCX3(y, [1:2, 3:10])
        @test_throws "positive" VCX3(y, [1:5]; nb = 0)
        # legacy formula: maximum of RollingFunctions.rollmean on each group
        z = sin.(1:40) .* 10
        legacy(y, idxs, nb) = [maximum([mean(y[idx][i:i+nb-1]) for i in 1:length(idx)-nb+1]) for idx in idxs]
        @test VCX3(z, [1:13, 14:40]) == legacy(z, [1:13, 14:40], 3)
        dts = collect(Date(2000):Day(1):Date(2001, 12, 31))
        v = cos.(1:length(dts))
        groups = [findall(d -> year(d) == yr, dts) for yr in 2000:2001]
        @test VCX3((DATE = dts, TX = v)) == VCX3(v, groups)
        @test VCX3((TX = v, DATE = dts); y_col = :TX, nb = 5) == VCX3(v, groups; nb = 5)
        @test VCX3((DATE = dts, TX = v); y_col = 2) == VCX3(v, groups)
        @test_logs (:warn, r"More than one date column") VCX3((D1 = dts, D2 = dts, TX = v))
        @test VCX3((DATE = dts, STAID = fill(7, length(dts)), TX = v)) == VCX3(v, groups)   # the station column is not the value
        @test VCX3((DATE = dts, STATION = fill("a", length(dts)), TX = v)) == VCX3(v, groups)
        @test_throws "no value column" VCX3((DATE = dts, STAID = fill(7, length(dts))))
        @test_throws "2 stations (column STAID); call `VCX3` on the rows of each station" VCX3(
            (DATE = [dts; dts], STAID = repeat([1, 2], inner = length(dts)), TX = [v; v]))
        @test_throws "stations" VCX3((DATE = [dts; dts], TX = [v; v], site = repeat(["a", "b"], inner = length(dts))); y_col = :TX)
        @test_throws "no date column" VCX3((TX = v,))
        @test_throws "Tables.jl table" VCX3(3)
    end

    @testset "monthly_agg" begin
        y = collect(1.0:6.0)
        @test monthly_agg(y, [1:2, 3:6]) == [3.0, 18.0]
        @test monthly_agg(y, reshape([1:2, 5:5, 3:4, 6:6], 2, 2), maximum) == [2.0 4.0; 5.0 6.0]
        dts = collect(Date(2000, 2, 1):Day(1):Date(2001, 4, 30))
        keep = findall(d -> month(d) != 6 || year(d) != 2000, dts)          # June 2000 absent
        tbl = (DATE = dts[keep], RR = ones(length(keep)))
        M = monthly_agg(tbl, :RR)
        @test size(M) == (2, 12) && eltype(M) == Union{Missing,Float64}
        @test ismissing(M[1, 1]) && ismissing(M[1, 6]) && ismissing(M[2, 5]) && ismissing(M[2, 12])
        @test M[1, 2] == 29 && M[2, 2] == 28 && M[1, 7] == 31
        @test monthly_agg(tbl, :RR, mean)[1, 3] == 1.0
        V = monthly_agg(tbl, :RR; matrixform = false)
        @test length(V) == 12 && V[2] == [29.0, 28.0] && V[6] == Float64[] && V[1] == [31.0]
        full = (DATE = collect(Date(2000):Day(1):Date(2001, 12, 31)), RR = ones(731))
        Mf = monthly_agg(full, :RR)
        @test eltype(Mf) == Float64 && Mf[:, 2] == [29, 28] && sum(Mf) == 731
        @test monthly_agg(full, 2) == Mf
    end
end
