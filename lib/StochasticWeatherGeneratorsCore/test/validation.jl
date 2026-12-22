@testset "shared validators" begin
    @test SWGC.check_count(3, "n") === 3 && SWGC.check_count(Int8(0), "n", 0) === 0
    for bad in (0, -1, true, 1.0, "1", nothing)
        @test_throws "n must be an integer of at least 1" SWGC.check_count(bad, "n")
    end
    @test SWGC.check_positive(2, "x") === 2.0 && SWGC.check_positive(1 // 3, "x") === 1 / 3
    for bad in (0, -1e-300, Inf, NaN, true, "1", missing)
        @test_throws "x must be a positive number" SWGC.check_positive(bad, "x")
    end
    h = [0 3; 3 0]
    @test SWGC.check_distances(h) == [0.0 3.0; 3.0 0.0] && SWGC.check_distances(h) isa Matrix{Float64}
    @test SWGC.check_distances(fill(0, 1, 1)) == fill(0.0, 1, 1)
    for (bad, msg) in ((zeros(2, 3), "square"), (zeros(0, 0), "square"), ([1, 2], "square"), ([0 NaN; NaN 0], "finite"),
                       ([1 2; 2 0], "zero diagonal"), ([0 1; 2 0], "symmetric"), ([0 -1; -1 0], "nonnegative"))
        @test_throws msg SWGC.check_distances(bad)
    end
    # two sites at one place: allowed unless refused, then named
    h0 = [0 0 2; 0 0 2; 2 2 0]
    @test SWGC.check_distances(h0) == h0
    @test_throws "the sites 1 and 2 are at distance 0" SWGC.check_distances(h0; what = "sites", colocated = false)
end
