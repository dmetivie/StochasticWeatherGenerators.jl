# NearestSites and pooled_values: the pooling of the dry cells of a margin with the values of their nearest sites.

@testset "pooling of dry cells" begin
    message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    above0 = >(0.0)
    # the values of site s on days (the own values first)
    own(X, s, days) = [X[s, n] for n in days if X[s, n] > 0]

    @testset "NearestSites" begin
        p = NearestSites()
        @test (p.min_values, p.dry_fraction, p.maxdist) === (50, 0.8, Inf)
        @test NearestSites(min_values = Int8(3), dry_fraction = 1, maxdist = 10) === NearestSites(3, 1.0, 10.0)
        @test NearestSites(min_values = 1, dry_fraction = 0.0).dry_fraction == 0
        for bad in (0, -1, 1.5, true, nothing, "50")
            @test occursin("min_values", message(() -> NearestSites(min_values = bad)))
        end
        for bad in (-0.1, 1.1, NaN, Inf, true, nothing)
            @test occursin("dry_fraction", message(() -> NearestSites(dry_fraction = bad)))
        end
        for bad in (0, -1.0, NaN, -Inf, false, nothing)
            @test occursin("maxdist", message(() -> NearestSites(maxdist = bad)))
        end
        @test NearestSites() == NearestSites(min_values = 50, dry_fraction = 0.8, maxdist = Inf)
        @test hash(NearestSites()) == hash(NearestSites(50, 0.8, Inf))
        @test NearestSites() != NearestSites(maxdist = 100) && NearestSites() != NearestSites(min_values = 49)
        @test repr(NearestSites()) == "NearestSites()"
        @test repr(NearestSites(min_values = 20, maxdist = 150)) == "NearestSites(min_values = 20, maxdist = 150.0)"
        for x in (NearestSites(), NearestSites(min_values = 20, dry_fraction = 0.5, maxdist = 150.0))
            @test Core.eval(ShowEval, Meta.parse(repr(x))) == x
            @test SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x)))) == x
        end
    end

    @testset "the pool of Mixture and Spliced" begin
        spliced(; kw...) = Spliced(Uniform(0.1, 1.0), EGPD; at = 1.0, kw...)
        for (m0, mp) in ((Mixture(Exponential, 2), Mixture(Exponential, 2; pool = NearestSites())),
                (spliced(), spliced(pool = NearestSites(maxdist = 30))))
            @test m0.pool === nothing && mp.pool isa NearestSites
            @test m0 != mp && hash(m0) != hash(mp)
            @test !occursin("pool", repr(m0)) && occursin("pool = NearestSites(", repr(mp))
            for x in (m0, mp)
                @test Core.eval(ShowEval, Meta.parse(repr(x))) == x
                @test SWGC.from_plain(JSON.parse(JSON.json(SWGC.to_plain(x)))) == x
            end
            # a file written before `pool` loads without pooling
            tree = SWGC.to_plain(mp)
            delete!(tree["fields"], "pool")
            @test SWGC.from_plain(JSON.parse(JSON.json(tree))) == m0
        end
        @test repr(Mixture(Gamma, 2; pool = NearestSites())) == "Mixture(Gamma, 2; pool = NearestSites())"
        @test repr(spliced(pool = NearestSites(min_values = 10))) ==
              "Spliced(Uniform(0.1, 1.0), Seasonal(EGPD); at = 1.0, pool = NearestSites(min_values = 10))"
        for bad in (true, 50, :nearest, (min_values = 50,))
            @test occursin("pool of Mixture", message(() -> Mixture(Exponential, 2; pool = bad)))
            @test occursin("pool of Spliced", message(() -> spliced(pool = bad)))
        end
    end

    # 4 sites on a line, at 0, 1, 2 and 4 km; 20 days
    dist = [abs(a - b) for a in [0.0, 1, 2, 4], b in [0.0, 1, 2, 4]]
    days = 1:20
    X = zeros(4, 20)
    X[1, [3, 9]] .= [1.0, 2.0]                         # 2 of 20 wet: 90 % dry
    X[2, 1:2:20] .= 10 .+ (1:10)                       # 10 wet
    X[3, 2:2:20] .= 30 .+ (1:10)
    X[4, :] .= 50 .+ (1:20)

    @testset "the rule and the order of the sites" begin
        v, from, n, np = B.pooled_values(NearestSites(min_values = 12), X, 1, days, above0, dist)
        @test v == [1.0, 2.0, (11:20)...] && from == [3, 9, 1:2:19...] && n == 2 && np == 2
        # until min_values: the next site adds all its values on the days
        v, from, n, np = B.pooled_values(NearestSites(min_values = 13), X, 1, days, above0, dist)
        @test v == [own(X, 1, days); own(X, 2, days); own(X, 3, days)] && n == 2 && np == 3
        @test from == [3, 9, 1:2:19..., 2:2:20...]
        # the days of the cell only
        v, from, _, _ = B.pooled_values(NearestSites(), X, 1, 1:10, above0, dist)
        @test from == [3, 9, 1, 3, 5, 7, 9, 2, 4, 6, 8, 10, 1:10...] && v == [X[1, [3, 9]]; X[2, 1:2:9]; X[3, 2:2:10]; X[4, 1:10]]
        # nothing never pools, and needs no distances
        @test B.pooled_values(nothing, X, 1, days, above0, nothing) == ([1.0, 2.0], [3, 9], 2, 1)
        # the predicate decides what is above the bound
        @test B.pooled_values(NearestSites(min_values = 11), X, 1, days, >(1.5), dist)[1] == [2.0; 11:20]
    end

    @testset "thresholds" begin
        # min_values: a cell with min_values values above the bound does not pool, one with fewer does
        @test B.pooled_values(NearestSites(min_values = 2, dry_fraction = 0.5), X, 1, days, above0, dist)[4] == 1
        @test B.pooled_values(NearestSites(min_values = 3, dry_fraction = 0.5), X, 1, days, above0, dist)[4] == 2
        # dry_fraction: 2 of 10 wet days is 80 % dry, 3 of 10 is 70 %, both exactly
        @test B.pooled_values(NearestSites(dry_fraction = 0.8), X, 1, 1:10, above0, dist)[4] == 4
        X3 = copy(X)
        X3[1, 5] = 0.5
        @test B.pooled_values(NearestSites(dry_fraction = 0.8), X3, 1, 1:10, above0, dist)[4] == 1
        @test B.pooled_values(NearestSites(dry_fraction = 0.7), X3, 1, 1:10, above0, dist)[4] == 4
        # 10 of 50 days, the threshold of R's rule
        X50 = [n <= 10 ? 1.0 : 0.0 for _ in 1:2, n in 1:50]
        d2 = [0.0 1; 1 0]
        @test B.pooled_values(NearestSites(), X50, 1, 1:50, above0, d2)[4] == 2
        @test B.pooled_values(NearestSites(), X50, 1, 1:49, above0, d2)[4] == 1
        # dry_fraction 0 pools every cell with fewer than min_values, 1 only a cell without values above the bound
        @test B.pooled_values(NearestSites(dry_fraction = 0), X, 4, days, above0, dist)[4] == 4
        @test B.pooled_values(NearestSites(dry_fraction = 1), X, 1, days, above0, dist)[4] == 1
        X0 = copy(X)
        X0[1, :] .= 0
        @test B.pooled_values(NearestSites(dry_fraction = 1, min_values = 5), X0, 1, days, above0, dist)[1:2] ==
              (own(X, 2, days), collect(1:2:19))
    end

    @testset "maxdist" begin
        # the site at exactly maxdist is read, the next one not: the cell keeps fewer than min_values values
        v, _, _, np = B.pooled_values(NearestSites(maxdist = 2), X, 1, days, above0, dist)
        @test np == 3 && length(v) == 22 < 50
        v, _, _, np = B.pooled_values(NearestSites(maxdist = 1.5), X, 1, days, above0, dist)
        @test np == 2 && length(v) == 12
        @test B.pooled_values(NearestSites(maxdist = 0.5), X, 1, days, above0, dist)[1:4] == ([1.0, 2.0], [3, 9], 2, 1)
        @test B.pooled_values(NearestSites(maxdist = 4), X, 1, days, above0, dist)[4] == 4
    end

    @testset "edges: one site, no values, no days, ties, no distances" begin
        # one site never pools, and needs no distances
        @test B.pooled_values(NearestSites(), X[1:1, :], 1, days, above0, nothing) == ([1.0, 2.0], [3, 9], 2, 1)
        # a cell without values above the bound pools; with dry neighbours it reads them all and stays empty
        X0 = zeros(4, 20)
        v, from, n, np = B.pooled_values(NearestSites(), X0, 2, days, above0, dist)
        @test isempty(v) && isempty(from) && n == 0 && np == 4
        X0[3, 7] = 4.0
        @test B.pooled_values(NearestSites(), X0, 2, days, above0, dist)[1:3] == ([4.0], [7], 0)
        # a cell without days does not pool, even without distances
        @test B.pooled_values(NearestSites(), X, 1, Int[], above0, nothing) == (Float64[], Int[], 0, 1)
        # ties: the sites at the same distance in the order of their index
        tie = [0.0 1 1 1; 1 0 2 2; 1 2 0 2; 1 2 2 0]
        v, _, _, np = B.pooled_values(NearestSites(min_values = 12), X, 1, days, above0, tie)
        @test v == [own(X, 1, days); own(X, 2, days)] && np == 2
        tie2 = [0.0 2 1 1; 2 0 2 2; 1 2 0 2; 1 2 2 0]
        v, _, _, np = B.pooled_values(NearestSites(min_values = 12), X, 1, days, above0, tie2)
        @test v == [own(X, 1, days); own(X, 3, days)] && np == 2
        # a site at distance 0 is read, before the site itself, which is skipped
        X2 = copy(X)
        X2[2, :] .= 0
        v, _, _, np = B.pooled_values(NearestSites(min_values = 3), X2, 2, days, above0, zeros(4, 4))
        @test v == [own(X, 1, days); own(X, 3, days)] && np == 3
        # a cell that pools needs the distances
        msg = message(() -> B.pooled_values(NearestSites(), X, 1, days, above0, nothing))
        @test occursin("distances", msg) && occursin("LAT and LON", msg)
    end
end
