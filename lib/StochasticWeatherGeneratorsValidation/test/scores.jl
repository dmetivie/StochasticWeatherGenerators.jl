brute_crps(y, x) = mean(abs.(x .- y)) - mean(abs(a - b) for a in x, b in x) / 2

@testset "crps" begin
    @test crps(0, [1.0, 3.0]) == 2 - 0.5
    @test crps(2, [1.0, 3.0]) == 1 - 0.5
    @test crps(1.5, [4.0]) == 2.5
    rng = Xoshiro(2)
    x = round.(randn(rng, 57); digits = 1)     # with ties
    for y in (-5.0, 0.0, x[3], 7.0)
        @test crps(y, x) ≈ brute_crps(y, x)
    end
    @test isnan(crps(0.0, [1.0, NaN]))
    @test_throws ArgumentError crps(0.0, Float64[])
end

@testset "energy and variogram scores" begin
    @test energy_score([0.0, 0.0], reshape([3.0, 4.0], 2, 1)) == 5
    rng = Xoshiro(3)
    X, y = randn(rng, 4, 9), randn(rng, 4)
    norm2(a) = sqrt(sum(abs2, a))
    @test energy_score(y, X) ≈ mean(norm2(X[:, m] - y) for m in 1:9) -
                               mean(norm2(X[:, a] - X[:, b]) for a in 1:9, b in 1:9) / 2
    @test energy_score(y[1:1], X[1:1, :]) ≈ crps(y[1], X[1, :])
    # y differences: 4; members: 1 and 9, so sqrt gives 2 against (1 + 3) / 2, on the two ordered pairs
    @test variogram_score([0.0, 4.0], [0.0 0.0; 1.0 9.0]) == 0
    @test variogram_score([0.0, 9.0], [0.0 0.0; 1.0 1.0]) == 2 * (3 - 1)^2
    @test variogram_score([0.0, 9.0], [0.0 0.0; 1.0 1.0]; p = 1) == 2 * (9 - 1)^2
    @test variogram_score([0.0, 9.0], [0.0 0.0; 1.0 1.0]; weights = [0 1; 0 0]) == 4
    W = rand(rng, 4, 4)
    @test variogram_score(y, X; weights = W) ≈
          sum(W[i, j] * (sqrt(abs(y[i] - y[j])) - mean(sqrt.(abs.(X[i, :] .- X[j, :]))))^2 for i in 1:4, j in 1:4)
    @test variogram_score(y[1:1], X[1:1, :]) == 0
    @test_throws DimensionMismatch energy_score(y[1:2], X)
    @test_throws DimensionMismatch variogram_score(y, X; weights = ones(2, 2))
end
