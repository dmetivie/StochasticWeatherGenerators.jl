# Shared helpers of the tests: messages of errors, the four seasons, synthetic label paths and data.

const FOUR = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11)

# the message of the ArgumentError thrown by f, "" when it does not throw
message(f) = try
    f()
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end

# the dates of whole years
days_of(years) = collect(Date(first(years)):Day(1):Date(last(years), 12, 31))

# a Markov chain of labels with the transition matrix P(t) (K×K) at the period index t of the origin day
function seasonal_chain(rng, dts, P)
    t(d) = SWGC.period_index(SWGC.Leap366(), d)
    K = size(P(1), 1)
    z = Vector{Int}(undef, length(dts))
    z[1] = rand(rng, 1:K)
    for n in 2:length(dts)
        p = P(t(dts[n-1]))[z[n-1], :]
        z[n] = something(findfirst(>=(rand(rng)), cumsum(p)), K)
    end
    return z
end

# the transition matrix of a 3-label chain whose persistence follows the season
function smooth_P(t)
    c = cos(2π * t / 366)
    stay = [0.6 + 0.2c, 0.5 - 0.2c, 0.55]
    P = zeros(3, 3)
    for i in 1:3
        P[i, :] .= (1 - stay[i]) / 2
        P[i, i] = stay[i]
    end
    return P
end

# site coordinates on a line of longitudes, 0.1° apart
line_coords(D) = (LAT = fill(45.0, D), LON = 5.0 .+ 0.1 .* (0:D-1))
