# Shared test helpers: the legacy reference fixtures of the WGEN fit of version 1.

const FIX = normpath(joinpath(@__DIR__, "..", "..", "..", "test", "reference", "fixtures"))

readfix(name) = JSON.parsefile(joinpath(FIX, name))

# the algorithm that counts the transitions as version 1 did
const LEGACY = TwoStage(RR = (occurrence = OccurrenceFit(counting = :legacy),))

# the fixture rain (3 stations, 2001-2006) as weather data with the single variable RR
rr_data() = WeatherData(CSV.File(joinpath(FIX, "data.csv")); variables = [:RR], verbose = false)

# index h of a legacy WGEN state vector (oldest day first), as `1 + Σ s[p-i+1] 2^(p-i)`
legacy_h(state) = (p = length(state); 1 + sum(state[p-i+1] * 2^(p - i) for i in 1:p))

# the legacy wet probabilities of order index `io` of `wgen.json` as a 1×D×H×12 array, and its 12 matrices Ω
function legacy_tables(io)
    w = readfix("wgen.json")["orders"][io]
    D = length(w["p_wet"])
    P = zeros(1, D, 2^w["p"], 12)
    for s in 1:D, m in 1:12, (si, state) in enumerate(w["states"])
        P[1, s, legacy_h(state), m] = w["p_wet"][s][m][si]
    end
    Ω = [Float64[w["Omega"][m][i][j] for i in 1:D, j in 1:D] for m in 1:12]
    return P, Ω
end
