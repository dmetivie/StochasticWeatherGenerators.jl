# Writes docs/src/migration.md from the lists of exported names of the old versions.
#
# Reads, in this folder:
#   names_swg_1.3.1.txt, names_swg_1.4.0.txt   `names(StochasticWeatherGenerators)` of the old versions, one name per line
#   names_spsm_4.1.0.txt                       `names(SmoothPeriodicStatsModels)` of SPSM 4.1.0
#   names_swg_2.0.0.txt, names_spsm_5.0.txt    `name exported|public` of the new versions
#   migration_template.md                      the text of the page, with the tables as placeholders
# Every old name gets a row; a name that is neither in the new lists nor in the tables below is an error.
#
#   julia docs/migration/make_migration.jl          (offline; the lists are made by dump_names.jl)

const DIR = @__DIR__
const OUT = joinpath(DIR, "..", "src", "migration.md")

readnames(file) = [strip(l) for l in readlines(joinpath(DIR, file)) if !isempty(strip(l))]
readvisibility(file) = Dict(String(first(split(l))) => String(last(split(l))) for l in readnames(file))

# the names that are not in the new lists: (status, replacement)
const SWG_GONE = Dict{String,Tuple{String,String}}(
    "fit_mle_RO" => ("removed", "the `Occurrence` of a `Rain()` block; `fit(RegimeHMM(regimes = Regimes(...)), obs)` fits it given the regimes"),
    "fit_mle_RR" => ("removed", "`Rain(amount = Mixture(Exponential, 2))`"),
    "mix_ini" => ("removed", "`Mixture(Exponential, 2)`; `fit` chooses its starting point"),
    "cor_RR" => ("removed", "`PairwiseRank()`, the estimator of the `MultisiteGaussian` dependence of `Rain`; `correlation(g, :RR; regime)` reads the fit"),
    "cov_RR" => ("removed", "`PairwiseRank()`, the estimator of the `MultisiteGaussian` dependence of `Rain`; `correlation(g, :RR; regime)` reads the fit"),
    "rand_RR" => ("removed", "`simulate(g, dates; nsim, seed)`"),
    "joint_rain" => ("removed", "`PairwiseRank()`, the estimator of the `MultisiteGaussian` dependence of `Rain`"),
    "Σ_Spearman2Pearson" => ("removed", "`PairwiseRank()`, the estimator of the `MultisiteGaussian` dependence of `Rain`"),
    "Σ_Kendall2Pearson" => ("removed", "none"),
    "corTail" => ("removed", "none"),
    "fit_AR1" => ("removed", "`Temperature()`, or `Variable(Normal; dynamics = AR1())`"),
    "cov_ar1" => ("removed", "`PearsonResiduals()`, the estimator of the dependence of `Temperature()`; `correlation(g, :TX; regime)` reads the fit"),
    "fit_TN" => ("removed", "`Difference(:TX, Gamma)`"),
    "cor_groupby" => ("removed", "`Difference(:TX, Gamma)`"),
    "cor_groupbyTXTN" => ("removed", "`Difference(:TX, Gamma)`"),
    "rand_cond" => ("removed", "`simulate(g, dates; nsim, seed)` of a generator with a `Difference` block"),
    "wgen" => ("removed", "`Wilks1998()`"),
    "fit_wgen" => ("removed", "`fit(Wilks1998(order = p), obs)`"),
    "fit_markov_chain" => ("removed", "`fit(Wilks1998(order = p), obs)`; `OccurrenceFit(counting = :legacy)` reproduces the transition counts"),
    "fit_Ω" => ("removed", "`MomentMatching()`, the estimator of the `Wilks1998` dependence"),
    "simulate_markov_gaussian" => ("removed", "`simulate(g, dates; nsim, seed)`"),
    "longuest_spell" => ("renamed", "`longest_spell`"),
    "collect_data_MeteoFrance" => ("removed", "none: `read_stations(MeteoFrance(), ...)` raises an error, the reader is not available; read the files with CSV.jl"),
    "download_data_MeteoFrance" => ("removed", "none: the data.gouv.fr API changed in 2024"),
)

# a note that goes with a name that is still there
const SWG_NOTES = Dict{String,String}(
    "collect_data_ECA" => "`read_stations(ECA(), staids, path)` is the reader of the generators",
    "collect_data_INRAE" => "`read_stations(INRAE(), files)` is the reader of the generators",
    "dayofyear_Leap" => "`Leap366()` is the calendar of the generators",
    "monthly_agg" => "now in `StochasticWeatherGeneratorsCore`, as `VCX3`, `pmf_spell` and `longest_spell`",
    "VCX3" => "now in `StochasticWeatherGeneratorsCore`",
    "pmf_spell" => "now in `StochasticWeatherGeneratorsCore`",
)

const SPSM_GONE = Dict{String,Tuple{String,String}}(
    "TimeVaryingFit" => ("removed", "the value of `fit(family, ...)` of `SmoothPeriodicStatsModels.TimeVaryingParameters`"),
    "mixture_weight_spec" => ("removed", "none"),
    "mixture_weights" => ("removed", "`probs(m(t))` at one period index, `probs.(mixtures(m))` over the period"),
    "Trig2ARPeriodicHMM" => ("renamed", "`ARPeriodicHMM(a, θᴬ, θᴮ, T)`, or `SmoothARPeriodicHMM(a, θᴬ, θᴮ, T)`"),
    "Trig2ARPeriodicHMMSpatial" => ("renamed", "`ARPeriodicHMMSpatial`, or `SmoothARPeriodicHMMSpatial`"),
    "randARPeriodicHMM" => ("removed", "`SmoothARPeriodicHMM(K, D, T; memory, season)`, a model of a given size with equal states"),
    "fit_θ" => ("removed", "`fit_mle(m, y; n2t, solver)`"),
    "fit_θ!" => ("removed", "`initialize(m0, Y; n2t, past, method = SliceEM(...))`"),
    "fit_θᴬ!" => ("removed", "`initialize(m0, Y; n2t, past, method = SliceEM(...))`"),
    "fit_θᴮ!" => ("removed", "`initialize(m0, Y; n2t, past, method = SliceEM(...))`"),
    "fit_mle_RO" => ("removed", "`fit_mle(SmoothARPeriodicHMM(K, D, T; memory, season = d), Y, OneHot(z, K); past, n2t)`"),
    "fit_mle_all_slices" => ("removed", "`initialize(m0, Y; n2t, past, method = SliceEM(window, n_random, dirichlet))`"),
    "μₜ" => ("removed", "`curve(m, name)`, or the link of the family applied to `design_matrix(basis, t) * θ`"),
    "ρₜ" => ("removed", "`curve(m, name)`, or the link of the family applied to `design_matrix(basis, t) * θ`"),
    "σₜ" => ("removed", "`curve(m, name)`, or the link of the family applied to `design_matrix(basis, t) * θ`"),
    "αₜ" => ("removed", "`curve(m, name)`, or the link of the family applied to `design_matrix(basis, t) * θ`"),
    "params" => ("removed", "`m(t)`"),
    "parameters" => ("renamed", "`coef(m)`"),
    "nparams" => ("renamed", "`length(coef(m))`"),
)

const SPSM_NOTES = Dict{String,String}(
    "fit_mle" => "returns the model alone, `n2t` is required, `Y_past` and integer state paths are gone (see the call forms)",
    "fit" => "`fit(SeasonalFit, m, y; ...)` returns the model, the `FitHistory` and the information criteria",
    "viterbi" => "takes `n2t` and `past` (see the call forms)",
    "loglikelihood" => "takes `n2t` and `past`, and `OneHot(z, K)` for a state path",
    "loglikelihoods" => "`N × K` matrix, one column per hidden state; takes `n2t` and `past`",
)

# `name` and its link-free form
code(s) = "`" * s * "`"

function swg_rows()
    v13, v14 = readnames("names_swg_1.3.1.txt"), readnames("names_swg_1.4.0.txt")
    new = readvisibility("names_swg_2.0.0.txt")
    rows = String[]
    counts = Dict("kept" => 0, "renamed" => 0, "moved" => 0, "removed" => 0)
    for n in sort!(collect(union(v13, v14)); by = lowercase)
        versions = join([v for (v, l) in (("1.3.1", v13), ("1.4.0", v14)) if n in l], ", ")
        if haskey(SWG_GONE, n)
            haskey(new, n) && error("$n is in the 2.0 names and in the table of the gone names")
            status, text = SWG_GONE[n]
        elseif get(new, n, "") == "exported"
            status, text = "kept", code(n) * " (exported)"
        elseif get(new, n, "") == "public"
            status, text = "moved", code("StochasticWeatherGenerators.$n") * " (public, not exported)"
        else
            error("no row for the SWG name $n: it is not in names_swg_2.0.0.txt, add it to SWG_GONE")
        end
        haskey(SWG_NOTES, n) && (text *= "; " * SWG_NOTES[n])
        counts[status] += 1
        push!(rows, "| $(code(n)) | $versions | $status | $text |")
    end
    return rows, counts
end

function spsm_rows()
    old = readnames("names_spsm_4.1.0.txt")
    new = readvisibility("names_spsm_5.0.txt")
    rows = String[]
    counts = Dict("kept" => 0, "renamed" => 0, "moved" => 0, "removed" => 0)
    for n in sort!(copy(old); by = lowercase)
        if haskey(SPSM_GONE, n)
            haskey(new, n) && error("$n is in the 5.0 names and in the table of the gone names")
            status, text = SPSM_GONE[n]
        elseif get(new, n, "") == "exported"
            status, text = "kept", code(n) * " (exported)"
        elseif get(new, n, "") == "public"
            status, text = "moved", code("SmoothPeriodicStatsModels.$n") * " (public, not exported)"
        else
            error("no row for the SPSM name $n: it is not in names_spsm_5.0.txt, add it to SPSM_GONE")
        end
        haskey(SPSM_NOTES, n) && (text *= "; " * SPSM_NOTES[n])
        counts[status] += 1
        push!(rows, "| $(code(n)) | $status | $text |")
    end
    return rows, counts
end

summary(counts) = join(["$(counts[s]) $s" for s in ("kept", "renamed", "moved", "removed")], ", ")

function make()
    swg, swg_counts = swg_rows()
    spsm, spsm_counts = spsm_rows()
    nswg = length(union(readnames("names_swg_1.3.1.txt"), readnames("names_swg_1.4.0.txt")))
    page = read(joinpath(DIR, "migration_template.md"), String)
    table(header, rows) = join([header; "|" * repeat("---|", count('|', header) - 1); rows], "\n")
    page = replace(page,
        "{{SWG_TABLE}}" => table("| Name | Exported in | Status | In 2.0 |", swg),
        "{{SWG_SUMMARY}}" => "$nswg names: " * summary(swg_counts),
        "{{SPSM_TABLE}}" => table("| Name | Status | In SPSM 5.0 |", spsm),
        "{{SPSM_SUMMARY}}" => "$(length(spsm)) names: " * summary(spsm_counts),
        "{{N13}}" => string(length(readnames("names_swg_1.3.1.txt"))),
        "{{N14}}" => string(length(readnames("names_swg_1.4.0.txt"))),
        "{{N41}}" => string(length(readnames("names_spsm_4.1.0.txt"))))
    open(OUT, "w") do io
        print(io, page)
    end
    println("wrote ", relpath(OUT), ": ", length(swg), " SWG rows (", summary(swg_counts), "), ",
        length(spsm), " SPSM rows (", summary(spsm_counts), ")")
end

make()
