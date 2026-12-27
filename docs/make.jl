using Documenter
using DocumenterCitations
using DocumenterInterLinks

using StochasticWeatherGenerators
import StochasticWeatherGeneratorsCore
import StochasticWeatherGeneratorsBlocks
import StochasticWeatherGeneratorsRegimeHMM
import StochasticWeatherGeneratorsSpaceTime
import StochasticWeatherGeneratorsWilks
import StochasticWeatherGeneratorsMSTWeatherGen
import StochasticWeatherGeneratorsValidation
import StochasticWeatherGeneratorsNonParametrics

using Pkg
import Downloads

PROJECT_TOML = Pkg.TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))
PkgVERSION = PROJECT_TOML["version"]
NAME = PROJECT_TOML["name"]
GITHUB = "https://github.com/dmetivie/StochasticWeatherGenerators.jl"

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "biblio_swg.bib"),
    style=:authoryear #:numeric  # default
)

# Links to the SmoothPeriodicStatsModels documentation: its `stable` version, or `dev` while the version
# that this package requires (4.3) is not released.
spsm_docs = "https://dmetivie.github.io/SmoothPeriodicStatsModels.jl"
spsm_version = try
    Downloads.request("$spsm_docs/stable/objects.inv"; method = "HEAD", throw = false).status == 200 ? "stable" : "dev"
catch
    "dev"
end
links = InterLinks("SmoothPeriodicStatsModels" => "$spsm_docs/$spsm_version/")

# The tutorials are the pages of `docs/src/examples`, written with their outputs by `docs/build_tutorials.jl` from the
# scripts of `examples/v2`, and committed: the build of the site runs none of them.
examples_md_path = joinpath(@__DIR__, "src", "examples")
for file in readdir(joinpath(dirname(@__DIR__), "examples", "v2"))
    (startswith(file, "tuto") && endswith(file, ".jl")) || continue
    page = joinpath(examples_md_path, replace(file, ".jl" => ".md"))
    isfile(page) || error("$page is missing: run `julia --project=docs docs/build_tutorials.jl $(splitext(file)[1])`")
end

# Their figures are kept on the orphan branch `tutorial-figures`, not on this one: the missing ones are taken from it.
figures = unique(m.captures[1] for f in readdir(examples_md_path) if endswith(f, ".md")
                 for m in eachmatch(r"!\[[^\]]*\]\(([^)/]+\.png)\)", read(joinpath(examples_md_path, f), String)))
absent = filter(f -> !isfile(joinpath(examples_md_path, f)), figures)
if !isempty(absent)
    root = dirname(@__DIR__)
    refs = filter(r -> success(pipeline(`git -C $root rev-parse --verify --quiet $r`; stdout = devnull)),
                  ["tutorial-figures", "origin/tutorial-figures"])
    isempty(refs) && error("$(length(absent)) figures of the tutorials are missing: run `git fetch origin tutorial-figures`")
    run(`git -C $root restore --source=$(first(refs)) --worktree -- $(["docs/src/examples/$f" for f in absent])`)
end

tutorials = [
    "Multisite rainfall (HMM)" => joinpath("examples", "tuto_paper.md"),
    "Multisite rainfall (HMM + gaussian)" => joinpath("examples", "tuto_paper_HMMspatial.md"),
    "Multisite rainfall (spatial HMM + rain field)" => joinpath("examples", "tuto_paper_rain_field.md"),
    "Multivariate SWG: application to a crop model" => joinpath("examples", "tuto_add_station_variable.md"),
    "Dry spells and rainfall deficits" => joinpath("examples", "tuto_drought.md"),
    "Several variables in space and time (MSTWeatherGen)" => joinpath("examples", "tuto_mstweathergen.md"),
]
pages = [
    "Home" => "index.md",
    "Get started" => "getstarted.md",
    "Fitting: models and algorithms" => "fitting.md",
    "Comparing models" => "comparing.md",
    "Validating a generator" => "validation.md",
    "Benchmarks" => "benchmarks.md",
    "Models" => [
        "Rainfall and regimes" => joinpath("models", "rain.md"),
        "Temperature and other variables" => joinpath("models", "others.md"),
        "Several variables in space and time (MSTWeatherGen)" => joinpath("models", "mstweathergen.md"),
    ],
    "Penalized fits" => "additional_loss.md",
    "Weather data" => "data.md",
    "Tutorials" => tutorials,
    "Migration from version 1" => "migration.md",
    "API" => [
        "Umbrella: data, plots, helpers" => joinpath("api", "umbrella.md"),
        "Core" => joinpath("api", "core.md"),
        "Blocks" => joinpath("api", "blocks.md"),
        "RegimeHMM" => joinpath("api", "regimehmm.md"),
        "Wilks" => joinpath("api", "wilks.md"),
        "SpaceTime" => joinpath("api", "spacetime.md"),
        "MSTWeatherGen" => joinpath("api", "mstweathergen.md"),
        "Validation" => joinpath("api", "validation.md"),
        "NonParametrics" => joinpath("api", "nonparametrics.md"),
    ],
    "Other SWG packages" => "other_pkg.md",
    "Design" => "design.md",
]

fmt = Documenter.HTML(
    prettyurls=true,
    repolink=GITHUB,
    canonical="https://dmetivie.github.io/StochasticWeatherGenerators.jl",
    assets=String["assets/citations.css", "assets/table.css", "assets/favicon.ico"],
    size_threshold_warn=150 * 2^10, # the Blocks API page has more than 100 KiB of docstrings
    footer="[$NAME.jl]($GITHUB) v$PkgVERSION docs powered by [Documenter.jl](https://github.com/JuliaDocs/Documenter.jl)."
)

@time makedocs(
    sitename="StochasticWeatherGenerators.jl",
    authors="David Métivier",
    format=fmt,
    modules=[
        StochasticWeatherGenerators,
        StochasticWeatherGeneratorsCore,
        StochasticWeatherGeneratorsBlocks,
        StochasticWeatherGeneratorsRegimeHMM,
        StochasticWeatherGeneratorsSpaceTime,
        StochasticWeatherGeneratorsWilks,
        StochasticWeatherGeneratorsMSTWeatherGen,
        StochasticWeatherGeneratorsValidation,
        StochasticWeatherGeneratorsNonParametrics,
    ],
    checkdocs=:public,
    warnonly=false,
    pages=pages,
    plugins=[bib, links]
)

# Documenter can also automatically deploy documentation to gh-pages.
# See "Hosting Documentation" and deploydocs() in the Documenter manual
# for more information.
deploydocs(; repo="github.com/dmetivie/StochasticWeatherGenerators.jl", devbranch="master")
