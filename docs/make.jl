using Documenter
using DocumenterCitations
using DocumenterInterLinks
using Literate

using StochasticWeatherGenerators
import StochasticWeatherGeneratorsCore
import StochasticWeatherGeneratorsBlocks
import StochasticWeatherGeneratorsRegimeHMM
import StochasticWeatherGeneratorsSpaceTime
import StochasticWeatherGeneratorsWGEN

# JLD reconstructs types saved in .jld files by `eval`-ing their fully qualified
# name in `Main`. Documenter runs @example blocks in sandbox baremodules, so the
# `using` statements in the tutorials do not make those modules visible from `Main`.
# Every module appearing in a type stored in `assets/**/*.jld` must therefore be
# loaded here, otherwise the values come back as unusable reconstructed types:
#   JLD                       -> JLD.AssociativeWrapper (how nested `Dict`s are stored)
#   SmoothPeriodicStatsModels -> ARPeriodicHMM
#   Distributions             -> Bernoulli, MixtureModel, ArrayLikeVariate, ...
using JLD
using SmoothPeriodicStatsModels
using Distributions
using Random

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
# that this package requires (4.2) is not released.
spsm_docs = "https://dmetivie.github.io/SmoothPeriodicStatsModels.jl"
spsm_version = try
    Downloads.request("$spsm_docs/stable/objects.inv"; method = "HEAD", throw = false).status == 200 ? "stable" : "dev"
catch
    "dev"
end
links = InterLinks("SmoothPeriodicStatsModels" => "$spsm_docs/$spsm_version/")

# `SWG_DOCS_FAST=true` builds the site without the tutorials, to check the other pages.
FAST = get(ENV, "SWG_DOCS_FAST", "false") == "true"

# The tutorials are the scripts of `examples/v2`. Literate turns them into pages that Documenter executes.
examples_jl_path = joinpath(dirname(@__DIR__), "examples", "v2")
examples_md_path = joinpath(@__DIR__, "src", "examples")
mkpath(examples_md_path)

for file in readdir(examples_md_path)
    endswith(file, ".md") && rm(joinpath(examples_md_path, file))
end

if !FAST
    for file in readdir(examples_jl_path)
        if startswith(file, "tuto") && endswith(file, ".jl")
            Literate.markdown(joinpath(examples_jl_path, file), examples_md_path, mdstrings=true)
        end
    end
end

pages = [
    "Home" => "index.md",
    "Get started" => "getstarted.md",
    "Models" => [
        "Rainfall and regimes" => joinpath("models", "rain.md"),
        "Temperature and other variables" => joinpath("models", "others.md"),
    ],
    "Penalized fits" => "additional_loss.md",
    "Weather data" => "data.md",
    "Tutorials" => [
        "Multisite rainfall (HMM)" => joinpath("examples", "tuto_paper.md"),
        "Multisite rainfall (HMM + gaussian)" => joinpath("examples", "tuto_paper_HMMspatial.md"),
        "Multisite rainfall (spatial HMM + rain field)" => joinpath("examples", "tuto_paper_rain_field.md"),
        "Multivariate SWG: application to a crop model" => joinpath("examples", "tuto_add_station_variable.md"),
    ],
    "Migration from version 1" => "migration.md",
    "API" => [
        "Umbrella: data, plots, helpers" => joinpath("api", "umbrella.md"),
        "Core" => joinpath("api", "core.md"),
        "Blocks" => joinpath("api", "blocks.md"),
        "RegimeHMM" => joinpath("api", "regimehmm.md"),
        "WGEN" => joinpath("api", "wgen.md"),
        "SpaceTime" => joinpath("api", "spacetime.md"),
    ],
    "Other SWG packages" => "other_pkg.md",
    "Design" => "design.md",
]
FAST && filter!(page -> first(page) != "Tutorials", pages) # the tutorials are the targets of cross references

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
        StochasticWeatherGeneratorsWGEN,
    ],
    checkdocs=:public,
    warnonly=FAST ? [:cross_references] : false,
    pages=pages,
    plugins=[bib, links]
)

# Documenter can also automatically deploy documentation to gh-pages.
# See "Hosting Documentation" and deploydocs() in the Documenter manual
# for more information.
deploydocs(; repo="github.com/dmetivie/StochasticWeatherGenerators.jl", devbranch="master")
