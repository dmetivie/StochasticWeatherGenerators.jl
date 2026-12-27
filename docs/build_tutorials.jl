# Run the tutorials of `examples/v2` once and write their pages, outputs and figures included, to `docs/src/examples`.
#
#   julia --threads 4 --project=docs docs/build_tutorials.jl                    # every tutorial
#   julia --threads 4 --project=docs docs/build_tutorials.jl tuto_paper ...     # some of them, by name
#
# The pages are committed. `docs/make.jl` uses them as they are and runs no tutorial, so a change to a tutorial shows
# on the site once this script has been run and its output committed. The figures are not committed on this branch:
# the script replaces those of the tutorials it ran in the single commit of the orphan branch `tutorial-figures`,
# which is then pushed with `git push --force origin tutorial-figures`. The workflow "Tutorials" of
# `.github/workflows` runs it on demand.

using Literate

# Literate runs each tutorial in a sandbox module, and JLD rebuilds the types of a `.jld` file by `eval`-ing their
# names in `Main`: every module of a type stored in `assets/**/*.jld` is loaded here (see `docs/make.jl`).
using StochasticWeatherGenerators
using JLD
using SmoothPeriodicStatsModels
using Distributions
using Random

# Literate writes the HTML form of a result first, and a Makie figure has one: its PNG inlined in base64. Without it,
# each figure is saved as its own PNG file next to the page.
using CairoMakie
Base.showable(::MIME"text/html", ::CairoMakie.Makie.FigureLike) = false

# Literate keeps what `display(x)` shows for notebooks only, and a markdown page loses it: it is written here, shortened,
# to the output that Literate captures and prints below the cell. This replaces a method of Literate.
function Base.display(ld::Literate.LiterateDisplay, x)
    if x isa CairoMakie.Makie.FigureLike
        push!(ld.data, x)
    else
        show(IOContext(stdout, :limit => true, :displaysize => (40, 120)), MIME("text/plain"), x)
        println(stdout)
    end
    return nothing
end

const SRC = joinpath(dirname(@__DIR__), "examples", "v2")
const OUT = joinpath(@__DIR__, "src", "examples")

names = isempty(ARGS) ? [splitext(f)[1] for f in readdir(SRC) if startswith(f, "tuto") && endswith(f, ".jl")] :
        [splitext(a)[1] for a in ARGS]
for n in names
    isfile(joinpath(SRC, "$n.jl")) || error("no tutorial $n.jl in $SRC")
end
mkpath(OUT)

for n in names
    # the figures of an earlier build of this tutorial
    for f in readdir(OUT)
        startswith(f, "$(n)-") && rm(joinpath(OUT, f))
    end
    @info "Running $n"
    t = @elapsed Literate.markdown(joinpath(SRC, "$n.jl"), OUT; execute = true, mdstrings = true,
        image_formats = [(MIME("image/png"), ".png")])
    @info "$n: $(round(t / 60; digits = 1)) min"
    # the local paths printed by the tutorials (`Pkg.status()`) are written relative to the repository, and the
    # file locations of the log messages are dropped
    page = joinpath(OUT, "$n.md")
    text = replace(read(page, String), r"^(└ @ \S+) .*$"m => s"\1")
    root = dirname(@__DIR__)
    for (p, r) in ((escape_string(root), "."), (root, "."), (replace(root, '\\' => '/'), "."),
                   (escape_string(homedir()), "~"), (homedir(), "~"), (replace(homedir(), '\\' => '/'), "~"))
        text = replace(text, Regex(replace(p, r"[\\^$.|?*+()\[\]{}]" => s"\\\0"), "i") => r) # `c:` or `C:`
    end
    write(page, text)
    # Literate prints a result in full: a large array or table belongs behind a `;`
    for (i, l) in enumerate(eachline(page))
        length(l) > 10_000 && @warn "$n.md: line $i has $(length(l)) characters; end its cell with `;`?"
    end
    filesize(page) > 2^20 && @warn "$n.md has $(round(filesize(page) / 2^20; digits = 1)) MB"
end

# the new commit of `tutorial-figures` keeps the figures of the other tutorials and takes the new ones of these
root = dirname(@__DIR__)
withenv("GIT_INDEX_FILE" => tempname()) do
    base = filter(r -> success(pipeline(`git -C $root rev-parse --verify --quiet $r`; stdout = devnull)),
                  ["tutorial-figures", "origin/tutorial-figures"])
    isempty(base) || run(`git -C $root read-tree $(first(base))`)
    for n in names
        run(`git -C $root rm --cached --force --quiet --ignore-unmatch -- "docs/src/examples/$n-*.png"`)
    end
    new = ["docs/src/examples/$f" for n in names for f in readdir(OUT) if startswith(f, "$n-") && endswith(f, ".png")]
    isempty(new) || run(`git -C $root add --force -- $new`)
    tree = readchomp(`git -C $root write-tree`)
    commit = readchomp(`git -C $root commit-tree $tree -m "Figures of the tutorials, written by docs/build_tutorials.jl"`)
    run(`git -C $root branch --force tutorial-figures $commit`)
end
@info "The figures are on the branch tutorial-figures: push them with `git push --force origin tutorial-figures`"
