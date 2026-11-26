# Writes the lists of exported names that `make_migration.jl` reads.
#
#   names_swg_1.3.1.txt   exports of the registered SWG 1.3.1, read from its source (it does not precompile on Julia 1.13)
#   names_swg_1.4.0.txt   `names(StochasticWeatherGenerators)` in the pinned legacy environment test/reference
#   names_spsm_4.1.0.txt  `names(SmoothPeriodicStatsModels)` of the registered SPSM 4.1.0, same environment
#   names_swg_2.0.0.txt   `name exported|public` of this package, from the docs environment
#   names_spsm_5.0.txt    `name exported|public` of the `export` and `public` lines of the SPSM 5.0 branch (v5), read from its source
#
# From the repository root:
#   julia --project=test/reference docs/migration/dump_names.jl legacy
#   julia --project=docs docs/migration/dump_names.jl current
#   julia docs/migration/dump_names.jl swg131 <src/StochasticWeatherGenerators.jl of the registered 1.3.1>
#   julia docs/migration/dump_names.jl spsm5 <src/SmoothPeriodicStatsModels.jl of the 5.0 branch>

const DIR = @__DIR__

function write_names(file, ns)
    open(joinpath(DIR, file), "w") do io
        foreach(n -> println(io, n), ns)
    end
    println(file, ": ", length(ns), " names")
end

visible(M) = sort!(String.(filter(n -> n !== nameof(M) && !startswith(String(n), "#"), names(M))))

mode = get(ARGS, 1, "")
if mode == "legacy"
    @eval using SmoothPeriodicStatsModels, StochasticWeatherGenerators
    @assert string(Base.invokelatest(pkgversion, StochasticWeatherGenerators)) == "1.4.0"
    @assert string(Base.invokelatest(pkgversion, SmoothPeriodicStatsModels)) == "4.1.0"
    write_names("names_swg_1.4.0.txt", Base.invokelatest(visible, StochasticWeatherGenerators))
    write_names("names_spsm_4.1.0.txt", Base.invokelatest(visible, SmoothPeriodicStatsModels))
elseif mode == "current"
    @eval using StochasticWeatherGenerators
    M = StochasticWeatherGenerators
    ns = Base.invokelatest(visible, M)
    write_names("names_swg_2.0.0.txt", [n * (Base.invokelatest(Base.isexported, M, Symbol(n)) ? " exported" : " public") for n in ns])
elseif mode in ("swg131", "spsm5")
    exported, public = String[], String[]
    function walk(ex)
        ex isa Expr || return
        ex.head === :export ? append!(exported, String.(ex.args)) :
        ex.head === :public ? append!(public, String.(ex.args)) : foreach(walk, ex.args)
    end
    walk(Meta.parseall(read(ARGS[2], String)))
    sort!(unique!(exported)); sort!(unique!(public))
    if mode == "swg131"
        write_names("names_swg_1.3.1.txt", exported)
    else
        write_names("names_spsm_5.0.txt", [exported .* " exported"; public .* " public"] |> sort)
    end
else
    error("usage: dump_names.jl legacy | current | swg131 <path> | spsm5 <path>")
end
