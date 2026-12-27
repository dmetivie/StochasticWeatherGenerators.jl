# Readers of station files into one long DataFrame, the input of `fit`.

"""
    StationSource

Supertype of the sources of station data that [`read_stations`](@ref) reads.
"""
abstract type StationSource end

"""
    INRAE()

The source of INRAE CLIMATIK station files, to be read by [`read_stations`](@ref).
"""
struct INRAE <: StationSource end

"""
    ECA()

The source of European Climate Assessment & Dataset (ECA&D) station files, to be read by [`read_stations`](@ref).
"""
struct ECA <: StationSource end

"""
    MeteoFrance()

The source of Météo-France station data, disabled since the data.gouv.fr API changed in 2024.
"""
struct MeteoFrance <: StationSource end

"""
    read_stations(INRAE(), files; impute = Symbol[], warn_missing = false) -> DataFrame
    read_stations(ECA(), staids, path; var = "RR", dates = nothing, scale = 0.1, url = false,
                  stations_file = nothing, header = nothing, skipto = nothing) -> DataFrame

Read the stations of a source into one long `DataFrame`, with a row per station and day.

`INRAE()` reads CLIMATIK files, local paths or URLs, and returns the columns `DATE, STAID, RR, TN, TX, QQ, ETPP`.
`impute` lists the columns whose missing values are interpolated, and `warn_missing` warns about missing values.

`ECA()` reads the files `ECA_blend_<var>/<VAR>_STAID<id>.txt` of `path`, or `<VAR>_STAID<id>.txt` when `path` has no
such subfolder, for the stations `staids`. It returns `DATE, STAID` and the column `var`, multiplied by `scale`; values
flagged missing are `missing`. `dates = (first, last)` keeps these days, `url = true` reads `path * "STAID<id>.txt"`
from the web, and `stations_file` adds the columns `LAT` and `LON` in decimal degrees. `header` and `skipto` are the
lines of the column names and of the first row; by default the column names are on the first line starting with `STAID`
or `SOUID`.
"""
function read_stations end

function read_stations(::INRAE, files::AbstractVector{<:AbstractString}; impute = Symbol[], warn_missing = false)
    isempty(files) && throw(ArgumentError("no INRAE station file given"))
    dfs = map(files) do f
        remote = startswith(f, "http")
        file = remote ? Downloads.download(f, tempname()) : f
        try
            isfile(file) || throw(ArgumentError("INRAE station file not found: $f"))
            df = collect_data_INRAE(file; show_warning = warn_missing, impute_missing = impute)
            return select(df, :DATE, :STAID, :RR, :TN, :TX, :QQ, :ETPP)
        finally
            remote && rm(file; force = true)
        end
    end
    return reduce(vcat, dfs)
end

# the ECA file of a station: in the subfolder of the variable, or in `path` itself when there is no such subfolder
function _eca_file(path, var, staid)
    name = string(uppercase(var), "_", @sprintf("STAID%06.d.txt", staid))
    folder = joinpath(path, "ECA_blend_$(lowercase(var))")
    nested, flat = joinpath(folder, name), joinpath(path, name)
    isdir(folder) && return nested
    isfile(flat) || throw(ArgumentError("ECA file of STAID $staid not found: tried $nested and $flat"))
    return flat
end

# the table of an ECA file; without `header`, the column names are on the first line starting with STAID or SOUID
function _read_eca_table(file; header = nothing, skipto = nothing, label = file, kwargs...)
    source = file
    if header === nothing
        lines = readlines(file)
        i = findfirst(l -> startswith(lstrip(l), r"(STAID|SOUID)\s*,"), lines)
        i === nothing && throw(ArgumentError("no line of column names, starting with STAID or SOUID, in $label"))
        if skipto === nothing
            source, header = IOBuffer(join(view(lines, i:length(lines)), '\n')), 1
        else
            header = i
        end
    end
    skipto === nothing && return CSV.read(source, DataFrame; header, kwargs...)
    return CSV.read(source, DataFrame; header, skipto, kwargs...)
end

function read_stations(::ECA, staids::AbstractVector{<:Integer}, path::AbstractString; var = "RR", dates = nothing,
        scale = 0.1, url::Bool = false, stations_file = nothing, header::Union{Nothing,Integer} = nothing,
        skipto::Union{Nothing,Integer} = nothing)
    isempty(staids) && throw(ArgumentError("no ECA station id given"))
    allunique(staids) || throw(ArgumentError("duplicate station ids in $(collect(staids))"))
    dates === nothing || (dates isa Tuple{Date,Date} && dates[1] <= dates[2]) ||
        throw(ArgumentError("dates must be nothing or a tuple (first, last) of Date values, got $(repr(dates))"))
    stations_file === nothing || isfile(stations_file) ||
        throw(ArgumentError("stations file not found: $stations_file"))
    var = uppercase(string(var))
    col, quality = Symbol(var), Symbol("Q_", var)
    coordinates = stations_file === nothing ? nothing : _station_coordinates(stations_file, staids)

    dfs = map(staids) do id
        file = url ? Base.download(string(path, @sprintf("STAID%06.d.txt", id))) : _eca_file(path, var, id)
        url || isfile(file) || throw(ArgumentError("ECA file of STAID $id not found: $file"))
        df = try
            _read_eca_table(file; header, skipto, label = url ? "the ECA file of STAID $id" : file, comment = "#",
                delim = ",", stripwhitespace = true, normalizenames = true, dateformat = "yyyymmdd", types = Dict(:DATE => Date))
        catch e
            e isa ArgumentError || rethrow()
            throw(ArgumentError("cannot read the ECA file of STAID $id with header = $header and skipto = $skipto: $(first(split(e.msg, '\n')))"))
        finally
            url && rm(file; force = true)
        end
        all(in(propertynames(df)), (:DATE, col, quality)) || throw(ArgumentError(
            "the ECA file of STAID $id has columns $(join(names(df), ", ")), not DATE, $var, $quality; check `header` and `skipto`"))
        hasproperty(df, :STAID) || (df.STAID = fill(Int(id), nrow(df)))
        if dates !== nothing
            df = df[dates[1].<=df.DATE.<=dates[2], :]
            nrow(df) > 0 || throw(ArgumentError("ECA file of STAID $id has no data between $(dates[1]) and $(dates[2])"))
        end
        flagged = df[!, quality] .== 9
        scaled = ifelse.(flagged, missing, float.(df[!, col]) .* scale)
        any(flagged) && @warn "STAID $id: $(count(flagged)) missing values of $var"
        out = DataFrame(:DATE => df.DATE, :STAID => df.STAID, col => (any(flagged) ? scaled : Float64.(scaled)))
        if coordinates !== nothing
            out.LAT = fill(coordinates[id].LAT, nrow(out))
            out.LON = fill(coordinates[id].LON, nrow(out))
        end
        return out
    end
    return reduce(vcat, dfs)
end

# `LAT` and `LON` in decimal degrees of the stations `staids`, from an ECA stations file
function _station_coordinates(file, staids)
    st = _read_eca_table(file; normalizenames = true, ignoreemptyrows = true)
    all(in(propertynames(st)), (:STAID, :LAT, :LON)) || throw(ArgumentError(
        "the stations file $file has columns $(join(names(st), ", ")), not STAID, LAT, LON"))
    return Dict(id => begin
        i = findfirst(==(id), st.STAID)
        i === nothing && throw(ArgumentError("STAID $id is not in the stations file $file"))
        (LAT = dms_to_dd(strip(string(st.LAT[i]))), LON = dms_to_dd(strip(string(st.LON[i]))))
    end for id in staids)
end

read_stations(::MeteoFrance, args...; kw...) =
    throw(ArgumentError("read_stations(MeteoFrance(), …) is disabled (data.gouv.fr API changed in 2024)"))
