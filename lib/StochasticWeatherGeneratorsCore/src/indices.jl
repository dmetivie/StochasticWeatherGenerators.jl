# Climate indices on vectors and Tables.jl tables.

function _nomissing(y, f)
    any(ismissing, y) && throw(ArgumentError("`$f` got missing values; impute or drop them first"))
    return nothing
end

# run-length encoding: values and lengths of the runs of equal consecutive values
function _rle(y)
    vals = eltype(y)[]
    lens = Int[]
    for x in y
        if !isempty(vals) && x == vals[end]
            lens[end] += 1
        else
            push!(vals, x)
            push!(lens, 1)
        end
    end
    return vals, lens
end

"""
    longest_spell(y; value = 0)

Return the length of the longest run of consecutive values equal to `value` in `y` (0 if there is none).
"""
function longest_spell(y::AbstractArray; value = 0)
    _nomissing(y, :longest_spell)
    best = cur = 0
    for x in y
        cur = x == value ? cur + 1 : 0
        best = max(best, cur)
    end
    return best
end

"""
    pmf_spell(y, value)

Return the lengths of the runs of consecutive values equal to `value` in `y`, in order.
"""
function pmf_spell(y::AbstractVector, value)
    _nomissing(y, :pmf_spell)
    vals, lens = _rle(y)
    return lens[vals .== value]
end

function _max_rollmean(x, nb, g)
    _nomissing(x, :VCX3)
    length(x) < nb && throw(ArgumentError("group $g has $(length(x)) values, fewer than nb = $nb"))
    return maximum(mean(view(x, i:i+nb-1)) for i in 1:length(x)-nb+1)
end

"""
    VCX3(y, idxs; nb = 3)
    VCX3(table; y_col = <first non-date, non-station column>, nb = 3)

Return, for each group of indices in `idxs`, the maximum of the `nb`-day rolling mean of `y`.

For a table of one station the groups are the years of its date column.
"""
function VCX3(y::AbstractVector, idxs; nb::Integer = 3)
    nb >= 1 || throw(ArgumentError("`nb` must be positive, got $nb"))
    return [_max_rollmean(view(y, idx), nb, g) for (g, idx) in enumerate(idxs)]
end
VCX3(y::AbstractVector, idxs, nb::Integer) = VCX3(y, idxs; nb)

function VCX3(table; y_col = nothing, nb::Integer = 3)
    d, y = _date_and_values(table, y_col, :VCX3)
    _check_one_station(table)
    yrs = Dates.year.(d)
    groups = Dict{Int,Vector{Int}}()
    order = Int[]
    for (i, yr) in enumerate(yrs)
        haskey(groups, yr) || push!(order, yr)
        push!(get!(groups, yr, Int[]), i)
    end
    return VCX3(y, [groups[yr] for yr in order]; nb)
end

_isstationcol(n) = _upper(n) in STATION_NAMES

function _check_one_station(table)
    cols = Tables.columns(table)
    for n in Tables.columnnames(cols)
        _isstationcol(n) || continue
        k = length(unique(Tables.getcolumn(cols, n)))
        k > 1 && throw(ArgumentError("the table holds $k stations (column $n); call `VCX3` on the rows of each station"))
    end
    return nothing
end

function _date_and_values(table, y_col, f)
    Tables.istable(table) || throw(ArgumentError("`$f` takes a vector and groups, or a Tables.jl table"))
    cols = Tables.columns(table)
    names = collect(Symbol, Tables.columnnames(cols))
    isdate = [nonmissingtype(eltype(Tables.getcolumn(cols, n))) <: Dates.AbstractTime for n in names]
    count(isdate) == 0 && throw(ArgumentError("the table has no date column"))
    count(isdate) > 1 && @warn "More than one date column; the first one, $(names[findfirst(isdate)]), is used."
    d = Tables.getcolumn(cols, names[findfirst(isdate)])
    if y_col === nothing
        i = findfirst(j -> !isdate[j] && !_isstationcol(names[j]), eachindex(names))
        i === nothing && throw(ArgumentError("the table has no value column"))
        y = Tables.getcolumn(cols, names[i])
    else
        y = y_col isa Integer ? Tables.getcolumn(cols, Int(y_col)) : Tables.getcolumn(cols, Symbol(y_col))
    end
    return d, y
end

"""
    monthly_agg(y::AbstractArray, idxs, aggfunc = sum)
    monthly_agg(table, y_col, aggfunc = sum; matrixform = true)

Aggregate `y` with `aggfunc` over each group of indices of `idxs`, keeping the shape of `idxs`.

For a table, return the years × 12 matrix of monthly aggregates of column `y_col`, with `missing` for months
absent from the table; `matrixform = false` returns the 12 monthly vectors instead.
"""
monthly_agg(y::AbstractArray, idxs, aggfunc = sum) = [aggfunc(y[idx]) for idx in idxs]

function monthly_agg(table, y_col, aggfunc = sum; matrixform::Bool = true)
    d, y = _date_and_values(table, y_col, :monthly_agg)
    groups = Dict{Tuple{Int,Int},Vector{Int}}()
    for (i, t) in enumerate(d)
        push!(get!(groups, (Dates.year(t), Dates.month(t)), Int[]), i)
    end
    agg = Dict(k => aggfunc(y[idx]) for (k, idx) in groups)
    yrs = extrema(first, keys(groups))
    M = [get(agg, (yr, m), missing) for yr in yrs[1]:yrs[2], m in 1:12]
    return matrixform ? M : [collect(skipmissing(c)) for c in eachcol(M)]
end
