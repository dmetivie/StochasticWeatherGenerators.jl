# The weather-type labels of the data days, their period indices on the 366-day calendar, and their checks.

"""
    Labels

The weather-type label `z[n]` (1 to `K`) and the period index `n2t[n]` (1 to 366) of each data date `dates[n]`.
"""
struct Labels
    dates::Vector{Date}
    z::Vector{Int}
    n2t::Vector{Int}
    K::Int
end

"""
    labels(model::MSTWeatherGen, data::WeatherData) -> Labels
    labels(regimes, dates; smooth = String[]) -> Labels

Return the labels of the data dates, read from the regimes path (`nothing` for one label) and checked: every date has
a label, every label 1 to K occurs, and every label occurs in every month when `smooth` names parts with a smooth
season.
"""
function labels(model::MSTWeatherGen, data::SWGC.WeatherData)
    cal = SWGC.calendar(data)
    cal isa SWGC.Leap366 || throw(ArgumentError(
        "MSTWeatherGen labels dates on the Leap366() calendar, but the data uses $cal; build the data with " *
        "`calendar = Leap366()`"))
    return labels(model.regimes, SWGC.dates(data); smooth = smooth_parts(model))
end

function labels(path, dates::AbstractVector; smooth = String[])
    isempty(dates) && throw(ArgumentError("there are no data dates to label"))
    dts = Date[Date(d) for d in dates]
    p = _label_path(path)
    z = p === nothing ? ones(Int, length(dts)) : _path_labels(p, dts)
    lab = Labels(dts, z, Int[SWGC.period_index(SWGC.Leap366(), d) for d in dts], maximum(z))
    absent = setdiff(1:lab.K, z)
    isempty(absent) || throw(ArgumentError(
        "the labels must be 1 to K = $(lab.K) on the data dates, but $(join(absent, ", ")) never occur there; relabel " *
        "the path, or fit on dates where every label occurs"))
    isempty(smooth) || _check_months(lab, smooth)
    return lab
end

# the label of each date, from a path that must cover them all
function _path_labels(p::LabelPath, dts::Vector{Date})
    z = Vector{Int}(undef, length(dts))
    missed = Date[]
    for (n, d) in enumerate(dts)
        i = searchsortedfirst(p.dates, d)
        if i <= length(p.dates) && p.dates[i] == d
            z[n] = p.z[i]
        else
            push!(missed, d)
        end
    end
    isempty(missed) || throw(ArgumentError(
        "the regimes path has no label for $(length(missed)) data day$(length(missed) == 1 ? "" : "s"): " *
        "$(_dates_list(missed)); give a label to every data day, or fit on the dates of the path with `window`"))
    return z
end

# every label in every calendar month
function _check_months(lab::Labels, smooth)
    seen = falses(lab.K, 12)
    for (d, k) in zip(lab.dates, lab.z)
        seen[k, month(d)] = true
    end
    all(seen) && return nothing
    gaps = String[]
    for k in 1:lab.K
        ms = findall(!, view(seen, k, :))
        isempty(ms) && continue
        push!(gaps, length(ms) == 1 ? "label $k in month $(only(ms))" : "label $k in months $(join(ms, ", "))")
    end
    throw(ArgumentError(
        "with a smooth season ($(join(smooth, "; "))), every label must occur in every month, but there is no day of " *
        "$(join(gaps, "; ")); use an indicator season (Seasons(…) or Monthly()) or 0 for these parts, or a path whose " *
        "labels occur all year"))
end
