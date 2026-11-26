# Datasets shipped with the package, for tutorials and tests.

const EXAMPLE_DATA_NAMES = (:france10_rr,)

"""
    example_data()
    example_data(name::Symbol) -> DataFrame

The names of the example datasets, or the dataset `name`.

`:france10_rr` is the daily rainfall in mm of the 10 ECA&D stations of `pretrained(:france10_K4_d1_m1)`,
from 1955-12-31 to 2019-12-31, with the columns `DATE, STAID, RR, LAT, LON`.
"""
example_data() = collect(EXAMPLE_DATA_NAMES)

function example_data(name::Symbol)
    name in EXAMPLE_DATA_NAMES || throw(ArgumentError(
        "unknown example dataset :$name; available: $(join(repr.(EXAMPLE_DATA_NAMES), ", "))"))
    staids = parse.(Int, pretrained(:france10_K4_d1_m1).stations)
    files = pkgdir(@__MODULE__, "weather_files")
    return read_stations(ECA(), staids, files; var = "RR", dates = (Date(1955, 12, 31), Date(2019, 12, 31)),
        scale = 0.1, stations_file = joinpath(files, "stations.txt"))
end
