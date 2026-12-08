# MSTWeatherGen example data

The example data of the R package [MSTWeatherGen](https://github.com/Chair-Geolearning/MSTWeatherGen) (commit `08f525e`,
`data/data.rda` and `data/coordinates.rda`), converted once to CSV for the MSTWeatherGen tutorial of
StochasticWeatherGenerators. The data are an extract of the SAFRAN reanalysis of Météo-France: 108 grid cells of
8 km in the south of France, daily, from 2011-01-01 to 2021-12-31.

| File | Content |
|---|---|
| `safran.csv` | `DATE,STAID,RR,FF,TX`: 4018 days × 108 cells = 433,944 rows; precipitation `RR` (mm/day), wind speed `FF` (m/s), maximum temperature `TX` (°C) |
| `stations.csv` | `STAID,LON,LAT`: the cell ids of the R array and their coordinates (decimal degrees), in the order of the array |
| `weather_types.csv` | `DATE,z`: the weather types of the tutorial, 4 types, one per day |
| `convert_safran.R` | the conversion, base R only: `Rscript convert_safran.R <path to the MSTWeatherGen repository>` |
| `make_weather_types.jl` | the making of `weather_types.csv`: `julia --project=docs -t auto assets/mstweathergen/make_weather_types.jl` |

- The values have one decimal in the R array, so the conversion is exact. There are no missing values.
- `RR` is 0 on 62.8 % of the cell-days, and `TX` is exactly 0.0 °C on 52 cell-days.
- The weather types are the Viterbi path of SWG's rain-occurrence HMM (`Regimes(K = 4, season = 1, starts = 5)`,
  `Occurrence(memory = 0)`, seed 0) fitted to the wet days (`RR > 0`) of the 108 cells. Days per type: 885, 533, 863
  and 1737. Every type occurs in every month.
- The files are read with CSV.jl, `CSV.read("safran.csv", DataFrame)`, or with the standard library
  `DelimitedFiles.readdlm("safran.csv", ',', header = true)`; both give the same values.
- `.gitattributes` marks the files `-text`, so that their bytes, and the checksums below, survive a checkout.

SHA-256:

```text
5e44d528fb2bb053776a7a659518dc3e9dc68bf93529e24bd368299d805d79da  safran.csv
c8ccded6278f555c6dc70903c0f41a0d8b7f9f8beb51605d44f9bcc48fda9d24  stations.csv
a3acc35a15092fdb044beb3d7664b94513afc4a59f61ed81543272fed98765bc  weather_types.csv
```
