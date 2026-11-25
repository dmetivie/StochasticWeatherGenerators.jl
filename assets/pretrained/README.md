# Pretrained regime models

## `france10_K4_d1_m1.json`

The regime HMM of the paper tutorial (`examples/tuto_paper.jl`), as plain arrays: `K = 4`
regimes, trigonometric degree 1, memory 1, fitted on the rain occurrences of **10** ECA&D
stations from 1956-01-01 to 2019-12-31.

| STAID | Station | Short name |
|---|---|---|
| 32 | BOURGES | BOURGES |
| 33 | TOULOUSE-BLAGNAC | TOULOUSE |
| 39 | MARIGNANE | MARIGNANE |
| 203 | LUXEMBOURG AIRPORT | LUXEMBOURG |
| 737 | LILLE-LESQUIN | LILLE |
| 755 | EMBRUN | EMBRUN |
| 758 | BASTIA | BASTIA |
| 793 | PTE DE LA HAGUE | LA HAGUE |
| 11244 | PTE DE CHASSIRON | CHASSIRON |
| 11249 | ORLY | ORLY |

Fields:

- `format = "StochasticWeatherGenerators.pretrained.regime_hmm"`, `format_version = 1`, `name`.
- `model`: `K, T = 366, D = 10, memory = 1, degree = 1`, `calendar = "dayofyear_Leap"`, the
  initial distribution `a`, and the coefficients `theta_A` (`K × (K-1) × 3`) and `theta_B`
  (`K × D × 2 × 3`). Arrays are nested lists, first index outermost. `model.conventions` states
  the parametrization: basis `[1, cos(2πt/T), sin(2πt/T)]`; `A[k, l, t]` is a softmax with
  regime `K` as reference, `A[:, :, t]` the step leaving day `t`; `P(wet) = logistic(X(t)·θᴮ)`
  (SmoothPeriodicStatsModels ≥ 4), memory category `h = 1 + (previous day wet)`.
- `stations`: `STAID`, name, short name, country, `LAT`/`LON` in decimal degrees and as in
  `weather_files/stations.txt`, elevation `HGHT`.
- `regime_path`: the Viterbi path shipped as `assets/tuto_1/z_hat_K_4_d_1_m_1.csv`, one regime
  per day from `first_date` to `last_date`.
- `check`: `A[:, :, t]` and `P(wet)` at `t = 1, 60, 183, 366`, to check a reader.
- `source`: the source files with their git blob ids and last commits, the sha256 of the `.jld`,
  how the sign of `θᴮ` was established, the maximum errors, and the agreement of the shipped path
  with a Viterbi decoding of `weather_files/ECA_blend_rr` by the model.

## Regenerate and check

From the repository root, in the legacy reference environment (`test/reference`):

```sh
julia --project=test/reference test/reference/make_pretrained.jl
julia --project=test/reference test/reference/check_pretrained.jl
```

`make_pretrained.jl` reads `assets/tuto_1/hmm_fit_K_4_d_1_m_1.jld` (keys `hmm`, `Q_param`,
`Y_param`), finds which sign of `Y_param` gives the stored success probabilities (it stops if
neither matches to 1e-12), reads the stations, decodes the ECA rain files with the model, and
writes the JSON. `check_pretrained.jl` rebuilds a SmoothPeriodicStatsModels 4.1
`SmoothARPeriodicHMM` from the JSON and tests that it matches the `.jld` model to 1e-12, and
that malformed files are rejected.
