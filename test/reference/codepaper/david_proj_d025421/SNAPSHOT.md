# Snapshot of `david_proj` at d025421 (HMM_Spatial_codepaper)

The four model files of `HMM_Spatial_codepaper/Simulation_study_bootstrap/david_proj` (CP) at commit
`d0254217cf45581d42b7ddb99477cf82096e0705` (2026-12-06), taken with
`git show d025421:Simulation_study_bootstrap/david_proj/<file>`. CP's `HEAD` at copy time was `82a5c1b`, whose model
files are the same as d025421's.

These files are the version that the SWG mirrors follow (their headers cite `d025421` and the SHA-256 prefix).
`../make_codepaper_d025421.jl` runs them in the environment of `../david_proj/` (SmoothPeriodicStatsModels 4.1.0), which
has every package they need, and re-hashes them into `../fixtures_d025421/meta.json`.

## What changed since the snapshot of `../david_proj/`

- `rain_margins.jl`: the probability of the body is fitted by maximum likelihood (Newton's method) instead of least
  squares of the logits; `fit_small_rain_probability`, `fit_egpd` and `fit_rain_margins` can shrink each fit toward a
  `reference` (`shrinkage`, `ξ_shrinkage`).
- `gaussian_field.jl`: `simulate_latent_field_gibbs`; the bivariate normal cdf of the pairwise likelihood is computed
  from constants per pair (same values, bit for bit); `fit_covariance` uses `LBFGS(linesearch = BackTracking())` and
  `reltol = 1e-12`.
- `fit_real_data.jl`: `STARTS = 5` random starts of the HMM with independent sites; the margins start from the pooled
  fit and are shrunk toward it (`SHRINKAGE = SHRINKAGE_ξ = 0` by default).
- `ecad_data.jl`: `observed_occurrences`.

## SHA-256

| File | SHA-256 (LF, as in the commit) |
|---|---|
| `rain_margins.jl` | `53cd997f093574bf62aaf3de390793178d232d0c7ecdbeb976a6a511f5722b9b` |
| `gaussian_field.jl` | `73f318f45b95a96de33edf372080b2e4255ab69552c2b13f063f2c1bb301d6e5` |
| `fit_real_data.jl` | `5f55b180ed7469ebd4ea6c4204e9551ea653f33c406f31b8ac53e02ae5fafd0c` |
| `ecad_data.jl` | `b225c660c924f80a02642e5868310aac5714c8bfc8aa93ba405963526bd8a9d0` |

The files are marked `-text` in `../.gitattributes`, so their bytes survive a checkout with `core.autocrlf = true`.
