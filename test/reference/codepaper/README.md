# Codepaper reference fixtures

Golden outputs of the rain model of `HMM_Spatial_codepaper` (`Simulation_study_bootstrap/david_proj`:
spatial HMM of the occurrences, `Uniform` + `EGPD` margins, Gaussian latent field with a Gneiting-Matern
covariance) on small synthetic data. The Stage C packages check against them that their code reproduces
the codepaper's (`docs/design/09-stage-c-plan.md` §4).

## Layout

- `david_proj/`: the snapshot of the codepaper code and its environment. `SNAPSHOT.md` gives the origin
  and the SHA-256 of every file (decision D41).
- `make_codepaper.jl`: the driver, steps S0 to S7 of the plan.
- `fixtures/`: what the driver writes (`-text` in `.gitattributes`, so the bytes survive a checkout).
- `david_proj_d025421/`, `make_codepaper_d025421.jl`, `fixtures_d025421/`: the model files of the codepaper at d025421,
  and the supplementary fixtures of what changed since (below).

## Environment

`david_proj/Project.toml` and the committed `david_proj/Manifest.toml` are the codepaper's, resolved with
Julia 1.13.1:

- SmoothPeriodicStatsModels 4.1.0, Distributions 0.25.134, TruncatedMVN 1.1.0, NonlinearSolve 4.32.0,
  BesselK 0.5.9, SpecialFunctions 2.9.2, Optim 2.3.2, OptimizationOptimJL 0.4.23, Optimization 5.9.1,
  LineSearches 7.8.2;
- legacy SWG 1.4.0 (`dayofyear_Leap` only) at commit `bb4d8bf397798ca89659d5ccb43c5c11616081c8`, through
  `[sources] StochasticWeatherGenerators = {url = "../../../..", rev = "<sha>"}`. The url is this repository,
  relative to `david_proj/`, so the pin works offline in any non-shallow clone that contains `bb4d8bf`;
- `JSON` and `SHA` for the driver.

The environment is not a member of the root workspace, and Dependabot leaves it alone.

On Windows, a Pkg command that rewrites `Project.toml` (`add`, `update`) may write the url with
backslashes. Put back `"../../../.."` and run `Pkg.resolve()` before committing.

## Running

From the repository root, with Julia 1.13.1 (`julia +1.13.1` with juliaup):

```sh
julia +1.13.1 --project=test/reference/codepaper/david_proj -e "using Pkg; Pkg.instantiate()"
julia +1.13.1 --threads=4 --project=test/reference/codepaper/david_proj test/reference/codepaper/make_codepaper.jl
```

`JULIA_PKG_OFFLINE=true` works once the packages are installed. The driver uses no network and draws every
random number from the seeded global RNG, so a second run leaves `fixtures/` unchanged (`git status
test/reference/codepaper` is clean, `checksums.json` identical). It takes about 8 to 9 minutes (the full covariance fit of S3 takes about 5 of them). It warns when the
Julia version differs from the Manifest's.

**Run it with 4 threads, and only 4**: the driver asserts `Threads.nthreads() == 4`.

- `fit_covariance` splits the days into chunks of `cld(N, 4·nthreads())`, so its floating-point sums
  depend on the thread count. With 4 threads that is 16 chunks, which the SWG ports fix (`nchunks = 16`,
  decision D43).
- The spatial HMM (`hmm.json`, `pipeline.json`) draws its quasi-Monte-Carlo points inside `@threads`, from
  task-local random streams that depend on the thread count. Its fit is not reproducible across thread
  counts, and cannot be matched by SPSM 4.2 whatever the thread count (decision D44); the SWG tests
  compare it with tolerances.

## Synthetic data

6 sites (`STAID` 1 to 6) around 47°N 2.3°E, `LAT` and `LON` in `meta.json`, `h[i, j]` the
`great_circle_distance` of `david_proj/ecad_data.jl` in km. 2001-01-01 is the `Y_past` day; the `N = 1460`
data days are 2001-01-02 to 2004-12-31, which includes 2004-02-29. `n2t = dayofyear_Leap.(dates)`, `T = 366`.

The truth (in `meta.json`) is a spatial HMM with `K = 2` regimes, memory 1, trigonometric degree 1 and the SPSM 4
sign convention (state `K` is the reference of the multinomial logit):

- `a = [0.5, 0.5]`; `θᴬ[1, 1, :] = [1.5, 0.3, 0]`, `θᴬ[2, 1, :] = [-1.5, 0.3, 0]`;
- `θᴮ[k, s, h, :] = [logit(q[k, h]) + 0.1(s - 3.5), 0.3, 0]` with `q = [0.55 0.75; 0.12 0.30]`;
- `θᴿ = [log(150) 0.2 0; log(60) 0 0]` (km), `QMC_m = 30`;
- margins of degree 2: `p = [logit(0.35), 0.2, 0, 0, 0]`, `κ = [log(1.2), 0, 0, 0, 0]`,
  `σ = [log(3 + 2(2 - k)), 0.3, 0, 0, 0]`, `ξ = [logit(0.15), 0, 0, 0, 0]`, `a = 0.1`, `b = 1.0`;
- latent covariance `GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6)` (`σ², c, a, α, β, δ, ν`), lag 10.

Amounts are rounded to 0.1 mm, so every wet amount is at least 0.1.

## Fixtures

Arrays are `{"size": [...], "data": [...]}`, column-major, `null` for NaN. The `call` and `layout` keys of each
file say what was run and how it is laid out.

| File | Step | Holds |
|---|---|---|
| `data.csv` | S0 | `DATE, STAID, RR, LAT, LON, z`; the first date is the `Y_past` day (`RR` is 1.0 or 0.0, `z` is 0) |
| `meta.json` | S0 | truth, sites and distances, settings, seeds, package versions, SHA-256 of the snapshot files, Julia version, thread count |
| `margins.json` | S1 | `fit_margins_K` given the true regimes: pooled `(p, κ, σ, ξ)` (1 × D × 5) and per-regime coefficients (K × D × 5); laws at cells (k,s,t) ∈ {(1,1,1), (2,3,60), (1,6,366)}: cdf, quantile, EGPD-tail logpdf |
| `egpd_cell.json` | S1b | one EGPD fit (cell k = 1, s = 1, `maxiters = 10_000`): excesses, start, `u`, objective (and its two terms), iteration count, retcode |
| `latent.json` | S2 | `R_latent` (seed 7 jitter), `X_jit` and `X_raw` (latent field rebuilt with the S1 laws and the true `pdry`) |
| `covariance.json` | S3 | `pairwise_loglikelihood` at four parameter points, pair counts, `fit_covariance` on days 1:365 and on all days; whether the active-pair `gaussian_field.jl` equals 1f782e0's bitwise |
| `sampler.json` | S4 | `simulate_latent_field` and `rain_amounts` on three windows (seeds 11, 12, 13), with the all-dry and all-wet days |
| `pdry.json` | S5 | the true `pdry` (D × N) and the evaluated `B` of the true HMM (K × T × D × 2) |
| `hmm.json` | S6 | start from the slices, independent fit, spatial start, spatial EM (coefficients, `logtots`, `best_iteration`), Viterbi path (seeds 3, 5, 9); and, as a supplement, the same spatial EM with `tdist = 0.6` (`spatial_tdist06`, `viterbi_tdist06`) |
| `pipeline.json` | S7 | margins given the Viterbi path (all days), `pdry_hat`, jittered amounts, `X_hat` and the covariance fit on days 1:365 |
| `checksums.json` | | SHA-256 of every other fixture |

`david_proj/fit_real_data.jl` is not run: it activates its own project and hard-codes `K = 4`. The driver
holds verbatim copies of `dry_probability`, `fit_occurrences`, `fit_margins` and `fit_latent_covariance`
(`fit_real_data.jl:58-62, 69-82, 89-97, 104-108`) with `K`, `R0` and the budgets as arguments; the only changes
are marked `SWG`.

## What to know when comparing against it

- **The spatial range is not fitted in `spatial`.** The range M-step uses the pairs of sites closer than
  `tdist × max(h)`. With `tdist = 0.3` that is 41.9 km, and the closest two sites are 56.3 km apart: no pair is
  left (only the diagonal), so `R` stays exactly at its start `log(100)` in the independent-then-spatial fit of the
  plan. `hmm.json` therefore also holds `spatial_tdist06` (`tdist = 0.6`, 9 pairs, same start and seed), where
  `R` moves to about 142 km and 68 km (truth 150 and 60).
- **The covariance fits end on their bounds**: `c = 200` (the lower bound, the truth 100 is below it), `β` about
  1e-13 and `δ = 10` (the upper bound), with only 9 pairs at lag 0 and 24 pairs at lags 1 to 10 within
  `2 max(h)/3 = 93 km`. A relative tolerance on `β` is meaningless: compare with an absolute one.
- **The EGPD fits are not converged to a regular optimum.** The pooled fits (1000 iterations) are tame, but the
  per-regime fits (2000 iterations, cells of a few hundred excesses for 15 coefficients) leave `ξ` coefficients as
  large as 92 in absolute value, in a flat region of the likelihood: only an identical Nelder-Mead path reproduces
  them. `egpd_cell.json` converges (`Success`, 6689 iterations).
- **The spatial EM has not converged after 20 iterations** (`best_iteration` 19), and the Viterbi path agrees with
  the true regimes on about 79 % of the days (`agreement_with_truth`).
- The active-pair `gaussian_field.jl` and the committed one of 1f782e0 agree bitwise on `pairwise_loglikelihood` and
  on the short `fit_covariance` (`bit_identical_to_1f782e0` in `covariance.json`).

## Supplementary fixtures of d025421

The codepaper changed after the snapshot of `david_proj/` (see `david_proj_d025421/SNAPSHOT.md`). `fixtures/` stays as
it is; the parts that changed are checked against `fixtures_d025421/`, which `make_codepaper_d025421.jl` writes from the
d025421 files on the data and intermediate arrays of `fixtures/`:

```sh
julia --threads=4 --project=test/reference/codepaper/david_proj test/reference/codepaper/make_codepaper_d025421.jl
```

It runs in the environment of `david_proj/`, with 4 threads, in about a minute.

| File | Holds |
|---|---|
| `margins.json` | `fit_margins` of `fit_real_data.jl` given the true regimes (pooled fit with 5000 iterations, each regime with 10 000 from it, the probability of the body by Newton's method), without shrinkage (`none`) and with `shrinkage = 1`, `ξ_shrinkage = 10` (`tame`); laws at the cells of `margins.json` |
| `covariance.json` | `pairwise_loglikelihood` at the four points of `fixtures/covariance.json` (bit-identical to them), and `fit_covariance` (`LBFGS(linesearch = BackTracking())`, `reltol = 1e-12`) on days 1:365 of `X_jit` and on `X_hat` of `fixtures/pipeline.json` |
| `gibbs.json` | `simulate_latent_field_gibbs` on the windows of `sampler.json` (seeds 21, 22, 23; lag 10 or 5; 3 or 1 sweeps), the forward draw that starts the sweeps, and the amounts |
| `meta.json` | Julia version, thread count, package versions, SHA-256 of the d025421 files and of the inputs read from `fixtures/` |
| `checksums.json` | SHA-256 of every other fixture |

With the backtracking line search, both covariance fits end at the optimum of `fixtures/` (the same likelihood to
1e-12); `a`, flat there, differs in its fifth digit.
