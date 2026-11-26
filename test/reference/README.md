# Legacy reference fixtures

Golden outputs of legacy StochasticWeatherGenerators (SWG) 1.4.0 with SmoothPeriodicStatsModels
(SPSM) 4.1.0, on small synthetic data. The 2.0 packages check against them that their defaults
reproduce the legacy model (`docs/design/00-plan.md` §7, items 7 and 8).

## Environment

`Project.toml` and the committed `Manifest.toml` pin:

- legacy SWG at commit `bb4d8bf397798ca89659d5ccb43c5c11616081c8` (tree
  `a79270e7f3c95171a788ae32b52d2813fd2a261e`), through
  `[sources] StochasticWeatherGenerators = {url = "../..", rev = "<sha>"}`. The url is this
  repository itself, relative to this folder, so the pin works offline in any non-shallow clone
  that contains `bb4d8bf` (branches `evolution` and `master` do).
- SPSM 4.1.0 and every other package from the General registry, as resolved with Julia 1.13.1.

This environment is not a member of the root workspace, and Dependabot leaves it alone.

On Windows, a Pkg command that rewrites `Project.toml` (`add`, `update`) writes the url as
`"..\\.."`. Put back `"../.."` and run `Pkg.resolve()` before committing, so that the
`project_hash` of the Manifest matches the portable spelling.

## Running

From the repository root:

```sh
julia --project=test/reference -e "using Pkg; Pkg.instantiate()"
julia --project=test/reference test/reference/make_legacy.jl
```

`JULIA_PKG_OFFLINE=true` works once the packages are installed. The script uses no network and
draws every random number from a seeded `StableRNG`, so a second run leaves `fixtures/`
unchanged (`git status test/reference` is clean, `checksums.json` identical). It takes about
2 to 4 minutes. Another Julia version or Manifest may change the optimizer fits in the last digits;
the script warns when the Julia version differs from the Manifest's.

`fixtures/` is marked `-text` in `.gitattributes`, so the files keep their bytes on checkout and
match `checksums.json`.

## Synthetic data

3 sites (`STAID` 1, 2, 3), 2001-01-01 to 2006-12-31 (2 191 days, including 2004-02-29),
`t = dayofyear_Leap(date)`, `T = 366`, `ω = 2π/366`. The generator parameters are in
`meta.json` (`generator`), the formulas in `make_legacy.jl` (`synthetic_data`):

- regimes `z`, `K = 2`: a two-state Markov chain with seasonal persistence, starting in regime 2
  (regime 1 is wet and cool, regime 2 dry);
- `RO`: Bernoulli, `logistic(state + site + 0.8·(previous day wet) + 0.5 cos(ω(t - 30)))`, dry
  before the first day;
- `RR` on wet days: a two-exponential mixture with seasonal weight and scales, Gaussian copula
  across sites (correlation 0.6 in regime 1, 0.3 in regime 2), rounded to 0.1 mm, at least 0.1;
- `TX`: seasonal mean by site and regime plus an AR(1) anomaly (0.7) with correlated innovations
  (0.8, 0.7), rounded to 0.1 °C;
- `TN = TX - ΔT`, `ΔT` a Gamma quantile at `Φ(ρ_k ε_TX + √(1-ρ_k²) η)`, at least 0.1, so
  `TN < TX`;
- `QQ`: clear-sky seasonal curve × regime factor × `exp(AR(1))`; `ETPP`: seasonal curve ×
  regime factor × `exp(0.8 · QQ anomaly + 0.1 η)`; both positive.

The script asserts no missing value, `TN < TX`, `RR > 0` exactly on wet days, `QQ, ETPP > 0`.

## Fits (`LBFGS()`, degree 1, memory 1, `K = 2`, `T = 366`, on the true regimes)

| File | Legacy call | Content |
|---|---|---|
| `data.csv` | | `DATE, STAID, z, RO, RR, TX, TN, QQ, ETPP` |
| `rain_occurrence.json`, `rain_occurrence_curves.csv` | `SmoothPeriodicStatsModels.fit_mle_RO(df, 1, 1, 2, 366; solver)` | `θ[site][k][h][coef]`; `P(wet)` per site, `k`, `h`, `t` |
| `rain_amounts.json`, `rain_amounts_curves.csv` | `fit_mle_RR(df, 1; solver, mix₀ = mix_ini(366))` | mixture coefficients (read from the same `fit_mle` calls, asserted equal to the legacy output), EM convergence; weight of component 1 and both scales per site, `k`, `t` |
| `rain_cov.json` | `cor_RR(dfs, 2)`, `cov_RR(dfs, 2)` | `[k][site][site]` |
| `ar1.json`, `ar1_curves.csv` | `fit_AR1(df, var, 1, 366; solver)` for `TX, QQ, ETPP` | starting point (`_ar1_init` of the extension) and coefficients `[var][site][k][coef]` from the same `fit_mle(SmoothAR1(…))` call, asserted equal; `μ, ρ, σ` per `t`. `var = TX_no_z`: the branch without a `z` column, site 1 |
| `ar1_cov.json` | `cov_ar1(dfs, ar1s, var)` | `[var][k][site][site]` |
| `tn.json`, `tn_curves.csv` | `fit_TN(df, 1, 366; solver)`, `cor_groupbyTXTN(df, 366; solver)` | Gamma `α, θ` coefficients (log links) per site and regime; curves `α(t)`, `θ(t)` and `ρ(t)` of `(TX, ΔT)` |
| `cor_txtn.json` | `cor_groupbyTXTN(df, 366; solver)` | `u[site][k]`, `ρ(t) = ρₜ(t/T, u)` |
| `wgen.json` | `fit_markov_chain(Y, idx_months, p)`, `fit_wgen(StableRNG(201 + p), Y, idx_months, p)`, `p = 1, 4` | P(wet) given the `p` previous days per site, month, state; whether each state was observed; `Ω` per month; the warnings of `fit_wgen` |
| `hmm_occurrence.json`, `hmm_viterbi.csv` | `fit_mle(SmoothARPeriodicHMM(a0, θᴬ0, θᴮ0, 366), Y, Y_past; n2t, solver, maxiter = 1000, tol = 1e-8, robust = true)`, `viterbi` | start, fitted `a, θᴬ, θᴮ`, loglikelihood per iteration; `ẑ` beside the true `z` |
| `wgen_omega_ref.json`, `checksums_wgen_omega.json` | `make_wgen_omega.jl`: bisection of `cor(simulate_markov_gaussian(StableRNG(9000 + 100m + 10i + j), 200_000, [1 ω; ω 1], tp[[i, j], m]; Y_past = zeros(Int, 2, p)))` minus the observed correlation, `tp = fit_markov_chain(Y, idx_months, p)`, `p = 1, 4` | `Ω[month][site][site]` (not made positive definite), observed `rho`, and whether the objective changes sign on `(-0.999, 0.999)` (`p = 4`, October: pairs (1, 2) and (2, 3) do not, so `Ω` is the bracket end 0.999). A fresh generator per evaluation makes the objective deterministic. Run apart from `make_legacy.jl`, about 8 minutes on 8 threads |

## Samplers, 2007-01-01 to 2008-12-31

The chain of `examples/tuto_add_station_variable.jl`: the occurrence HMM with the fitted
transitions and the `fit_mle_RO` emissions, then `rand_RR`, `TX` by the joint AR(1), `TN` by
`rand_cond`, `QQ` and `ETPP` by the joint AR(1) clipped at 0. One `StableRNG(1000 + i)` drives
member `i`. Start: `z_ini` and `RO` of 2006-12-31, `y₁` = the values of 2006-12-31.

| File | Content |
|---|---|
| `sim_pathwise.csv`, `sim_pathwise.json` | member 1 with its noise: `ϵ` of `TX, QQ, ETPP` (`output_ϵ = true`), `η` of `rand_cond`; the script asserts `rand(ARs, ϵ, n2t, z, Σ; y₁)` and the `ΔT` formula in the JSON give the same numbers bit for bit. WGEN (`p = 4`, January): `U = rand(copy(rng), MvNormal(0, Ω), 31)` and the occurrences `X`, asserted equal to thresholding `U` |
| `sim_seeded.csv` | member 1 (`z, RO, RR, TX, TN, QQ, ETPP`) and `rand(StableRNG(203), wgen_p4, 2007:2008; Y_past)`. Reproducible with this Manifest only (draws inside Distributions and Copulas) |
| `summary.json` | per site and month: wet frequency, P(wet) after a wet day, mean wet-day `RR`, mean `TX, TN, ΔT, QQ, ETPP`, sd of `TX`; per pair of sites: correlations of `RO`, of `RR` on days both wet, of `TX`; regime frequency per month and mean spell length. For the data, and mean and sd over the 300 members |
| `meta.json` | settings, seeds, generator parameters, versions from the Manifest |
| `checksums.json` | sha256 of every other file |

## Legacy behaviour recorded as is

- SWG 1.4.0 exports `fit_mle_RO` without defining it; the DataFrame method lives in the extension
  and extends `SmoothPeriodicStatsModels.fit_mle_RO`, so it is called qualified.
- `cov_ar1` sets the first residual to 0 and keeps it in the covariance.
- `rand_RR` never uses the copula in regime `K` (here regime 2): wet sites are drawn independently.
- `fit_TN` and `cor_groupbyTXTN` return the fits in sorted regime order (`groupby(:z, sort = true)`),
  while `z[1] = 2` here.
- `cor_groupbyTXTN` fits daily correlations computed from 6 years: a day and regime with 2
  observations gives exactly ±1.
- `fit_Ω` is a root find on a Monte Carlo correlation over 2 000 simulated days, so `Ω` depends
  on the seed. The fixture stores the legacy output for one seed; `wgen_omega_ref.json` holds a
  high-precision reference (see the table above).
- `fit_markov_chain` warns about unobserved states (`p = 4` with 6 years) and leaves their
  probabilities at 0.
- With `p = 4`, one root find of `fit_Ω` has no sign change on `(-0.999, 0.999)` ("Fail with
  ρ = 0.187…"), and `Ω` of October is then not positive definite and replaced by its nearest
  correlation matrix. `wgen.json` keeps these warnings in call order.

Every legacy function listed above ran; none had to be skipped.
