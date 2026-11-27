# Plan: the HMM_Spatial_codepaper rain model in SWG 2.x (Stage C)

Path roots used below:
- **SWG** = `c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators` (branch `evolution`).
- **CP** = `c:\Users\metivier\Dropbox\PC (2)\Documents\GitHub\HMM_Spatial_codepaper`.
- **DP** = `CP\Simulation_study_bootstrap\david_proj`.
- **SPSM** = `…\dev\SmoothPeriodicStatsModels` (`evolution`, 4.2.0); **SPSM5** = `…\dev\SmoothPeriodicStatsModels-v5`.

Every type, signature, algorithm and test is fixed here. Agents implement it and do not redesign. Where this plan says "Dn", the reason is in §1.

---

## 0. Ground rules, verified facts, ownership

### 0.1 Repository rules (all agents)
- Local commits on SWG `evolution` only: no push, no registration.
- Stage files by explicit path only. Never use `git add -A`, `git add .`, `git stash` or `git checkout -- <path>`.
- **Never touch, stage or revert `examples/tuto_add_station_variable.jl`.** It holds the author's uncommitted edit.
- Read-only repositories: **CP**, **SPSM** and **SPSM5** are never edited. In CP, use only `git show` and file copies *out of* it.
- Do not edit `lib/StochasticWeatherGeneratorsCore`, `test/reference/make_legacy.jl`, `test/reference/fixtures/**` or `lib/StochasticWeatherGeneratorsWGEN`.
- Run tests with `julia --project=lib/X -t 4 -e "using Pkg; Pkg.test()"`.
- Sibling `[sources]` follow the RegimeHMM layout exactly:
  - `lib/X/Project.toml` lists Core and Blocks by path, and does **not** list SPSM.
  - `lib/X/test/Project.toml` lists SPSM as a dependency with `{path = "../../../../SmoothPeriodicStatsModels"}`, plus every sibling by path.

### 0.2 Facts checked at planning time (they shape the design)
1. **CP state.**
   - `HEAD` is `2be5b2a` (main). It merges `1f782e0`, and its `david_proj` tree is identical to `1f782e0`'s.
   - At `1f782e0`, DP contains only `gaussian_field.jl`, `rain_margins.jl`, `simulation_study.jl`, `Project.toml` and `Manifest.toml`.
   - **`fit_real_data.jl` and `ecad_data.jl` are untracked**: they are in no commit.
   - The working-tree `gaussian_field.jl` differs from `1f782e0`. It adds `_active_pair_indices` (lines 111-126), `_pairwise_loglikelihood_active` (192-212) and the `active_indices` path in `fit_covariance` (257-268).
   - The active-pair version only skips terms that are exactly `0.0`, so its sums are bit-identical to `1f782e0`'s.
   - The snapshot rule is in D41.
2. **DP environment.**
   - Julia 1.13.1, SPSM **4.1.0** (registry), TruncatedMVN 1.1.0, NonlinearSolve 4.32.0, BesselK 0.5.9, SpecialFunctions 2.9.2, Distributions 0.25.134.
   - Optim 2.3.2, OptimizationOptimJL 0.4.23, Optimization 5.9.1, LineSearches 7.8.2. These equal the D38 pins.
   - Legacy SWG 1.4.0 (tree `a79270e7` = SWG `bb4d8bf`), from GitHub `master`.
3. **SmoothDistribution objective.** SPSM `src/fit/distribution.jl:91,117-118` minimises `nll/n + loss/n`. It is the same in SPSM5.
   - DP `fit_egpd` (rain_margins.jl:121-123) minimises `nll + pen` with `fit_loss_optim(…; solver = NelderMead(), adtype = NoAD())`.
   - Optim 2.3.2's Nelder–Mead moves only by comparing objective values, which a positive scale preserves.
   - Its only scale-dependent test is the stop rule `nm_x = sqrt(var(f_simplex)·m/n) ≤ g_abstol` (default 1e-8; `nelder_mead.jl:327`).
   - OptimizationOptimJL passes unknown solve keywords to `Optim.Options` (`g_abstol` is accepted).
4. **Thread dependence in DP.** `_pairwise_loglikelihood_precomputed` (gaussian_field.jl:159-169) splits the days into chunks of `cld(N, 4·nthreads())`. The floating-point sum therefore depends on the thread count.
5. **QMC randomness in the spatial EM.**
   - SPSM 4.1 calls `mvnormcdf` without an rng, inside `@threads`, so it draws from task-local forks.
   - SPSM 4.2 (`src/HHMM_Bernoulli_spatial/likelihoods.jl:16-46`) draws one seed per observation from `rng` and uses `Xoshiro(seed)` for that observation.
   - The two can never draw the same numbers.
6. **TruncatedMVN 1.1.0** has `sample(rng, d, n)`. The one-argument form uses `Random.default_rng()`. The constructor is deterministic (NonlinearSolve).
7. **Bounds in the covariance fit.** In OptimizationOptimJL, lb/ub turn `LBFGS()` into `Fminbox(LBFGS())`, and `maxiters` becomes `outer_iterations`. DP's covariance fit runs this way.
8. **`norm_cdf_2d_vfast`** is internal in SPSM 4.2 and SPSM5 (neither exported nor public). Its content is identical in 4.1.0, 4.2 and v5.
9. **Offline data.**
   - SWG `weather_files/ECA_blend_rr` holds 32 French stations.
   - Each one has 18 627 days in 1973–2023 and **at least one missing day** (Q_RR = 9).
   - 27 stations have ≤ 50 missing days. STAID 755, 757, 758, 11244 and 11245 have more.
10. **Likelihood kind of `RegimeHMM`.** `SWGC.likelihood_kind(::Type{<:RegimeHMM}) = :plugin` is type-based. It ignores its blocks, which needs a fix (WP-R2).

### 0.3 Work packages and the paths each owns

| WP | Owns (create or edit) |
|---|---|
| **WP-H** reference | `test/reference/codepaper/**`; the single line `!test/reference/codepaper/david_proj/Manifest.toml` in the root `.gitignore` |
| **WP-B** Blocks 1.1.0 | `lib/StochasticWeatherGeneratorsBlocks/**` (existing tests included, where §3.2 says so) |
| **WP-R2** | `lib/StochasticWeatherGeneratorsRegimeHMM/src/StochasticWeatherGeneratorsRegimeHMM.jl`, its `test/preset.jl`, its `CHANGELOG.md` |
| **WP-S** SpaceTime 0.1.0 | `lib/StochasticWeatherGeneratorsSpaceTime/**` (new) |
| **WP-U** umbrella / CI | root `Project.toml`, `src/StochasticWeatherGenerators.jl`, `test/Project.toml`, `test/runtests.jl` (append one testset), `docs/Project.toml` (deps and `[sources]` only), `.github/workflows/CI.yml`, `.github/workflows/TagBot.yml`, root `CHANGELOG.md` |
| **WP-T** tutorial | `examples/v2/tuto_paper_rain_field.jl` (new) |

### 0.4 Identifiers and pins
- SpaceTime UUID: **`4d62a1f8-ad29-404f-b528-67ced96004ba`**. Before first use, check with `Pkg.Registry` that General does not already have it.
- Versions:
  - Blocks 1.0.0 → **1.1.0** (new `[1.1.0] - Unreleased` CHANGELOG section);
  - SpaceTime **0.1.0**;
  - RegimeHMM 1.0.0 → 1.0.1;
  - umbrella stays 2.0.0, which is unreleased.
- SpaceTime test-env pins, the versions of DP's Manifest, for pathwise equality:

  ```toml
  TruncatedMVN = "=1.1.0"
  NonlinearSolve = "=4.32.0"
  BesselK = "=0.5.9"
  SpecialFunctions = "=2.9.2"
  ```

  Plus the D38 pins: `Optim = "~2.3.2"`, `OptimizationOptimJL = "~0.4.23"`, `Optimization = "~5.9.1"`, `LineSearches = "~7.8.2"`.
  - If the resolve fails, relax to `~` minor and record it in the CHANGELOG. The pathwise tests then report rather than assert (§4.3).

---

## 1. Decisions not fixed by the request

| # | Decision | Reason |
|---|---|---|
| **D39** | **Where each piece lives.**<br>**Blocks** (light; Distributions and SPSM only, plus `ADTypes`):<br>• the types `EGPD`, `SplicedDistribution`;<br>• the specs `Spliced`, `Seasonal`, `SeasonalProbability`;<br>• the estimators `LogitLeastSquares`, `MaximumLikelihood`;<br>• the `CurveTarget` loss;<br>• the `Spatial` emission and the learned spatial EM;<br>• `dry_probability`/`:pdry`, the amount-dependence protocol, `pit(…; ties)`;<br>• persistence of spatial HMMs.<br>**SpaceTime**: `GneitingMatern`, `ConditionalField`, `PairwiseCensored`, the truncated-MVN sampler, a port of `norm_cdf_2d_vfast`.<br>**No SPSM change.** | Heavy dependencies (TruncatedMVN → NonlinearSolve, BesselK) stay out of Blocks. Every SPSM need is met by public SPSM 4.2/5 names: `SmoothDistribution`, `seasonal_family`, `TimeVaryingFamily`, `ParamSpec`, `distributions`, `PeriodicDesign`, `column`, `design_matrix`, `SmoothARPeriodicHMMSpatial`, `fit(SeasonalFit,…; rng)`. |
| **D40** | **Nelder–Mead scale: tolerance mapping, not an SPSM option.**<br>`Seasonal(...; tolerance_scale = :sum)` (default) passes `g_abstol = get(solve_kwargs, :g_abstol, 1e-8) / n` (and `abstol / n` when given) to SPSM. Here `n` is the number of observations of that fit. `:mean` passes `solve_kwargs` unchanged. | The NM iterates depend only on comparisons, so `f/n` produces the same path as `f`. The stop rule divides by `n` exactly. Expected result: identical iteration count and bit-identical coefficients, except for rare floating-point ties. Verified by `egpd_cell.json` (§4). |
| **D41** | **Snapshot of DP for the reference.**<br>• `rain_margins.jl`, `Project.toml`, `Manifest.toml` and `gaussian_field.jl` come from `git show 1f782e0:…`; the last is saved as `gaussian_field_1f782e0.jl`.<br>• The working-tree `gaussian_field.jl` is saved as `gaussian_field.jl` (the version SWG mirrors).<br>• `fit_real_data.jl` and `ecad_data.jl` are byte copies of the untracked files.<br>• `SNAPSHOT.md` records the SHA-256 of every file, `HEAD`, `git status --short` and the copy time.<br>• SWG mirror headers cite `HMM_Spatial_codepaper 1f782e0 + working tree, snapshot <sha256 prefix>`. | The request asks for `git show 1f782e0`, but two of the files exist in no commit, and the perf-improved `gaussian_field.jl` is not committed either. |
| **D42** | **Distances.**<br>• Default: `SWGC.distances(data)`, i.e. Haversine with R = 6371 and no rounding. That is DP's `great_circle_distance` formula up to ulps.<br>• `Spatial(distances = M)` and `ConditionalField(distances = M)` accept a D×D matrix in `stations(data)` order. The equivalence tests use it. | DP computes `Δφ = deg2rad(lat₂ - lat₁)`, Core computes `deg2rad(lat₂) - deg2rad(lat₁)`: they differ by ulps. |
| **D43** | **Fixed chunking of the pairwise loglikelihood.** `nchunks = 16` replaces `4·nthreads()` (SWG deviation, marked `# SWG:`). | Output is independent of the thread count (Core guarantee). At 16 chunks it is bit-identical to DP run with `--threads=4`, which is how the reference runs. |
| **D44** | **QMC and random starts cannot match DP.** Equivalence of the spatial EM uses tolerances and a wiring test (§4.3). The SliceEM start is *injected*, never re-drawn. | Fact 5; DP draws its start with the global RNG. |
| **D45** | **`Spatial` emission.**<br>• It is a field `emission` of `Regimes`: `nothing` means independent Bernoulli.<br>• Pipeline (DP fit_real_data.jl:69-82): independent HMM fitted as today (`init`, `em`), then the spatial start `a = fill(1/K, K)`, the independent A and B coefficients, `θᴿ[k,1] = log(R0)` and 0 elsewhere, R of degree `something(season, Regimes.season)`, then the spatial EM with `robust = false`.<br>• A `SmoothARPeriodicHMMSpatial` passed as `init` skips the independent stage.<br>• A range of K raises `not_available`.<br>• `order_by = :wetness` also relabels spatial HMMs, R rows included.<br>• Viterbi uses the stream `"regimes/viterbi"`. | Reproduces `fit_occurrences`, whose spatial `fit_mle` call passes no `robust`. A range would select K by BIC on a QMC-noisy likelihood. |
| **D46** | **Rain slots.**<br>• `amount ∈ {nothing, Mixture, Spliced}`.<br>• `copula ∈ {nothing, MultisiteGaussian(PairwiseRank), any x with amount_dependence(x) == true}`.<br>• `ConditionalField` requires an amount.<br>• `ties = :jitter` requires `Spliced`.<br>• A `Seasonal` used directly as an amount raises `not_available` in 1.1. | The 2×2 grid times two margins, with nothing more. |
| **D47** | **`:pdry` is implemented.** Rain computes `pdry[s,n] = 1 - P[z[n], s, h(s,n), t(n)]`, with `h` from the occurrence lags, in fit (observed Y with Y_past) and in simulation (simulated O). It is stored in `out.derived[:pdry]` when `needs_pdry(copula)`. As a cross-block input, `v => :pdry` stays `not_available`. | DP fit_real_data.jl:58-62 (memory 1) generalised to any memory, monthly tables and spatial or independent occurrence. Rain owns both parts, so nothing crosses blocks. |
| **D48** | **Clamps.**<br>• Latent rebuild: the PIT is clamped to `[1e-6, 1-1e-6]` (`ConditionalField(clamp = 1e-6)`), as in DP.<br>• Fit: thresholds are clamped to ±6, as in DP.<br>• Simulator: a site with `upper ≤ lower` (only possible when pdry ∈ {0,1} disagrees with Y) has its threshold clamped to ±6 (`# SWG:`); DP throws here. | Edge cases (§4.4). |
| **D49** | The amount quantile clamps `u` to `[nextfloat(0), prevfloat(1)]` (the existing `_quantile`, D34). | DP returns `Inf` when `Φ(X)` rounds to 1. Listed as an allowed difference. |
| **D50** | **Margin fits.**<br>• One `SmoothDistribution` (K = 1) per (regime, station), as in DP.<br>• Pooled start per station when `pooled_maxiters` is set.<br>• A cell with < 2 wet amounts copies the station's pooled fit, with `@warn` (D10).<br>• Cells run under `Threads.@threads`; the results are deterministic. | Mirrors `fit_margins`/`fit_rain_margins`. The bound κ weights are per cell. |
| **D51** | **Per-part solvers.**<br>• `Seasonal`, `Spatial` and `PairwiseCensored` have `solver = nothing`, which means the fit-level solver.<br>• `Seasonal(EGPD)` requires an explicit derivative-free `solver`. Its default `adtype` is `NoAutoDiff()`.<br>• Solvers and adtypes are saved as an `Unsaved("NelderMead()")` placeholder. Simulation works after loading; refitting throws until the solver is passed again. | DP uses three solvers: BackTracking-LBFGS for the HMM, NM for the margins, default LBFGS for the covariance. Solver objects are not plain data. |
| **D52** | **Likelihood kinds.**<br>• Rain with a fitted `ConditionalField` has kind `:composite`.<br>• `Regimes(emission = Spatial())` has kind `:mc_noisy`.<br>• The block log-likelihood covers the margins only (D24).<br>• Blocks' `aic`/`aicc`/`bic`/`bic_by` throw when any block is `:composite`. | `KIND_ORDER` ranks `:mc_noisy` weaker than `:composite`, which would otherwise hide the refusal. |
| **D53** | **SpaceTime is not an umbrella dependency in 2.0.** Users write `using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime`. The umbrella re-exports only the light Blocks names and `Uniform`. | Keeps 00-plan's "NonlinearSolve leaves SWG" promise and the load time of `using StochasticWeatherGenerators`. One line changes it later. |
| **D54** | **Tutorial data.**<br>• The offline ECA files, 1973-01-01 … 2023-12-31, stations with ≤ 50 missing days (27).<br>• Missing RR is set to 0.0, with the counts printed. This departs from DP, which drops any station with a gap.<br>• `FAST` mode uses `example_data(:france10_rr)` for 1990–2019. | Fact 9; 2.0 needs complete data. |

---

## 2. User-facing API

```julia
using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime, Dates
using OptimizationOptimJL: LBFGS, NelderMead
using LineSearches: BackTracking

# margins: uniform on [0.1, 1] w.p. p(t), then 1 + EGPD; p by logit least squares (DP), EGPD by Nelder–Mead + κ penalty
margins = Spliced(Uniform(0.1, 1.0),
    Seasonal(EGPD; season = 2, init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(),
             maxiters = 10_000, pooled_maxiters = 5_000,
             additional_loss = CurveTarget(:κ; target = 1.0, scale = 0.1));
    at = 1.0, weight = SeasonalProbability(season = 2, estimator = LogitLeastSquares()))

# intensity dependence: Gneiting–Matérn latent field conditioned on the occurrence through p^dry
field = ConditionalField(GneitingMatern; lag = 10, ties = :jitter, resolution = 0.1,
    estimator = PairwiseCensored(maxdist = 2//3, maxlag = 10, solver = LBFGS(), maxiters = 100,
        start = [280.0, 2/3, 1.0, 0.5, 0.1, 0.5], lower = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1],
        upper = [1000.0, 10.0, 1.0, 1.0, 10.0, 10.0]))

ind, spa = Regimes(K = 4), Regimes(K = 4, emission = Spatial(R0 = 500, QMC_m = 30, tdist = 0.3, maxiter = 20, maxiters_R = 100))
g11 = RegimeHMM(regimes = ind, RR = Rain())                                   # today (default margins)
g12 = RegimeHMM(regimes = ind, RR = Rain(amount = margins, copula = field))  # independent occurrence + field
g21 = RegimeHMM(regimes = spa, RR = Rain(amount = margins))                  # spatial occurrence + Gaussian copula
g22 = RegimeHMM(regimes = spa, RR = Rain(amount = margins, copula = field))  # the paper model
swg = fit(obs, g22; solver = LBFGS(linesearch = BackTracking()), seed = 0)
sims = simulate(swg, 1973:2023; nsim = 10, seed = 1)
```

- `Regimes(hmm_spatial, path; stations)` (frozen or external) works with every amount and copula.
- `Rain(amount = Mixture(Exponential, 2), copula = field)` also works, with `ties = :none` (D46).

**`show` output.** It prints runnable code, keywords that differ from the defaults only. `Spatial()` equals the DP settings and `PairwiseCensored()` the DP constants.

```julia
julia> Regimes(K = 4, emission = Spatial())
Regimes(emission = Spatial())
julia> margins
Spliced(Uniform(0.1, 1.0), Seasonal(EGPD; season = 2, init = (κ = 1.0, σ = 5.0, ξ = 0.8), solver = NelderMead(), maxiters = 10000, pooled_maxiters = 5000, additional_loss = CurveTarget(:κ)); at = 1.0, weight = SeasonalProbability(season = 2))
julia> field
ConditionalField(GneitingMatern; ties = :jitter, estimator = PairwiseCensored(solver = LBFGS()))
julia> swg[:RR].copula.structure
GneitingMatern(1.0, 305.24, 0.6097, 0.99942, 0.75586, 0.59284, 0.44823)
```

- A solver prints as `Name()` when `repr(s) == repr(Base.typename(typeof(s)).wrapper())`. Otherwise it prints as `#= Name(…) =# nothing`, and such specs are excluded from the show round-trip test.

**Read-outs**

| Call | Returns |
|---|---|
| `curve(swg, :RR, :κ; station, regime)` (also `:σ`, `:ξ`) | EGPD parameter curves, T-vector or K×T |
| `curve(swg, :RR, :splice; …)` | `P(y ≤ at \| wet)` |
| `curve(swg, :RR, :p; …)` | occurrence curve, unchanged; works for spatial too |
| `curve(regime_model(swg), :R)` | ranges R_k(t), K×T (SPSM) |
| `transitions(swg)` | transition probabilities |
| `swg[:RR].copula.structure` | the fitted `GneitingMatern` (fields `c a α β δ ν`) |
| `correlation(swg, :RR; lag = u)` | D×D `covariance(structure, distances, u)` |
| `marginal(swg[:RR], s, k, t)` | the `SplicedDistribution` |
| `pit(swg, :RR[, data]; ties)` | `(dates, U)` |
| `fitinfo(swg).history.regimes` | `(converged, iterations, loglikelihood, best_iteration, logtots, independent = (…))` |

---

## 3. Work packages

### 3.1 WP-H — reference environment, driver and fixtures (`test/reference/codepaper/`)

1. **Snapshot** into `test/reference/codepaper/david_proj/` (Git Bash, with `CPD="…/HMM_Spatial_codepaper"`):
   ```sh
   git -C "$CPD" show 1f782e0:Simulation_study_bootstrap/david_proj/rain_margins.jl  > david_proj/rain_margins.jl
   git -C "$CPD" show 1f782e0:Simulation_study_bootstrap/david_proj/gaussian_field.jl > david_proj/gaussian_field_1f782e0.jl
   git -C "$CPD" show 1f782e0:Simulation_study_bootstrap/david_proj/Project.toml      > david_proj/Project.toml
   git -C "$CPD" show 1f782e0:Simulation_study_bootstrap/david_proj/Manifest.toml     > david_proj/Manifest.toml
   cp "$CPD/Simulation_study_bootstrap/david_proj/"{gaussian_field.jl,fit_real_data.jl,ecad_data.jl} david_proj/
   ```
   - Write `SNAPSHOT.md`: `sha256sum` of every file, CP `HEAD`, `git status --short`, the date, and a statement of D41.
   - If the working-tree files change while you work, re-copy all three together and update `SNAPSHOT.md`.
2. **Environment** (`david_proj/Project.toml`):
   - Replace the SWG source with `StochasticWeatherGenerators = {url = "../../../..", rev = "bb4d8bf397798ca89659d5ccb43c5c11616081c8"}`.
   - Then run `julia +1.13 --project=test/reference/codepaper/david_proj -e 'using Pkg; Pkg.add(["JSON","SHA"]; preserve = Pkg.PRESERVE_ALL); Pkg.instantiate()'`.
   - On Windows, restore `"../../../.."` after Pkg rewrites it, then run `Pkg.resolve()`.
   - Commit the Manifest; that is what the `.gitignore` exception line is for.
   - Add `test/reference/codepaper/.gitattributes` with `fixtures/** -text`.
3. **Driver** `make_codepaper.jl`, run with `julia +1.13 --threads=4 --project=test/reference/codepaper/david_proj test/reference/codepaper/make_codepaper.jl`.
   - It `@assert Threads.nthreads() == 4` and includes `david_proj/{ecad_data,rain_margins,gaussian_field}.jl`.
   - It never includes `fit_real_data.jl`, which `Pkg.activate`s and hard-codes `K = 4`. Instead it defines `const T, WET, SMALL, LAG, COV_START, COV_LOWER, COV_UPPER` with the values of fit_real_data.jl:34-51.
   - It holds verbatim copies of four functions with `K` as an argument, each with a comment pointing at its line range:
     - `dry_probability` (58-62);
     - `fit_occurrences_K(Y, Y_past, n2t, distances, K; R0, maxiter)` (69-82);
     - `fit_margins_K(R, z, n2t, K; maxiters_pooled, maxiters, degree)` (89-97);
     - `fit_latent_covariance` (104-108, `maxiters` argument).
   - Steps S0–S7 and their seeds are in §4.1.
   - It writes `fixtures/*.json`, `fixtures/data.csv`, `fixtures/meta.json` and `fixtures/checksums.json` (SHA-256 of each fixture).
   - A second run must reproduce every byte.
4. **Array format** in JSON: `{"size": [...], "data": [column-major, null for NaN]}`.
5. `README.md`: how to run, the run time, the pins, and that the spatial-HMM fixture depends on the thread count (4).

### 3.2 WP-B — `lib/StochasticWeatherGeneratorsBlocks` 1.1.0

#### Project and module changes
- Add the dependency `ADTypes = "47edcb42-4c32-4615-8424-f2b9edc5f35b"` (compat `"1"`).
- New exports: `Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood, CurveTarget, EGPD, Spatial`.
- New `public`: `SplicedDistribution, SplicedParams, AmountFitData, AmountSimData, fit_amount_dependence, simulate_amount_levels!, amount_dependence, check_amount_dependence, needs_pdry, dependence_likelihood_kind, dependence_capabilities, dependence_correlation, dry_probability, fit_solver, bind_loss, encode_solver, Unsaved`.
- `pit` stays public and is now implemented.

**New files**, included after `parts/mixture.jl` in this order:

| File | Content |
|---|---|
| `src/amounts/rain_margins.jl` | **DP mirror**. Header: "Mirrors david_proj/rain_margins.jl (HMM_Spatial_codepaper 1f782e0 + working tree, snapshot sha256 …): names and signatures kept, each written with the generic pieces." |
| `src/amounts/seasonal.jl` | `Seasonal`, `SeasonalProbability`, the estimators, `CurveTarget`, `bind_loss`, `_fit_tail`, `_fit_weight` |
| `src/amounts/spliced.jl` | `SplicedDistribution`, `Spliced`, `SplicedParams`, `_fit_amounts(::Spliced…)` |
| `src/amounts/pit.jl` | DP mirror of ecad_data.jl:85-98 (`spread_small_amounts`); `pit` |
| `src/dependence/amount_protocol.jl` | `AmountFitData`, `AmountSimData`, the protocol functions, the methods for `nothing` and `MultisiteGaussian` |
| `src/regimes/spatial.jl` | DP mirror of fit_real_data.jl:53-82 (`dry_probability`, `fit_occurrences`); `Spatial` |

#### B.a Amount laws

```julia
# rain_margins.jl (mirror) — verbatim from DP rain_margins.jl:14-37
const TBETA_SUPPORT = (1 / 32, 1 / 2)
struct EGPD{H<:ContinuousUnivariateDistribution,G<:GeneralizedPareto} <: ContinuousUnivariateDistribution
    carrier::H
    gpd::G
end
EGPD(κ::Real, σ::Real, ξ::Real)                       # (truncated(Beta(κ,κ), l, u) - l)/(u - l), GeneralizedPareto(zero(σ), σ, ξ)
Distributions.cdf / logpdf / quantile                 # verbatim :35-37
# added: minimum(::EGPD) = 0.0; maximum(d) = Inf; insupport(d, y) = y ≥ 0
#        rand(rng, d) = quantile(d, rand(rng))
#        params(d) = (d.carrier.ρ.untruncated.α, scale(d.gpd), shape(d.gpd))
MixedUniformEGPD(p, tail, a, b) = SplicedDistribution(p, Uniform(a, b), tail, b)          # :44-55
egpd_family(T, degree) = SPSM.seasonal_family(EGPD, SPSM.TrigBasis(T, degree))            # :62-65
rain_distributions(θ, T; a, b)::Array{SplicedDistribution,3}                              # K×D×T, :72-80, same arithmetic
    # tails: SPSM.distributions(fam, PeriodicDesign(fam.spec, 1:T), [κ; σ; ξ])
    # p:     logistic.(design_matrix(TrigBasis(T, n÷2), 1:T) * θ.p[k,s,:])
fit_small_rain_probability(r, t, T, degree; b) = _fit_weight(LogitLeastSquares(), r, t, T, degree; at = b)   # :90-94
_κ_penalty(ηκ, Xκ, κc, w, penalty)                                                        # verbatim :104-111 (test oracle)
fit_egpd(y, t, θ0, T; maxiters, solver, penalty = 0.1) =                                  # :113-125
    first(_fit_tail(Seasonal(EGPD; season = (length(θ0) ÷ 3 - 1) ÷ 2, solver, maxiters,
        additional_loss = CurveTarget(:κ; target = 1.0, scale = penalty)), y, t, θ0, T; maxiters, solver))
fit_rain_margins(R, z, n2t, θ0; T, a, b, maxiters, solver)::NamedTuple{(:p,:κ,:σ,:ξ)}    # :135-153, K×D×n each
```
- Also in `spsm.jl`: `SPSM.seasonal_family(::Type{EGPD}, basis) = SPSM.TimeVaryingFamily(EGPD, SPSM.ParamSpec(κ = basis => SPSM.LogLink(), σ = basis => SPSM.LogLink(), ξ = basis => SPSM.LogitLink()))`. EGPD is a Blocks type, so this is not piracy.

```julia
struct LogitLeastSquares end            # DP: OLS of logit of the daily proportions (0, 1 and NaN days left out)
struct MaximumLikelihood end            # SmoothDistribution(Bernoulli; season) on 1{r ≤ at}, fit-level solver,
                                        # started from the LogitLeastSquares coefficients
struct SeasonalProbability{E} <: AbstractPart
    season::Int
    estimator::E
end
SeasonalProbability(; season = 1, estimator = LogitLeastSquares())

struct CurveTarget
    name::Symbol
    target::Float64
    scale::Float64
    weights::Symbol
end
CurveTarget(name::Symbol; target = 1.0, scale = 0.1, weights = :data)   # weights ∈ (:data, :uniform)

struct _BoundCurveTarget
    name::Symbol
    target::Float64
    scale::Float64
    w::Vector{Float64}
end
function (b::_BoundCurveTarget)(phi, θ, p)              # = Σ_t w_t (param(t) − target)² / scale
    v = getproperty(phi(1:p.T, θ), b.name)
    s = zero(eltype(v))
    for t in eachindex(v, b.w)
        s += b.w[t] * (v[t] - b.target)^2
    end
    return s / b.scale
end
(c::CurveTarget)(phi, θ, p)    # :uniform → w = fill(1/p.T, p.T); :data → ArgumentError("bind_loss first")
bind_loss(f, n2t, T) = f
bind_loss(c::CurveTarget, n2t, T) = _BoundCurveTarget(c.name, c.target, c.scale,
    c.weights === :data ? length.(SPSM.group_by_time(n2t, T)) ./ max(length(n2t), 1) : fill(1 / T, T))

struct Seasonal{F,S,I,V,A,L} <: AbstractPart
    family::Type{F}; season::S; init::I; solver::V; adtype::A
    maxiters::Int; pooled_maxiters::Union{Nothing,Int}; tolerance_scale::Symbol; solve_kwargs::NamedTuple
    additional_loss::L
end
Seasonal(F::Type{<:Distribution}; season = 1, init = nothing, solver = nothing, adtype = nothing, maxiters = 1000,
         pooled_maxiters = nothing, tolerance_scale = :sum, solve_kwargs = (;), additional_loss = nothing)
derivative_free(::Type) = false
derivative_free(::Type{<:EGPD}) = true

_fit_tail(m::Seasonal, y, t, θ0::Vector{Float64}, T; maxiters, solver) -> (coef::Vector{Float64}, info::NamedTuple)
```

`_fit_tail` algorithm:
- If `n = length(y) == 0`, return `(θ0, (converged = true, iterations = 0))`. DP's NM on a constant objective returns θ0.
- Otherwise:
  - `m0 = SPSM.SmoothDistribution(m.family, T; K = 1, season = m.season, init = θ0)`;
  - `kw = merge((; maxiters), m.solve_kwargs)`. When `:sum`, also `g_abstol = get(m.solve_kwargs, :g_abstol, 1e-8)/n`, and `abstol = abstol/n` if present (D40);
  - `adtype = something(m.adtype, derivative_free(F) ? ADTypes.NoAutoDiff() : SPSM.default_adtype())`;
  - `sf = SPSM.fit(SPSM.SeasonalFit, m0, y; n2t = t, solver, adtype, solve_kwargs = kw, _aloss(bind_loss(m.additional_loss, t, T))...)`;
  - `coef = Vector{Float64}(SPSM.column(m0.family.spec, SPSM.coef(sf.model), 1))`.
- `solver === nothing && derivative_free(F)` raises `ArgumentError("Seasonal(EGPD) has no derivative in κ: pass a derivative-free solver, e.g. solver = NelderMead()")`. An `Unsaved` solver raises D51's error.
- `init`:
  - a NamedTuple of constants becomes `[ℓ(v); zeros(nbasis-1)]` per parameter in `seasonal_family` order, with `ℓ = log` (LogLink), `LogExpFunctions.logit` (LogitLink), `identity` (IdentityLink); any other link calls `not_available`;
  - a Vector is used as is;
  - `nothing` gives zeros.

`_fit_weight(::LogitLeastSquares, r, t, T, d; at)`:
- `p = [count(i -> r[i] ≤ at, g)/length(g) for g in SPSM.group_by_time(t, T)]`, `keep = findall(x -> 0 < x < 1, p)`, `SPSM.design_matrix(SPSM.TrigBasis(T, d), keep) \ logit.(p[keep])`.
- If `isempty(keep)`: `@warn` and return `[logit(clamp(mean(r .≤ at), 1e-6, 1-1e-6)); zeros(2d)]`.

```julia
struct SplicedDistribution{P<:Real,B,T} <: ContinuousUnivariateDistribution
    p::P
    body::B
    tail::T
    at::Float64
end
cdf(d, r)      = r ≤ d.at ? d.p * _body_cdf(d.body, r) : d.p + (1 - d.p) * cdf(d.tail, r - d.at)
quantile(d, q) = q ≤ d.p ? _body_quantile(d.body, q, d.p) : d.at + quantile(d.tail, (q - d.p) / (1 - d.p))
logpdf(d, r)   = r ≤ d.at ? log(d.p) + logpdf(d.body, r) : log1p(-d.p) + logpdf(d.tail, r - d.at)
minimum(d) = minimum(d.body)
maximum(d) = d.at + maximum(d.tail)
rand(rng, d) = quantile(d, rand(rng))
_body_cdf(b::Uniform, r) = clamp((r - b.a) / (b.b - b.a), 0, 1)
_body_cdf(b, r) = cdf(b, r)
_body_quantile(b::Uniform, q, p) = b.a + (b.b - b.a) * q / p
_body_quantile(b, q, p) = quantile(b, q / p)
```
The `Uniform` methods reproduce `MixedUniformEGPD`'s arithmetic exactly.

```julia
struct Spliced{B,T,W} <: AbstractPart
    body::B
    tail::T
    at::Float64
    weight::W
end
Spliced(body::ContinuousUnivariateDistribution, tail; at::Real, weight = nothing)
#   tail::Type → Seasonal(tail); weight = nothing → SeasonalProbability(season = tail.season isa Int ? tail.season : 1)
#   checks: maximum(body) == at, minimum(body) ≥ 0, at > 0
struct SplicedParams{M,L}
    weight::Array{Float64,3}                  # K×D×nw
    tails::Matrix{M}                          # K×D SmoothDistribution
    tailcoef::Array{Float64,3}                # K×D×ntail  ([κ; σ; ξ], DP layout)
    pooled::Union{Nothing,Matrix{Float64}}    # D×ntail
    p::Array{Float64,3}                       # K×T×D cache
    laws::Array{L,3}                          # K×T×D cache
    fallback::Vector{Tuple{Int,Int}}
end
```

`_fit_amounts(m::Spliced, ctx, RR, F)` (fit_margins + fit_rain_margins, fit_real_data.jl:89-97 and rain_margins.jl:135-153):
1. `a = minimum(m.body)`. Positive amounts below `a` are left out; `@warn` once with their count.
2. Pooled starts, when `pooled_maxiters !== nothing`:
   - for each `s` in `1:D` (`@threads`): `idx = [n ∈ F : RR[s,n] ≥ a]`, `r, t = RR[s, idx], n2t[idx]`, `above = r .> at`;
   - `pooled[s,:] = _fit_tail(m.tail, r[above] .- at, t[above], init, T; maxiters = pooled_maxiters, solver)`.
   - Otherwise every start is `init`.
3. Cells (k, s) (`@threads` over `CartesianIndices((K, D))`):
   - `idx = [n ∈ F : z[n] == k && RR[s,n] ≥ a]`, in increasing n;
   - `weight[k,s,:] = _fit_weight(m.weight.estimator, r, t, T, m.weight.season; at, solver)`;
   - `tailcoef[k,s,:] = _fit_tail(m.tail, r[r .> at] .- at, t[r .> at], start_s, T; maxiters = m.tail.maxiters, solver)`;
   - a cell with `length(idx) < 2` goes to `fallback` and is filled afterwards, serially, from the station's all-regime fit (D10).
4. Caches:
   - tails are rebuilt with `tailcoef` (`SPSM.coef(model) .= coef`);
   - tail laws by period through `SPSM.distributions(family, PeriodicDesign(spec, 1:T), coef)`;
   - `p = logistic.(design * weight)`;
   - `laws[k,t,s] = SplicedDistribution(p, body, tail_t, at)`.
5. Returned values:
   - `ll = Σ logpdf(laws[k, n2t[n], s], RR[s,n])` over the cells;
   - `nobs = Σ |idx|`;
   - `dof = K·D·(nw + ntail)`.

#### B.b Spatial emission (`regimes/spatial.jl`)

```julia
struct Spatial{S}
    R0::Float64; QMC_m::Int; tdist::Float64; maxiter::Int; maxiters_R::Int; tol::Float64; QMC_E::Int
    robust::Bool; season::Union{Nothing,Int}; distances::Union{Nothing,Matrix{Float64}}; solver::S
end
Spatial(; R0 = 500.0, QMC_m = 30, tdist = 0.3, maxiter = 20, maxiters_R = 100, tol = 1e-3, QMC_E = 1,
          robust = false, season = nothing, distances = nothing, solver = nothing)

dry_probability(P::AbstractArray{<:Real,4}, O::AbstractMatrix{Bool}, M::Integer, z, n2t; monthly = false)::Matrix{Float64}
    # D×L; O is D×(M+L) with the lags first
    # pdry[s,n] = 1 - P[z[n], s, _hindex((s,n,i) -> O[s, M+n-i], s, n, M), monthly ? month_of_index(n2t[n]) : n2t[n]]
dry_probability(B::AbstractArray{<:Real,4}, z, Y, Y_past, n2t)   # mirror of :58-62: B is the K×T×D×2 evaluated array
fit_occurrences(rng, src::Regimes, sp::Spatial, occ::Occurrence, Y, Ypast, n2t, h, T; solver) -> (spatial::SeasonalFit, independent::Union{Nothing,SeasonalFit})
```

`fit_occurrences` (mirror of :69-82):
1. Unless `src.init isa SmoothARPeriodicHMMSpatial`:
   - `start = _regimes_start(rng, src, K, D, T, M, occ, Y, n2t, Ypast)` (existing code);
   - `ind = _fit_hmm(start, Y; n2t, past = (; Y = Ypast), solver, src.em..., additional_loss = src.additional_loss)`;
   - `c = _hmm_coefs(ind.model)`, `dR = something(sp.season, src.season)`, `θR = [j == 1 ? log(sp.R0) : 0.0 for _ in 1:K, j in 1:2dR+1]`;
   - `start_sp = SPSM.SmoothARPeriodicHMMSpatial(fill(1/K, K), c.A, c.B, θR, T, h; QMC_m = sp.QMC_m, basis_A = ind.model.basis_A, basis_B = ind.model.basis_B, basis_R = SPSM.TrigBasis(T, dR))`.
2. A spatial `init` is rebuilt from its coefficients with `h` and `sp.QMC_m` after a size check.
3. `sf = SPSM.fit(SPSM.SeasonalFit, start_sp, Y; n2t, past = (; Y = Ypast), solver = something(sp.solver, solver), maxiter = sp.maxiter, tol = sp.tol, robust = sp.robust, tdist = sp.tdist, QMC_E = sp.QMC_E, maxiters_R = sp.maxiters_R, rng, _aloss(src.additional_loss)...)`.

Changes to existing Blocks files:
- **`Regimes`.**
  - New last field `emission` (default `nothing`). It is validated as `nothing` or `Spatial`.
  - `init` may be a `SmoothARPeriodicHMMSpatial` only with `Spatial`.
  - `Spatial` with a range K calls `not_available`.
  - `_with_selected_K` passes `src.emission`.
  - `from_plain(::Type{Regimes}, …)` fills a missing `emission` with `nothing`.
- **`fit_regimes(::Regimes, …)`** when `emission isa Spatial`:
  - `h = something(sp.distances, SWGC.distances(data))`, checked: D×D, symmetric, zero diagonal, finite;
  - `fit_occurrences`;
  - relabelling through the new `_relabel(::SmoothARPeriodicHMMSpatial, perm)`, which permutes `a`, re-references θᴬ as today, and permutes θᴮ and θᴿ rows; it asserts that `:A`, `:p` and `:R` are permuted at rtol 1e-10;
  - `ẑ = _viterbi(model, Yfit, Ypast; n2t, rng = SWGC.stream(seed, :fit, "regimes/viterbi"))`;
  - `hist` adds `best_iteration`, `logtots` and `independent`.
- **`_reusable_model`** for learned `Regimes`: return `(R.hmm, !_is_trig_hmm(R.hmm))`.
- **`_decode_data`**: a learned spatial `Regimes` uses `R.hmm` on `stations(g)`.
- **`spsm.jl`**: wrappers `_new_spatial_hmm`, `_fit_spatial_hmm`, `_hmm_degree_R`, `_spatial_parts(m) = (a = copy(m.stored.a), A, B, R = Array(SPSM.coef(m).R), h = copy(m.stored.h), QMC_m = m.stored.QMC_m)`.

#### B.c `pdry`, the amount-dependence protocol, PIT, Rain wiring

```julia
struct AmountFitData{A,C}
    RR::Matrix{Float64}; wet::BitMatrix; days::UnitRange{Int}; pdry::Matrix{Float64}   # pdry: NaN outside days
    z::Vector{Int}; n2t::Vector{Int}; K::Int; T::Int; amount::Any; θamount::A; caches::C
end
struct AmountSimData
    O::Matrix{Bool}; M::Int; pdry::Union{Nothing,Matrix{Float64}}; z::Vector{Int}; n2t::Vector{Int}; noise::Any
end
amount_dependence(x) = false;  amount_dependence(::MultisiteGaussian) = true
needs_pdry(x) = false
check_amount_dependence(dep, rain, data) = nothing
dependence_likelihood_kind(dep) = :conditional
dependence_capabilities(dep) = (;)
fit_amount_dependence(dep::MultisiteGaussian, ctx, a)          # = today's PairwiseRank code (rain.jl:75-79), all window days
simulate_amount_levels!(rng, U, dep, θdep, s::AmountSimData)   # U[s,n] = level in (0,1) of wet sites
    # nothing → randn!(rng, x) per day with a wet site; MultisiteGaussian → noise D×L or draw!(…)
    # U = cdf(Normal(), x[s]); days without a wet site consume nothing (today's order, bit-identical)
fit_solver(ctx::FitContext) = _solver(ctx)

spread_small_amounts(rng, R; a, b, step = 0.1)   # verbatim ecad_data.jl:90-98, rand(rng, …) per station in 1:D
spread_small_amounts(R; kw...) = spread_small_amounts(Random.default_rng(), R; kw...)
pit(a::AmountFitData; ties = :none, rng = Random.default_rng(), resolution = 0.1)::Matrix{Float64}
    # D×N, NaN where !wet or outside days; U = cdf(law(z[n], n2t[n], s), R′[s,n])
    # :jitter (Spliced only): R′[:, days] = spread_small_amounts(rng, RR[:, days]; a = minimum(body), b = at, step = resolution)
pit(g::FittedGenerator, v::Symbol, data = training; ties = :none, rng = Random.default_rng(), resolution = 0.1)
    -> (dates, U)
```

**Rain changes.**
- **Constructor**: D46 validation.
- **`likelihood_kind(r::Rain)`** = the weakest of `:conditional` and `dependence_likelihood_kind(r.copula)`.
- **`capabilities(r)`** = `dependence_capabilities(r.copula)`.
- **`fit_block`**:
  - `_occurrence_lags(ctx, name, M)` returns `(Ypast, F)` and is shared with `_fit_occurrence`;
  - amounts dispatch on the type;
  - when `needs_pdry(copula)`: `O = hcat(Ypast, Y[:, F])`, `pdry[:, F] = dry_probability(occ.P, O, M, z[F], n2t[F]; monthly = occ.monthly)`;
  - `cop = fit_amount_dependence(copula, ctx, AmountFitData(...))`.
- **`simulate_block!`**:
  - `noise.occurrence::AbstractMatrix{Bool}` is taken as the occurrence itself, in the delegate case too; float matrices keep their meaning (uniforms);
  - occurrence lags (unchanged);
  - `pdry` when `needs_pdry`, then `out.derived[:pdry] = pdry`;
  - `simulate_amount_levels!(rng, U, cop_spec, θ.copula, AmountSimData(O, M, pdry, z, n2t, get(noise, :amount, nothing)))`;
  - `RR[s,n] = O[s,M+n] ? _amount_quantile(θ, z[n], n2t[n], s, U[s,n]) : 0.0`;
  - Mixture keeps `_expmix_quantile`/`_quantile`; Spliced uses `_quantile(laws[k,t,s], u)`.
- **Resolve**:
  - `_with_independent(dep, K) = dep` for other dependences;
  - call `check_amount_dependence(copula, rain, data)`;
  - learned `Spatial` needs coordinates or `distances`, an Int K and an Int occurrence season.
- **`RainParams`**: the field types of `amounts` and `copula` are loosened to `Any`.
- Every existing Blocks, RegimeHMM and WGEN test must stay green **unchanged** and bit-identical: the random number draws keep their order.

#### B.d Persistence, show, read-outs, kinds
- **Families.** `FAMILIES` adds `"Uniform" => Uniform`, `"EGPD" => EGPD`, `"Bernoulli" => Bernoulli`.
- **Encoding.**
  - `_encode(d::UnivariateDistribution) = (distribution = _family_tag(typeof-wrapper), params = collect(Float64, params(d)))`, decoded through `_family`.
  - `_encode(m::SmoothARPeriodicHMMSpatial) = (hmmspatial = (a, A, B, R, T, degrees = (A, B, R), h, QMC_m),)`, decoded with `TrigBasis` bases. The "spatial regimes" refusal is removed.
  - `_encode_loss(::CurveTarget) = (additional_loss = "CurveTarget", name, target, scale, weights)`.
  - Fields named `:solver` and `:adtype` go through `encode_solver(x) = x === nothing ? nothing : (unsaved = _solver_code(x),)`, decoded to `Unsaved(code)` (registered).
- **Registered types**: `Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood, Spatial, SplicedParams, Unsaved`. All are added to `_PLAIN_SPECS`/`_SPECS` and show (singletons to `_SINGLETONS`).
- **`SplicedParams` persistence.**
  - `to_plain` writes `(weight, tailcoef, pooled, fallback)`.
  - `from_plain` returns it with empty caches.
  - `_finish(b::Rain, θ)` rebuilds tails, `p` and `laws` when `b.amount isa Spliced`.
  - `RainParams` to/from plain store `amounts = x.amounts` and `amounts_size = nothing` in that case.
- **Read-outs.**
  - `_curve_of(::Rain, …)` accepts `:splice` and the tail parameter names when `amount isa Spliced`.
  - `marginal(fb::FittedBlock{<:Rain}, …)` returns `laws[k,t,s]`.
  - `SWGC.correlation(g, v; regime, month, lag = 0)` calls `dependence_correlation(cop; regime, month, lag)` for any non-Gaussian dependence; for Gaussian dependence, `lag ≠ 0` calls `not_available`.
- **Kinds.**
  - `SWGC.likelihood_kind(p::ProductGenerator)` adds `:mc_noisy` when `regimes isa Regimes && regimes.emission isa Spatial`.
  - `bic`/`aic`/`aicc`/`bic_by` on `_ProductFit` throw `ArgumentError("aic/bic are not valid for the composite likelihood of block $name (CLIC is reserved)")` when any block's kind is `:composite` (D52).

#### B.e Blocks tests (new files, added to `runtests.jl` before `aqua.jl`)

Helpers:
- `CPFIX = normpath(@__DIR__, "..", "..", "..", "test", "reference", "codepaper", "fixtures")`;
- `fixarray(d) = reshape(Float64[x === nothing ? NaN : x for x in d["data"]], Tuple(d["size"])...)`.

| File | Tests |
|---|---|
| `spliced.jl` | law: cdf/quantile round trip, `quantile(d, cdf(d, r)) ≈ r` at 1e-12; `rand` ≥ a; validation errors; show round trip; JSON round trip of the specs and of `CurveTarget`; `_BoundCurveTarget` equals `_κ_penalty` bitwise on random coefficients |
| `codepaper_margins.jl` | §4.2 rows M1–M5 |
| `spatial.jl` | spec validation; learned spatial fit on `fixture_data()` (K = 2, `maxiter = 2`, `QMC_m = 5`, `distances = M`); relabel; `decode` and `simulate` after save/load (bitwise with the same seed); threads 1 vs 4 (subprocess) give the same coefficients |
| `codepaper_regimes.jl` | §4.2 rows H1–H5, P1 |
| `pit.jl` | §4.2 row J1; `ties = :jitter` with Mixture calls `not_available` |
| `amount_protocol.jl` | `nothing`/Gaussian paths bit-identical to 1.0 behaviour; `derived[:pdry]` equals `dry_probability` by hand; Bool occurrence noise |

Updated existing tests:
- `persistence_fit.jl` "spatial regimes cannot be saved" becomes "spatial regimes round-trip" (curves `:A`, `:p`, `:R` equal at 1e-12).
- `edge_cases_fit.jl:98-121`: saving now succeeds, and the loaded generator simulates identically.

### 3.3 WP-R2 — RegimeHMM 1.0.1
- `SWGC.likelihood_kind(a::RegimeHMM) = _weakest(:plugin, SWGC.likelihood_kind(Blocks.product(a)))`, with a local `_weakest` over `SWGC.LIKELIHOOD_KINDS` order. The type method stays.
- Test: `likelihood_kind(RegimeHMM(regimes = Regimes(K = 2), RR = Rain(copula = <ConditionalField stub>)))`. Use a test-local `struct FakeField <: Blocks.AbstractDependence end` with `Blocks.amount_dependence(::FakeField) = true` and `Blocks.dependence_likelihood_kind(::FakeField) = :composite`. Expect `:composite`. Existing assertions stay `:plugin`.

### 3.4 WP-S — `lib/StochasticWeatherGeneratorsSpaceTime` 0.1.0

**Project.toml**
- `name = "StochasticWeatherGeneratorsSpaceTime"`, UUID of §0.4, `authors = ["David Métivier <david.metivier@inrae.fr>"]`, `[workspace] projects = ["test"]`.
- deps: ADTypes, BesselK, Distributions, ForwardDiff, LinearAlgebra, Optimization, Random, SpecialFunctions, StochasticWeatherGeneratorsBlocks, StochasticWeatherGeneratorsCore, TruncatedMVN.
- `[sources]`: Blocks `"../StochasticWeatherGeneratorsBlocks"`, Core `"../StochasticWeatherGeneratorsCore"`.
- compat:

  ```toml
  ADTypes = "1"
  BesselK = "0.5"
  Distributions = "0.25"
  ForwardDiff = "0.10, 1"
  Optimization = "5"
  SpecialFunctions = "2"
  TruncatedMVN = "1.1"
  StochasticWeatherGeneratorsBlocks = "1.1"
  StochasticWeatherGeneratorsCore = "1"
  julia = "1.12"
  ```
- Copy `.gitignore`, `LICENSE` (root copy), `README.md` and `CHANGELOG.md` from the RegimeHMM layout.

**Module**: `export ConditionalField, PairwiseCensored, GneitingMatern`; `public ConditionalFieldParams, covariance, simulate_latent_field, latent_field, rain_amounts, pairwise_loglikelihood, fit_covariance, norm_cdf_2d_vfast`; `__init__` registers its types (below).

| File | Content |
|---|---|
| `src/kernels.jl` | verbatim port of SPSM `src/HHMM_Bernoulli_spatial/fast_bivariate_cdf.jl` (`c₁`, `c₂`, `norm_cdf_2d_vfast`; `erf` from SpecialFunctions), with a header citing it |
| `src/gaussian_field.jl` | **DP mirror**, working-tree version (D41), all names and signatures kept |
| `src/fit_real_data.jl` | mirror of fit_real_data.jl:99-108: `fit_latent_covariance(R, Y, z, n2t, pdry, margins, distances; start, lower, upper, maxiters, T = 366, a = 0.1, b = 1.0)` |
| `src/conditional_field.jl` | specs, params, Blocks protocol methods |
| `src/persistence.jl`, `src/show.jl` | the obvious |

**`gaussian_field.jl` deviations**, each marked `# SWG:`. Everything else is verbatim (`GneitingMatern` :21-29, `matern_scaled`/`matern` :31-32, `covariance` :39-42, `rain_amounts` :82-84, `latent_field` :93-95, `_near_pairs`, `_active_pair_indices`, `_lag_pair_params`, `_pairwise_loglikelihood[_active]`, `pair_loglikelihood_both`, `pair_loglikelihood`).
- `GneitingMatern{T1,T<:Real} <: Blocks.AbstractStructure`.
- `simulate_latent_field(rng::AbstractRNG, model, distances, Y, pdry; lag = 10, regressions = _regressions(model, distances, lag))`:
  - `regressions` is the `map(0:lag)` block of :57-66, pulled out as `_regressions(model, distances, lag)::Vector{Tuple{Matrix{Float64},Matrix{Float64}}}`;
  - the draw is `TruncatedMVN.sample(rng, TruncatedMVNormal(μ, Σ, lower[:, n], upper[:, n]), 1)`;
  - D48 safe bounds;
  - the method without `rng` calls `Random.default_rng()`.
- `_pairwise_loglikelihood_precomputed(...; maxlag = 10, active_indices = nothing, nchunks = 16)` uses `Iterators.partition(1:N, cld(N, nchunks))` (D43).
- `pairwise_loglikelihood(model, X, threshold, distances; maxdist = 2maximum(distances)/3, maxlag = 10, nchunks = 16)`.
- `fit_covariance`:

  ```julia
  fit_covariance(X, threshold, distances, θ0; lower, upper, maxiters, maxdist = 2maximum(distances)/3,
                 maxlag = 10, σ² = 1.0, threshold_clamp = 6.0, solver, adtype = ADTypes.AutoForwardDiff(),
                 nchunks = 16, return_info = false)
  ```
  - `solver` has **no default** in SWG; DP's `LBFGS()` is passed by callers.
  - Same problem as DP: `OptimizationProblem(OptimizationFunction(loss, adtype), θ0; lb = lower, ub = upper)` and `solve(problem, solver; maxiters)`.
  - `return_info = true` returns `(model, (loglik = -sol.objective, converged = SciMLBase.successful_retcode(sol), iterations = sol.stats.iterations))`.

**Specs and params**

```julia
struct PairwiseCensored{S,A} <: Blocks.AbstractDependenceEstimator
    maxdist::Union{Rational{Int},Float64}   # fraction of max(h): 2//3 → 2maximum(h)/3 exactly; Float64 f → f*maximum(h)
    maxlag::Int; start::Vector{Float64}; lower::Vector{Float64}; upper::Vector{Float64}
    σ²::Float64; threshold_clamp::Float64; maxiters::Int; nchunks::Int; solver::S; adtype::A; given::Symbol
end
PairwiseCensored(; maxdist = 2//3, maxlag = 10, start = [280.0, 2/3, 1.0, 0.5, 0.1, 0.5],
    lower = [200.0, 0.1, 0.0, 0.0, 0.0, 0.1], upper = [1000.0, 10.0, 1.0, 1.0, 10.0, 10.0], σ² = 1.0,
    threshold_clamp = 6.0, maxiters = 100, nchunks = 16, solver = nothing, adtype = nothing, given = :occurrence)
    # given ∈ (:occurrence,); lower ≤ start ≤ upper; length 6

struct ConditionalField{S,E} <: Blocks.AbstractDependence
    structure::S                 # Type{GneitingMatern} (fit) or a GneitingMatern instance (frozen)
    lag::Int; estimator::E       # PairwiseCensored or nothing (frozen)
    threshold::Symbol            # :pdry (only value)
    ties::Symbol                 # :none | :jitter
    resolution::Float64; clamp::Float64
    distances::Union{Nothing,Matrix{Float64}}
end
ConditionalField(structure = GneitingMatern; lag = 10, estimator = structure isa Type ? PairwiseCensored() : nothing,
    threshold = :pdry, ties = :none, resolution = 0.1, clamp = 1e-6, distances = nothing)

struct ConditionalFieldParams{M}
    structure::M; distances::Matrix{Float64}; lag::Int
    regressions::Vector{Tuple{Matrix{Float64},Matrix{Float64}}}   # cache, not persisted
    loglik::Float64; converged::Bool; iterations::Int; npairs::NTuple{2,Int}; start::Vector{Float64}
end
```

**Blocks protocol methods**
- `amount_dependence → true`, `needs_pdry → true`.
- `dependence_likelihood_kind(c) = c.structure isa Type ? :composite : :conditional`.
- `dependence_capabilities = (sequential_only = true, approximate_conditional = true)`.
- `Blocks.memory(c) = c.lag`.
- `check_amount_dependence`: the amount is not `nothing`; `ties == :jitter` needs `Spliced`; coordinates or `distances` exist.
- `fit_amount_dependence(c, ctx, a)`:
  - `h = something(c.distances, SWGC.distances(ctx.data))`;
  - `U = Blocks.pit(a; ties = c.ties, rng = ctx.rng, resolution = c.resolution)`; the jitter is the **only** consumer of `ctx.rng` in a Rain fit;
  - `X = wet ? quantile(Normal(), pdry + (1 - pdry) * clamp(U, c.clamp, 1 - c.clamp)) : NaN` over `days` (the arithmetic of `latent_field`);
  - `fit_covariance(X, quantile.(Normal(), pdry[:, days]), h, est.start; …, solver = something(est.solver, Blocks.fit_solver(ctx)), return_info = true)`;
  - a frozen structure gives `loglik = pairwise_loglikelihood(m, X, …)`.
- `simulate_amount_levels!(rng, U, c, θ, s)`:
  - `Y = s.O[:, s.M+1:end]`;
  - `X = s.noise isa AbstractMatrix{<:Real} ? s.noise : simulate_latent_field(s.noise isa AbstractRNG ? s.noise : rng, θ.structure, θ.distances, Y, s.pdry; lag = θ.lag, regressions = θ.regressions)`;
  - `U[s,n] = Y[s,n] ? (cdf(Normal(), X[s,n]) - pdry[s,n]) / (1 - pdry[s,n]) : NaN` (`rain_amounts` arithmetic).
- `dependence_correlation(θ; lag = 0, kw...) = covariance(θ.structure, θ.distances, lag)`.
- `Blocks.cov!(C, m::GneitingMatern, θ, h; lag = 0, vars = nothing) = (C .= covariance(m, h, lag))`.
- `Blocks.draw!(rng, x, θ::ConditionalFieldParams, past::AbstractMatrix; lower, upper)`: one step of the sampler; a test checks it equals the loop.

**Persistence and show**
- `__init__` calls `SWGC.register_type` for `ConditionalField`, `PairwiseCensored`, `GneitingMatern`, `ConditionalFieldParams`, and `Blocks.register_family(GneitingMatern)`.
- `to_plain(::PairwiseCensored)` encodes `solver`/`adtype` with `Blocks.encode_solver`.
- `ConditionalFieldParams` stores everything but `regressions`; `from_plain` rebuilds them with `_regressions`.
- `show`: runnable (§2). `==`/`hash` field-wise.
- `Base.show(io, ::MIME"text/plain", θ::ConditionalFieldParams)` prints `c` in km, `a` in days, `α β δ ν`, the lag, the composite loglik and the pair counts.

**Tests** (`test/`): `kernels.jl`, `gaussian_field.jl`, `conditional_field.jl`, `pipeline.jl`, `persistence.jl`, `edge_cases.jl`, `openness.jl`, `aqua.jl`.
- `openness.jl`: a regex check that every `Blocks.x`/`SWGC.x` used in `src/` satisfies `Base.ispublic`.
- `kernels.jl`: `norm_cdf_2d_vfast` equals `SPSM.norm_cdf_2d_vfast` bitwise on a 21×21×9 grid.
- The other rows are in §4.

### 3.5 WP-U — umbrella and CI
- Root `Project.toml`: compat `StochasticWeatherGeneratorsBlocks = "1.1"`. Do **not** add SpaceTime (D53).
- `src/StochasticWeatherGenerators.jl`:
  - `using StochasticWeatherGeneratorsBlocks: Spliced, Seasonal, SeasonalProbability, LogitLeastSquares, MaximumLikelihood, CurveTarget, EGPD, Spatial` and export them;
  - `using Distributions: Uniform` and export it.
- `test/Project.toml` and `docs/Project.toml`: add the SpaceTime dependency and `[sources]` entry `{path = "../lib/StochasticWeatherGeneratorsSpaceTime"}`, plus OptimizationOptimJL and LineSearches in test if absent.
- `test/runtests.jl`: append a testset in which `using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime, Distributions, SmoothPeriodicStatsModels` resolves every new name without ambiguity.
- `CI.yml` matrix and `TagBot.yml` `subdir` matrix: add `lib/StochasticWeatherGeneratorsSpaceTime`. Dependabot already covers `/lib/*`.
- Root `CHANGELOG.md`: the new names, D53.

### 3.6 WP-T — tutorial (§5)

---

## 4. Equivalence testing

### 4.1 Reference driver: synthetic data and steps (WP-H)

**Sites.** D = 6, 2001-01-01 (Y_past day) to 2004-12-31, N = 1460 data days, which includes 2004-02-29.
- LAT = `[47.0, 47.3, 46.7, 47.6, 46.4, 47.1]`, LON = `[2.0, 2.6, 2.9, 1.7, 2.2, 3.4]`.
- `h[i,j] = great_circle_distance(...)` (ecad_data.jl:25-28).
- `n2t = dayofyear_Leap.(dates[2:end])`.

**Truth.** K = 2, memory 1, degree 1, SPSM 4 sign convention.
- `a = [0.5, 0.5]`.
- `θᴬ[1,1,:] = [1.5, 0.3, 0]`, `θᴬ[2,1,:] = [-1.5, 0.3, 0]`.
- `θᴮ[k,s,h,:] = [logit(q[k,h]) + 0.1(s - 3.5), 0.3, 0]` with `q = [0.55 0.75; 0.12 0.30]`.
- `θᴿ = [log(150) 0.2 0; log(60) 0 0]`.
- `QMC_m = 30`, `T = 366`.
- Margins of degree 2 (5 coefficients):
  - `p = [logit(0.35), 0.2, 0, 0, 0]`;
  - `κ = [log(1.2), 0, 0, 0, 0]`;
  - `σ = [log(3 + 2(2 - k)), 0.3, 0, 0, 0]`;
  - `ξ = [logit(0.15), 0, 0, 0, 0]`.
- Covariance: `GneitingMatern(1.0, 100.0, 0.8, 0.9, 0.7, 0.5, 0.6)`.

| Step | Seed (`Random.seed!`) | Content |
|---|---|---|
| S0 | 20261127, then 1 | `Y_past = rand(Bool, D, 1)`; `z, Y = rand(hmm, n2t; Y_past, seq = true)`; `pdry` (truth); `X = simulate_latent_field(cov, h, Y, pdry; lag = 10)`; `R = round.(rain_amounts(X, Y, z, n2t, pdry, rain_distributions(margins, T; a = 0.1, b = 1.0)); digits = 1)`. Writes `data.csv` (DATE, STAID, RR, LAT, LON, z; past-day RR = `Y_past ? 1.0 : 0.0`), `meta.json` (truth, h, seeds, versions, snapshot hashes, nthreads) |
| S1 | — | `margins.json`: `fit_margins_K(R, z, n2t, 2; degree = 2, maxiters_pooled = 1000, maxiters = 2000)`, i.e. the pooled (κ, σ, ξ) and per-regime (p, κ, σ, ξ); `rain_distributions` evaluated (cdf at r ∈ {0.1, 0.55, 1.0, 1.5, 4.0, 20.0}, quantile at q ∈ {0.01, 0.2, 0.5, 0.9, 0.999}, logpdf) at (k,s,t) ∈ {(1,1,1), (2,3,60), (1,6,366)} |
| S1b | — | `egpd_cell.json`: cell (k=1, s=1) excesses, θ0 = pooled[s=1], body of `fit_egpd` with `maxiters = 10_000`, recording `sol.u`, `sol.objective`, `sol.stats.iterations`, `sol.retcode` |
| S2 | 7 | `latent.json`: `R_latent = spread_small_amounts(R; a = 0.1, b = 1.0)`; `X_jit = latent_field(R_latent, Y, z, n2t, pdry, laws_S1)`; `X_raw = latent_field(R, Y, …)` |
| S3 | — | `covariance.json`: `pairwise_loglikelihood` at start, truth and 2 fixed interior points (X_jit, threshold `quantile.(Normal(), pdry)`); `|pairs_u0|`, `|pairs_u|`; `fit_covariance(X_jit[:, 1:365], th[:, 1:365], h, COV_START; COV_LOWER, COV_UPPER, maxiters = 100)` (`short`) and on all days (`full`) |
| S4 | 11, 12, 13 | `sampler.json`: windows w1 = days 1:40, w2 = 2004-02-10…2004-03-20; X from `simulate_latent_field(cov, h, Y[:, w], pdry[:, w]; lag)` with lag 10 (w1, w2) and lag 3 (w1); R via `rain_amounts` with the truth laws; the indices of all-dry and all-wet days in the windows |
| S5 | — | `pdry.json`: `pdry` (truth) and the evaluated `B` (K×T×D×2) |
| S6 | 3, 5, 9 | `hmm.json`: slices start `fit_mle_all_slices(randARPeriodicHMM(2, T, D, 1; ξ = [1; 0], ref_station = 1), Y, Y_past; n2t, robust = true, rand_ini = true, Dirichlet_α = 0.8, n_random_ini = 1, Yₜ_extanted = [-12,-7,0,6,13])` → `fit_θ!(slices, 1)` (seed 3); start coefficients; independent fit (`solver = LBFGS(linesearch = BackTracking())`, maxiter 10_000, tol 1e-3, robust); spatial start with `R0 = 100.0`; spatial EM (seed 5; maxiter 20, tol 1e-3, maxiters_R 100, tdist 0.3); coefficients, logtots, best_iteration; Viterbi ẑ (seed 9) |
| S7 | 7 | `pipeline.json`: given S6's spatial HMM and ẑ: margins given ẑ as in S1; `pdry_hat`; `R_latent` (seed 7); `X_hat`; `fit_latent_covariance` on days 1:365 (`maxiters = 100`) |

### 4.2 SWG tests, fixtures and tolerances

| Row | SWG call | Compared with | Tolerance |
|---|---|---|---|
| M1 laws | `rain_distributions(θ_ref, 366; a, b)` and `SplicedDistribution` from `Spliced` caches | S1 evaluations | rtol 1e-12 |
| M2 weight | `fit_small_rain_probability` and `_fit_weight(LogitLeastSquares())` per cell | S1 `p` | rtol 1e-12 |
| M3 one EGPD fit | `fit_egpd(y, t, θ0, 366; maxiters = 10_000, solver = NelderMead())` | S1b `u`; **iteration count `==`**; objective × n | rtol 1e-8; report the max relative difference |
| M4 margins | `fit_block(Rain(occurrence = Occurrence(from = :data), amount = <§2 margins with degree 2, maxiters 2000, pooled 1000>, copula = nothing), FitContext(wd; name = :RR, z = z_true, K = 2, past = <past day>, solver = LBFGS()))` | S1 pooled and per-regime coefficients | rtol 1e-6 |
| M5 MLE weight | `SeasonalProbability(estimator = MaximumLikelihood())` | `fit_mle` by hand of the Bernoulli `SmoothDistribution` | rtol 1e-10 |
| J1 jitter | `spread_small_amounts(rng, R; a = 0.1, b = 1.0)` with `rng = (Random.seed!(7); copy(Random.default_rng()))` | S2 `R_latent` | `==` |
| L1 latent | `pit(AmountFitData…; ties = :jitter, rng)` then the latent transform; `latent_field` mirror | S2 `X_jit`, `X_raw` (same NaN pattern) | rtol 1e-12 |
| C1 pairwise ll | `pairwise_loglikelihood` (SpaceTime), `nchunks = 16` | S3 values, pair counts `==` | rtol 1e-12 |
| C2 cov fit | `fit_covariance(...; solver = LBFGS())` (short; full only when `SWG_LONG_TESTS=true`) | S3 θ | rtol 1e-6 |
| X1 sampler | `simulate_latent_field(rng, …)` with rng seeded as J1 (seeds 11/12/13), and through `simulate_block_noise(Rain(...), θ; noise = (occurrence = BitMatrix(Y[:, w]), amount = rng))` | S4 X, R | rtol 1e-12 |
| X2 injected X | `noise = (occurrence = Y, amount = X_ref)` | S4 R | rtol 1e-12 |
| P1 pdry | `dry_probability(curve(hmm_truth_SWG, :p), hcat(Y_past, Y), 1, z, n2t)`, with `hmm_truth_SWG` rebuilt in 4.2 from the truth coefficients | S5 | rtol 1e-14 |
| H1 independent | `Blocks.fit_occurrences(...)` with `Regimes(K = 2, init = SmoothARPeriodicHMM(a, θᴬ, θᴮ, 366), order_by = :none, emission = Spatial(R0 = 100.0, distances = h))` | S6 independent coefficients | rtol 1e-6 |
| H2 spatial start | start built from the S6 independent coefficients | S6 start | `==` |
| H3 spatial EM | as H1 | S6 spatial fit | `\|ΔA\|`, `\|Δp\|` ≤ 0.05 on curves; `\|Δ log R\|` ≤ 0.25; logtot within 1 %; ẑ agreement ≥ 95 % |
| H4 wiring | SWG fit (H1 setting, seed 1) vs direct `SPSM.fit(SeasonalFit, start_sp, Y; …, rng = SWGC.stream(1, :fit, "regimes/K=2"))` | each other | `==` |
| H5 Viterbi | `_viterbi(hmm_ref_rebuilt, Y, Y_past; n2t, rng)` | S6 ẑ | agreement ≥ 99 % |
| E2E | SpaceTime `pipeline.jl`: `Regimes(hmm_S6_rebuilt, (dates, ẑ_S6); stations)` + `Rain(amount = margins, copula = ConditionalField(GneitingMatern; ties = :jitter, distances = h, estimator = PairwiseCensored(solver = LBFGS())))`, `fit_block` with `FitContext(…; rng = seed-7 copy)` on days 1:365 | S7 margins (1e-6), `pdry_hat` (1e-14), `X_hat` (1e-12), covariance (1e-6) | as listed |

The tests marked rtol 1e-12/1e-14 compare across Distributions and SPSM versions. If they fail by a few ulps, raise the tolerance to 1e-10 and record it. Coefficient tolerances are not loosened.

### 4.3 RNG equivalence policy
- **Reproducible from the same seed.** The jitter, the TruncatedMVN sampler and every Nelder–Mead/LBFGS fit.
  - The rng is injected: `Random.seed!(s); copy(Random.default_rng())` equals the reference global state.
  - SWG consumes it in the same order: stations 1:D for the jitter; days 1:L for the sampler, after the occurrence draws in the same block stream.
- **Not reproducible.**
  - QMC: SPSM 4.1 draws from task-local streams, 4.2 from per-observation seeds (fact 5).
  - SliceEM: different random code paths.
  - These get injected starts, the statistical H3/H5 checks, and the bitwise wiring test H4.
- **Production streams in SWG.**
  - `stream(seed, :fit, "regimes/K=$K")`: SliceEM, then the spatial EM.
  - `"regimes/viterbi"`: the QMC Viterbi.
  - `stream(seed, :fit, "RR")`: the jitter.
  - `stream(seed, member, "RR")`: occurrence, then the latent sampler.
  - All are independent of the thread count (D43, SPSM 4.2's seeded QMC).
- **If TruncatedMVN or NonlinearSolve cannot be pinned (§0.4):** X1 asserts only the first day bitwise and `@info`s the rest; X2 still asserts.

### 4.4 Edge cases (`edge_cases.jl` in Blocks and in SpaceTime)

| Case | Expected |
|---|---|
| pdry = 0 or 1 in fit | thresholds clamped to ±6; finite loss |
| a wet site with pdry ≥ 1 − 1e-12 in the rebuild | X = Inf would follow; `@warn` and clamp pdry to 1 − 1e-10 |
| simulator with inconsistent bounds | D48: no throw, X within the corrected bounds |
| a site never wet in a regime | Spliced fallback with `@warn`; the field fit runs |
| < 2 excesses in a cell | 1 excess: fitted; 0: start kept (as DP) |
| `LogitLeastSquares` with no usable day | `@warn` and a constant fit |
| all-dry days | the sampler draws them; empty active pair sets; amounts 0 |
| lag > days so far | `m = min(n-1, lag)`; N = 5 days with maxlag 10 in fit and simulate |
| 29 Feb | t = 60 in fits and the sampler (S4 w2); a `NoLeap365` window fits with T = 365 |
| D = 1 | the field fits with lagged self-pairs only; the spatial EM runs with no pairs |
| no coordinates | resolve error naming `LAT`/`LON` or `distances` |
| distances matrix of the wrong size or order | `ArgumentError` |
| unsaved solver after load | `simulate` works; refit raises D51's message |
| `Regimes(K = 2:4, emission = Spatial())`, `ties = :jitter` with `Mixture`, `ConditionalField` without amount | `not_available` / `ArgumentError` |
| threads 1 vs 4 | identical pairwise ll, covariance, spatial fit and simulation (subprocess `julia -t 1`) |
| `Monthly()` occurrence + `ConditionalField` (`K = 1`) | pdry from the monthly tables; fit and simulate run |

---

## 5. Tutorial `examples/v2/tuto_paper_rain_field.jl` (WP-T)

Literate structure as in `examples/v2/tuto_paper_HMMspatial.jl` (`md"""` blocks, `#src`, `Pkg.activate("../../docs/")#src`).

1. **Setup.**
   - `using StochasticWeatherGenerators, StochasticWeatherGeneratorsSpaceTime, DataFrames, Dates, Random`, `using OptimizationOptimJL: LBFGS, NelderMead`, `using LineSearches: BackTracking`, CairoMakie.
   - `const FAST = get(ENV, "SWG_TUTO_FAST", "true") == "true"`.
2. **Data** (D54).
   - FULL: `files = pkgdir(StochasticWeatherGenerators, "weather_files")`; `ids` = the 27 STAIDs with ≤ 50 missing days, computed in the script from `read_stations(ECA(), all32, files; dates = (Date(1973), Date(2023, 12, 31)), stations_file = joinpath(files, "stations.txt"))`; then `coalesce.(RR, 0.0)` with a printed count per station.
   - FAST: `example_data(:france10_rr)` restricted to 1990-01-01…2019-12-31, with the same imputation if needed.
   - Text: why the first day becomes `past` (D8 = DP's `order = 1`).
3. **The model**: §2's `g22`. FAST lowers `Spatial(maxiter = 3)`, `maxiters = 2000`, `pooled_maxiters = 1000`, `PairwiseCensored(maxiters = 20)`.
4. **`swg = fit(obs, g22; solver = LBFGS(linesearch = BackTracking()), seed = 0, verbose = true)`**, with `@time`. A comment maps every DP step to its SWG piece (fit_real_data.jl:119-127).
5. **Read-outs** (§2.5), with plots:
   - R_k(t);
   - κ, σ, ξ, splice curves for one station;
   - `covariance` against distance at lags 0–3;
   - the transition curves.
6. **`sims = simulate(swg, years; nsim = FAST ? 5 : 50, seed = 1)`**: wet frequency, mean intensity, spell lengths (`pmf_spell`), the pairwise correlation of amounts in observations vs simulations.
7. **The 2×2 grid.** Fit `g11`, `g12` and `g21` on the same data (FAST only, or `#src` in FULL) and print `loglikelihood`/`likelihood_kind`.
8. **Persistence.** `save_generator`/`load_generator` round trip; the same simulation with the same seed.
9. **Parametric bootstrap replicate** (simulation_study.jl): `fit(<a simulated member as data>, spec(swg); seed = 2)`, `#src` in docs.

Run it top to bottom with `julia --project=docs` (FAST) and record the run time in the file header. A failure is reported, not worked around.

---

## 6. Commits and schedule

| Phase | Commits, in order (each with its tests green) | Runs in parallel with |
|---|---|---|
| A | **H1** `Reference: codepaper snapshot of david_proj (1f782e0 + working tree) and its environment`, then **B1** `Blocks 1.1 C1: API of spliced amounts, the spatial emission and the amount-dependence protocol`. B1 is the API freeze: every new type, constructor, validation, show and `==`; protocol stubs; exports; Project and CHANGELOG | H1 ∥ B1 |
| B | **H2** `Reference: codepaper fixtures` (driver, S0–S7, README, checksums)<br>**B2** `Blocks 1.1 C2: EGPD, Spliced, Seasonal and the rain_margins mirror` (units, M1–M2)<br>**B3** `Blocks 1.1 C3: learned spatial regimes`<br>**B4** `Blocks 1.1 C4: dry probability, amount dependence, PIT with ties`<br>**S1** `SpaceTime S1: package, GneitingMatern and the gaussian_field mirror` (after B1)<br>**S2** `SpaceTime S2: ConditionalField and PairwiseCensored` (after B4)<br>**R2** `RegimeHMM: likelihood kind of the instance` (after B1) | H2 ∥ B2–B4 ∥ S1 ∥ R2. S2 waits for B4 |
| C | **B5** `Blocks 1.1 C5: persistence, read-outs, codepaper equivalence tests` (after H2)<br>**S3** `SpaceTime S3: persistence, edge cases, codepaper equivalence tests` (after H2, S2)<br>**U1** `Umbrella: light codepaper names, SpaceTime in CI and TagBot`<br>**T1** `Tutorials: tuto_paper_rain_field` (after B5, S3, U1) | B5 ∥ S3 ∥ U1; T1 last |

**Exit criteria.**
- Every lib suite (Core, Blocks, RegimeHMM, WGEN, SpaceTime) and the umbrella suite is green with `-t 4`.
- §4.2 rows pass at their tolerances, with the M3 iteration count equal.
- Existing tests are unchanged except the two named in B.e.
- Aqua is clean, with no piracy (the EGPD `seasonal_family` method is on a Blocks type).
- No edit outside owned paths.
- CP, SPSM and SPSM5 untouched (`git -C <repo> status` unchanged).
- The tutorial runs in FAST mode.

---

### Critical Files for Implementation
- c:\Users\metivier\Dropbox\PC (2)\Documents\GitHub\HMM_Spatial_codepaper\Simulation_study_bootstrap\david_proj\gaussian_field.jl (working tree, mirrored by SpaceTime)
- c:\Users\metivier\Dropbox\PC (2)\Documents\GitHub\HMM_Spatial_codepaper\Simulation_study_bootstrap\david_proj\rain_margins.jl and fit_real_data.jl (mirrored by Blocks `src/amounts/rain_margins.jl` and `src/regimes/spatial.jl`)
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators\lib\StochasticWeatherGeneratorsBlocks\src\blocks\rain.jl, parts\occurrence.jl, regimes\fit.jl, persistence.jl (the wiring points)
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\SmoothPeriodicStatsModels\src\fit\distribution.jl and src\fit\smooth_hmm.jl:519-623 (the SmoothDistribution objective scale; the spatial EM with `rng`)
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators\docs\design\08-stage-b-plan.md (D1–D38 conventions this plan extends)
