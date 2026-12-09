# MSTWeatherGen in Julia: a model class of SWG on shared space-time code, with TVP seasonality

## Context

The author wants the MSTWeatherGen model (Obakrim, Benoit, Allard et al., SERRA 2025; R package
`GitHub\MSTWeatherGen`, commit 08f525e) inside StochasticWeatherGenerators (SWG), in pure Julia and in the style of
the package, without plots. The R code hard-codes a variable named "Precipitation", so it is not very flexible. The
port shares code with the space-time rain field of the codepaper model (SpaceTime library) instead of duplicating it.
The vignette becomes a tutorial that is not run, or only run very small.

**Decisions so far**
- Own model class, `fit(obs, MSTWeatherGen(...))`, in a new library.
- Weather types are given as a path (DATE, label); they are not learned.
- The R authors agreed to the port, which is written from the model and paper in SWG's style.
- Only meaningful math tests: no R installation, no golden fixtures from R.
- Fix code defects, keep modelling choices, and list every fix in the docs.
- **New (review of the first plan):**
  - Every seasonal quantity is a function of the period index n2t through TimeVaryingParameters (TVP): by user
    seasons, by month, or smooth daily (§3).
  - Each variable gets a margin option: R's nonparametric transform or a parametric family (§4).
  - The SAFRAN data are converted once to CSV and committed, so nothing needs R or RData.jl (§9).
  - The tutorial's weather types are saved to a file (§9).
- **Decided during the work:**
  - The margin wrapper is `ZeroInflated`, since Distributions exports `Censored`.
  - Φ₂ of the pairs where both values are censored is an option, `bivariate_cdf`:
    - `:genz`, Genz's quadrature, accurate to about 1e-15, is the default of MSTWeatherGen;
    - `:tsay_ke`, the approximation, stays the codepaper's default, so the codepaper path is unchanged.
  - The `Window(L)` transitions count across season boundaries. A (label, level) cell without days takes the
    label's fit over the year, as the margins do.
  - The smooth-logit transitions have no penalty for now.
  - `SampledPairs` takes `nstart`: k-means restarts, keeping the best.
  - Simulation can impose the label path through Core's `given = (regime = z,)`. The transitions are only needed to
    draw new paths.
  - `past` holds past observations only, in every model class.
    - Latent states (regimes, weather types) never come from `past`. Their first value is drawn from the law on
      day 1, the frequency of each regime at that period index, or imposed by `given`.
    - The date form of `past` is removed.
    - MSTWeatherGen uses no `past`. Its capability `given_without_past` lets `given` work without `past`.
  - At every change of cell (label, node), the latent state of the last M days is moved by the optimal transport
    map between the two cells' laws before the VAR step. This replaces the paper's carry-over (§7a). The latent
    state then has its cell's stationary law every day.
  - The simulation adds a nugget of 1e-8 to the diagonal of C(0) before it builds the factors and the maps. Without
    it, the dry type's singular rain covariance gave latent values up to 128 in the full tutorial.
  - The maps are precomputed in the fit, for every change of cell the transitions allow.
  - `MSTWeatherGen(...; switch = :carryover)` keeps the paper's carry-over, for comparison only. The default is
    `:transport`. With carry-over, no maps are built.
  - Every tutorial starts from observed `past`.
    - In the paper tutorials, WGEN of order 4 takes the one observed day before 1956; its 3 earlier days are drawn
      at each station's wet frequency.
    - The crop tutorial starts 1986 from the observed 31 December 1999 of its four stations, re-dated to
      1985-12-31, as the old date form did.
  - Blocks records `RainParams.amount_npooled`, the number of stations each cell was fitted on.
  - A `Parametric` site with fewer than two values of its own takes its shrinkage target θ₀ from its pooled values,
    with a warning.
  - `pooled_values` stays public, and `fit_rain_margins` gets no `pool` keyword.
  - The tutorial's smooth-season variant keeps LogNormal rain margins, since Gamma fails at 6 cells.
  - Dry cells borrow values from their nearest sites: `NearestSites(; min_values = 50, dry_fraction = 0.8,
    maxdist = Inf)`, shared with the Blocks amount parts.
    - It is MSTWeatherGen's default, for `Empirical` and `Parametric` margins.
    - It is off by default in Blocks.
    - `Parametric(F; shrinkage)` pulls each label's fit toward the site's fit over all labels.
  - The covariance fit takes `schedule = :stepwise` (R's alternation, the default) or `:joint` (the two start
    steps, then all parameters at once).
  - The fit warns when steps stop before converging. Only numerical errors score −Inf during the fit.
  - The tutorial sets rain ≤ 0.1 mm to 0, a common wet-day threshold that is also the data's resolution.
  - ν keeps no upper bound for now. The author will test on other data first.

**What the R model is.** For each season and weather type, a latent Gaussian field Z over (variable × site) with
unit variance. Each observation is Y = ψ(Z), a per-(season, type, variable, site) transform, with Y = 0 when Z is below
the threshold T = Φ⁻¹(f₀) for precipitation. The field has a multivariate Gneiting–Matérn space-time covariance, fitted
by a censored pairwise likelihood on sampled site pairs and short lags. The weather types follow a Markov chain whose
transitions are counted in a window around each day. Simulation is a regime-switching VAR(M) on the latent scale, with
matrices from the block Yule–Walker equations of the covariance.

**Latent state.** The weather types are computed before the model (PTA3 compression, then an mclust mixture, per
season) and held fixed as observed labels. There is no hidden-state inference; the only latent object is the field.

**Shared with the codepaper rain field** (`lib/StochasticWeatherGeneratorsSpaceTime/src`):
- the covariance family: the codepaper `GneitingMatern` is the one-variable case of the R covariance;
- the censored bivariate Gaussian terms and Tsay–Ke Φ₂ (`kernels.jl`, `gaussian_field.jl:194-254`);
- the block Yule–Walker regressions (`_regressions`, `gaussian_field.jl:40`);
- the latent transform Φ⁻¹(p₀ + (1 − p₀)F(y)) (`latent_field`, `gaussian_field.jl:147`).

---

## 1. Architecture

```text
lib/StochasticWeatherGeneratorsBlocks        1.1 → 1.2   Seasons implemented, season_basis (additive, season.jl only)
lib/StochasticWeatherGeneratorsSpaceTime     0.1 → 0.2   shared space-time code, made multivariate (additive)
lib/StochasticWeatherGeneratorsMSTWeatherGen 0.1.0 (new) the model class; deps Core, Blocks, SpaceTime, SPSM
```
- The new library follows the Lux layout of the other libraries (`[sources]`, `[workspace] projects = ["test"]`,
  LICENSE copy, Julia 1.12). It is added to the CI matrix and to the TagBot subdirs.
- Like SpaceTime (decision D53), the umbrella does **not** depend on it:
  `using StochasticWeatherGenerators, StochasticWeatherGeneratorsMSTWeatherGen`.
- No change to Core.
- Pure Julia: no GLM, Clustering or plotting packages. The logistic tail fit (2 parameters) and the k-means of the
  pair design (Lloyd's algorithm, a few lines) are written in place.
- **Precondition.** SWG has 41 modified and 4 untracked files that are not from this work: the d025421 sync, with
  `GibbsSampler`, the backtracking solver default and the Blocks shrinkage and starts. They touch the same SpaceTime
  and Blocks files. The WPs start once that work is committed by its owner. Agents never stage, revert or edit those
  files otherwise.

---

## 2. User-facing API

```julia
using StochasticWeatherGenerators, StochasticWeatherGeneratorsMSTWeatherGen
model = MSTWeatherGen(
    regimes     = weather_types,       # table (DATE, z), labels 1..K; nothing = one label
    season      = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11),  # default season of every part (§3)
    variables   = (RR = ZeroInflated(Empirical()),          # R's transform, zeros below the threshold
                   FF = Empirical(),
                   TX = Parametric(Normal; season = 2)), # or any family, smooth daily
    transitions = Window(30),          # the paper's window counts, or a season value
    estimator   = PairwiseCensored(pairs = SampledPairs(ncenters = 15, npartners = 15), maxlag = 1),
    order       = 1,                   # VAR order M (R: AR_lag)
    nodes       = 12)                  # period indices where smooth covariances are built for simulation
swg  = fit(obs, model; seed = 0)       # obs: table with DATE, STAID, coordinates and the variables
sims = simulate(swg, Date(1990):Date(2050, 12, 31); nsim = 10, seed = 1)
```
- **No hard-coded variable.** Any variable can be zero-inflated through `ZeroInflated(...)`. Names are free, and there is
  no "first variable" rule.
- **Labels are global.** A label is the same weather type all year. R-style types per season are labels that only
  occur in their season: with `Seasons`, their other cells are never visited.
- `past` is "not available in this version". The first M days are drawn from the stationary law of the first label.
- The likelihood kind is `:composite`.
- Read-outs:
  - `transitions(g)`, a K×K×366 array;
  - `covariance(g, k, t)`, the fitted structure of label k at period index t;
  - `marginal(g, v; label, station, t)`;
  - `parameters(g, k)`, the curves θ_k(t).

---

## 3. Seasonality through TVP, as a function of n2t

One vocabulary for every seasonal quantity. Blocks 1.2 implements its reserved `Seasons` and adds a public
`season_basis(season, T = 366)` that returns a TVP basis.

| `season` | Basis | Meaning |
|---|---|---|
| `0` | `ConstantBasis()` | one value all year |
| `Seasons(DJF = (12, 1, 2), …)` | `IndicatorBasis(season_of_index, names)` | constant within groups of months (R's seasons) |
| `Monthly()` | `IndicatorBasis(month_of_index, 1:12)` | constant within each month |
| `d ≥ 1` | `TrigBasis(366, d)` | smooth daily, Fourier degree d (the SWG/SPSM convention) |
| any TVP basis | itself | e.g. `CyclicBSplineBasis(366, 8)` |
| NamedTuple | one per parameter | e.g. only the ranges seasonal (as SPSM's `season`) |

Each part follows the model's `season` unless it is given its own:

| Part | Indicator or `0` | Smooth |
|---|---|---|
| Transitions (`transitions = season`) | counts per level: the exact fit of the indicator softmax | seasonal multinomial logit given the path: SPSM `multinomial_logit_nll` on `design_matrix(basis, 1:366)`, solved by `solve_unconstrained` (the HMM transition M-step) |
| Transitions (`Window(L)`, the default) | the paper's estimator, smooth daily and nonparametric: counts of consecutive days within ±L days on the cyclic calendar | same |
| `Empirical` margins | one table per (level, label, variable, site) | not available: use `Empirical(standardize = d)` with `season = 0` (below) |
| `Parametric(F)` margins and p₀ | SPSM `SmoothDistribution(F, 366; K, season = basis)` given `OneHot(z, K)` (closed form for p₀) | same, smooth |
| Covariance θ_k(t) | independent fits per (label, level): the design is block-diagonal, so this equals R's per-season fits | one fit per label of the coefficients β_k, with θ_k(t) = link⁻¹(B(t)β_k) through a TVP `ParamSpec` |

- **Links replace boxes.** Each covariance parameter has a TVP link: `LogLink` for ranges and smoothness,
  `IntervalLink` for A, B, C, w and the partial correlations. θ_k(t) is then inside its bounds for every t. The
  codepaper's box-constrained fit is untouched.
- **Cost.** With a smooth basis, the likelihood evaluates the covariance for each (pair geometry, variable pair, lag,
  period index). That is up to 366 times the constant case. `Seasons` is the fast route and the default; the docs
  give the counts.
- **Simulation of a smooth covariance.** The VAR factors are built at `nodes` evenly spaced period indices, and each
  day uses its nearest node. With indicator seasons, the nodes are the levels, so the factors are exact. Only the
  (label, node) cells that the transitions can visit are built. Memory is K × nodes × (M + 1) × (pD)² × 8 bytes,
  which `show` prints: about 80 MB at the vignette size (pD = 324, M = 1, K = 4, 12 nodes), against 60 MB for R's
  `bk`.
- **Persistence.** The season value is saved, not the basis, and the basis is rebuilt on load. An `IndicatorBasis`
  with a user function cannot be saved: `save_generator` raises an error that asks for `Seasons` or `Monthly()`.

---

## 4. Margins

**"Anamorphosis"** is the geostatistics term (Matheron; Chilès & Delfiner) for the map Y = ψ(Z) that turns a standard
Gaussian Z into the variable; its inverse is Z = Φ⁻¹(F(Y)). The R package builds ψ from the empirical cdf, under the
name "truncated ordered quantile normalization". Both options below are anamorphoses; they differ in how F is
estimated. The word is not a type name any more.

| Spec | F | Use |
|---|---|---|
| `Empirical(; standardize = nothing)` | R's nonparametric transform | `standardize = d` first removes a smooth daily mean and sd per site, fitted by SPSM `SmoothDistribution(Normal, 366; season = d)` over all labels; this replaces R's ±5-day moving averages. Non-censored variables only. |
| `Parametric(F; season = nothing)` | any family with an SPSM `seasonal_family` (Normal, Gamma, Weibull, LogNormal, EGPD, …) | `season = nothing` takes the model's season |
| `ZeroInflated(margin; lower = 0.0, season = nothing)` | atom p₀ = P(Y ≤ lower) plus `margin` on Y > lower | Z = Φ⁻¹(p₀ + (1 − p₀)F(y)), the shared `censored_latent`; the field is censored at T = Φ⁻¹(p₀) |

`Empirical` fits, per cell (paper eq. 12–16):
- the latent value is Φ⁻¹(f₀ + (1 − f₀)(r − ½)/n), with linear interpolation inside the data range;
- the logistic tails are fitted by a 2-parameter IRLS and extrapolated **with the same f₀ rescaling** as the
  interior;
- under `ZeroInflated`, cells with ≥ 80 % zeros pool their nearest sites until ≥ 50 positive values (R's rule);
- without `ZeroInflated`, zeros are ordinary values.

---

## 5. Shared code: SpaceTime 0.2.0

All changes are additive. **The codepaper path must stay bit-identical**: the existing tests, the codepaper
equivalence tests and the d025421 fixtures must pass unchanged.

1. **`MultivariateGneitingMatern <: Blocks.AbstractStructure`** (`multivariate.jl`). It is the R code's model
   (`Covariance_and_loglikelihood.R:39-106`), parametrized so that unit variance and validity hold by construction:
   - ψ(u; r, α) = 1 + (|u|/r)^{2α}
   - η_ij(u) = ψ(u; a₁, α₁)^β − A_iA_j ψ(u; a₂, α₂)^{−β}
   - κ_ij(u) = ψ(u; d₁, ε₁)^δ − B_iB_j ψ(u; d₂, ε₂)^{−δ}
   - τ_ij(u) = ψ(u; g₁, λ₁)^μ − C_iC_j ψ(u; g₂, λ₂)^{−μ}
   - S_ij(h, u) = n_ij M_{ν_ij}(h / (c_ij √η_ij)) / (η_ij κ_ij), with ν_ij = (ν_i + ν_j)/2,
     c_ij⁻² = (c_i⁻² + c_j⁻²)/2, and n_ij the normalization that makes S_ii(0, 0) = 1
   - T_ij(u) = √((1 − C_i²)(1 − C_j²)) / τ_ij(u)
   - **C_ij(h, u) = √(w_iw_j) R¹_ij T_ij(u) + √((1 − w_i)(1 − w_j)) R²_ij S_ij(h, u)**

   R¹ and R² are correlation matrices from canonical partial correlations. There are 15 shared temporal parameters,
   plus per variable c_i, ν_i, A_i, B_i, C_i and w_i. The docstring maps these names to R's (a1 … m, Ai, Bi, Ci, aii,
   nuii, beta1ij, rho2ij).
2. **Generic access:**
   - `nvariables(m)`;
   - `covariance(m, h, u, i, j)`; the existing `covariance(m, h, u)` is the case i = j = 1;
   - `lag_covariances(m, distances, M)`, which returns [C(0), …, C(M)], each (pD)×(pD), variable-major.
3. **Regressions from lag matrices:** `_regressions(Cs::Vector)`, which the existing one-sided method (forward
   sampler) and the two-sided one (`simulate_latent_field_gibbs`) call, with the same operations.
4. **Pair designs:**
   - `AllPairs(; maxdist)` wraps `_near_pairs`; it is the codepaper default.
   - `SampledPairs(; ncenters = 15, npartners = 15, scale = 100.0)` is new (paper eq. 17–18). The centres are the
     sites nearest to k-means centroids of the coordinates. The partners are drawn without replacement with weight
     1/((h/scale)² + 1), h in km, from the fit RNG stream.
   - Pairs are expanded to (variable, site) items as `_near_pairs` does for sites.
5. **One pairwise accumulator.** The chunked, threaded sum takes:
   - items instead of sites;
   - per-(item, day) thresholds;
   - a per-day parameter index (level or period index), for TVP;
   - an optional "keep" filter on the two days;
   - a pair kernel, chosen by `given`:
     - `given = :occurrence`: the existing conditional kernel (codepaper);
     - `given = :none`: the new `pair_loglikelihood_censored`, the unconditional terms. Both observed: log φ₂. One
       censored: log φ(z) + log Φ((T − ρz)/√(1 − ρ²)). Both censored: log Φ₂(T₁, T₂; ρ) (Tsay–Ke).
6. **Shared latent transform:** `censored_latent(F, p₀)` and its inverse. `latent_field` and `rain_amounts` call
   them (bit-identical), and so do MST's margins.

---

## 6. The MSTWeatherGen library

Files: `types.jl`, `labels.jl`, `transitions.jl`, `margins.jl` (Empirical, Parametric, ZeroInflated), `standardize.jl`,
`covariance_fit.jl`, `fit.jl`, `simulate.jl`, `persistence.jl`, `show.jl`.

**Fit** (`fit_generator`):
1. **Checks.** The data must be complete with coordinates, and the path must cover the data with one label per day.
   `Seasons` groups must cover each month once. With a smooth season, every label must occur in every month. Errors
   name the dates, months or labels and give the fix.
2. **Transitions**, as in §3. A row without counts falls back to the label frequencies of the next day's window or
   level. The result is a `Blocks.FittedRegimes` (`hmm = nothing`), so simulation reuses
   `Blocks.simulate_regimes!`. The path is parsed by Blocks' `_path_columns` (DATE + z).
3. **Margins**, then the latent field Z (NaN where censored) and the thresholds T per (item, day).
4. **Covariance per label** by the censored pairwise likelihood:
   - lag pairs are kept only when **both days have the label** (§7, point c);
   - each day uses its own thresholds;
   - θ is that of the later day's period index.

   R's stepwise schedule is kept, in link space:
   - a per-variable Matérn start (c_i, ν_i) at lag 0;
   - a "spatial" step at lag 0: {w, R¹, R², C, c, ν};
   - twice: a "temporal" step on all lags {15 shared, A, B, C}, then the spatial step.

   Each step uses LBFGS with ForwardDiff and is deterministic. `solver` and `maxiters` are keywords.

**Simulate** (`simulate_member!`):
1. Draw the label path.
2. Draw the first M days from the stationary law of the first (label, node).
3. Then Z(t) = Σ_m B_{k,ν(t),m} Z(t − m) + L_{k,ν(t)} ε, where ν(t) is the node of the day. B and L come from
   `_regressions(lag_covariances(...))` per (label, node), built once and cached (read-only, thread-safe). The latent
   state continues across label and season changes, with no repeated day.
4. Apply ψ per (label, variable, site, t): 0 at or below T under `ZeroInflated`. Undo the standardization.

**Persistence.** Register every type and save the parameters, the margins (compact typed arrays) and the
transitions. The VAR factors are rebuilt on load.

---

## 7. Are their likelihood and simulation sound? (against `david_proj/CHANGES.md` §6–8)

**The codepaper critique does not carry over.** CHANGES.md finds two faults in the codepaper's conditional field.
Both come from conditioning the field on occurrences **drawn by another model**, the HMM:
- the forward simulator drops G_n, the coming days' occurrences (§6.2);
- the pairwise likelihood drops G_ab, the other occurrences, which biases the temporal parameters (§6.4).

MSTWeatherGen has no occurrence model: a zero is the field below its threshold. So:
- **Likelihood: sound.** Each censored term is the exact bivariate law of the pair under the model, given the labels.
  Its score has mean zero, so the estimator is consistent (composite likelihood theory, Varin, Reid & Firth 2011).
  This is exactly the case CHANGES.md §6.4 calls exact: "if the field itself drew the occurrences … f_θ is the pair's
  law". Sampled pairs and short lags cost efficiency, not bias. Standard errors would need the Godambe sandwich;
  neither R nor the port gives them.
- **Simulation: sound within a run of one label.** The field is unconditional given the labels, so drawing day by
  day is exact: there is no G_n, and no Gibbs sweeps are needed. For a run longer than M days, the Yule–Walker VAR
  reproduces C_k(h, u) exactly for u ≤ M, across variables and sites. Beyond M it extends C_k by the Markov memory
  cut (CHANGES.md §6.1). The fit uses lags ≤ `maxlag`, so `order ≥ maxlag` reproduces everything fitted; the port
  warns otherwise.

**Where it is weaker:**
- **(a) Switches.** After a switch from label k′ to k (M = 1), the latent covariance is
  C_k(0) + B_k(C_{k′}(0) − C_k(0))B_kᵀ, not C_k(0). It returns to C_k(0) geometrically, through B_k^j. The margins
  assume unit variance, so quantiles are slightly off for a few days after each switch. A node change with smooth
  seasons is a smaller switch of the same kind. This is inherent to the paper's scheme: it is kept, the docs give
  the formula, and a test measures it. A variance correction is possible later.
- **(b) The labels come from the data.** The weather types are clusters of the same variables (R), or here a
  decoded rain HMM. Given its label, the field is therefore not Gaussian. The per-label margins absorb the marginal
  effect, and the dependence fitted is the within-label one. The parameters are pseudo-true values of the working
  model: fine for a generator, but the consistency above holds for that working model.
- **(c) Lag pairs across a switch.** R scores them with C_k(u), a covariance the simulator never produces there. The
  port keeps only same-label lag pairs, so the fitted C_k(u) is what the VAR reproduces within runs.
- **(d) R's implementation breaks the exactness.** It drops the zeros of every variable, uses the thresholds of the
  wrong type on lag pairs, and moment-matches ρ⁽²⁾ with the zeros as 0. All three are fixed (§8).
- **(e) Tsay–Ke Φ₂** for both-censored pairs is an approximation, shared with the codepaper. Tests bound its error
  against quadrature.

**Verdict.** In MSTWeatherGen the fit and the simulator target the same model, unlike the codepaper's conditional
field. The shared accumulator keeps both kernels: `given = :none` for MST, and `given = :occurrence` for the
codepaper, with its documented bias. A later correction such as CHANGES.md §8.2 would land in one place.

---

## 8. Defects of the R code that the port fixes (listed on the docs page)

| R defect (file:line at 08f525e) | Port |
|---|---|
| DJF windows: `factor(substr(dates,6,11))` sorts MM-DD alphabetically (`Weather_types.R:236`), and `scale_data` smooths in first-appearance order (`Transformation.R:286,306-311`): Feb 29 neighbours Dec 1, and Dec 31 is not next to Jan 1 | cyclic 366-day calendar |
| Transitions are counted between non-consecutive days of a calendar year, e.g. Feb 28 → Dec 1 (`Weather_types.R:201-208`) | consecutive days only |
| Transitions are looked up by exact training date; any other date uses the last training date (`Weather_types.R:297-305`) | by period index |
| At each season change, the first M days repeat the previous season's last latent days, reversed when M ≥ 2 (`Simulation_helper_functions.R:144-146`, `MSTWeatherGen.R:317`) | continuous VAR |
| `by_season = FALSE` cannot simulate: `parm$wt` is NULL (`MSTWeatherGen.R:147-150`) | `season = 0` is ordinary |
| Exact zeros of **every** variable are dropped from the transform and the likelihood (`Transformation.R:107-114,412`; `Covariance_and_loglikelihood.R:551-554`); the vignette data has 52 site-days with TX = 0.0 °C | zeros special only under `ZeroInflated` |
| Tail extrapolation lacks the f₀ rescaling of the interior (`Transformation.R:193-215,243-258` vs `:33`) | same rescaling |
| Unit variance not enforced: `nearPD(cr − ax)` may change the diagonal, and nothing bounds β1_ii ≤ 1 − C_i² (`Covariance_and_loglikelihood.R:219`) | by parametrization |
| ρ⁽²⁾ moment-matched to correlations pooled over all types, with zeros as 0 (`GRF_helper_functions.R:679-683,699`) | R² by pairwise likelihood per label |
| Lag pairs use the thresholds of type k for the earlier day, whatever its type (`GRF_helper_functions.R:405`) | each day's own thresholds |
| Random penalty `abs(rnorm(1))*1e20` (`Covariance_and_loglikelihood.R:534,589`); Nelder–Mead with 100 iterations on about 40 parameters | deterministic, links, AD |
| `loglik_spatial`: an `else if` chain (one case only), threshold 0 instead of T, no `log` in the both-censored term (`:644-652`) | full censored terms |
| Initial draw `chol(cov0) %*% z` uses the upper factor; burn-in reads `wt[1:20]`; `(M+1):num_steps` counts down for short segments (`Simulation_helper_functions.R:149,176-184`) | stationary start |
| AR fallback: `$bk$Bk` partially matches `Bk_0`; j = 0 and K + 1 out of range (`:111-117`) | no fallback needed |
| Transform fallback: `order(...)` gives ranks, `next` in a `while` loops forever, `fit$coefficients` is `coef` (`Transformation.R:417-431,475-477`) | not needed |
| Transition rows with no successor are 0/0 = NaN (`Weather_types.R:211`) | fallback row |
| `names_weather_types` is ignored by the clustering (`Weather_types.R:77`) | types are given |
| `names[1]` is renamed "Precipitation" (`MSTWeatherGen.R:60-61`); seasons must be named s1..s9 (`Simulation_helper_functions.R:311`); `filter_season_data` reorders data but not dates (`Other_helper_functions.R:127`) | free names |

**Modelling choices kept** (documented):
- weather types common to the domain;
- the code's covariance form rather than the paper's printed one (appendix);
- symmetric cross-covariances;
- stepwise estimation and the sampled pair design;
- the regime-switching VAR (§7a).

---

## 9. Data and weather types (committed once)

`assets/mstweathergen/`:
- **`safran.csv`** holds the full R data set, 2011-01-01 to 2021-12-31: 4018 days × 108 SAFRAN cells, 433,944 rows,
  about 12 MB.
  - Columns `DATE,STAID,RR,FF,TX`: precipitation in mm/day, wind in m/s, maximum temperature in °C.
  - The values have one decimal, as stored, so the conversion is exact. There are no missing values.
- **`stations.csv`** has the columns `STAID,LON,LAT`, with the SAFRAN cell ids from the array's dimnames.
- **`convert_safran.R`** is the conversion, in base R only (`load` + `write.csv`), run once and kept for provenance.
- **`weather_types.csv`** (DATE, z) is the tutorial's path. **`make_weather_types.jl`** makes it once:
  - it fits SWG's rain-occurrence HMM (`Regimes(K = 4, season = 1)`) on RR > 0 at the 108 cells, 2011–2021;
  - it decodes the Viterbi path and writes it.

  Its K = 4 labels occur all year, so they work with any season.
- **`README.md`** gives the source (MSTWeatherGen 08f525e, SAFRAN by Météo-France), the units, the row counts and
  the SHA-256 of each file. The author confirmed that the SAFRAN extract may be redistributed in SWG (it already ships
  in the GPL R package).
- The files read with CSV.jl, as in the other tutorials, or with the standard library's `DelimitedFiles.readdlm`.

---

## 10. Work packages (local commits on SWG branch `evolution`, plan-executor agents, in order)

First copy this plan to `SWG/docs/design/11-mstweathergen-plan.md`. All WPs wait for the precondition of §1.

1. **WP-A, assets** (§9). It is independent and can run first. Exit: the files and the README with their checksums;
   both readers load `safran.csv` to the same values.
2. **WP-B, Blocks 1.2.0:**
   - `Seasons` implemented, with keyword and NamedTuple constructors, months validated, and DJF wrapping;
   - `season_of_index`;
   - public `season_basis`;
   - persistence and `show`.

   The other blocks keep their own `season` checks. Exit: Blocks tests pass.
3. **WP-S, SpaceTime 0.2.0** (§5). Exit: the existing tests, the codepaper and d025421 equivalence tests pass
   unchanged, plus the new tests of §11.
4. **WP-M, MSTWeatherGen 0.1.0** (§2–4, §6), with Project, CI and TagBot entries. Exit: the §11 tests.
5. **WP-D, docs and tutorial:**
   - `examples/v2/tuto_mstweathergen.jl` follows the vignette, reading `assets/mstweathergen`:
     - 3 variables RR, FF, TX; 108 sites; 2018–2021;
     - DJF/MAM/JJA/SON, standardization, `maxiters = 100`, `maxlag = 1`, 3 × 3 pairs, order 1;
     - no plots, a few printed statistics instead (monthly means, wet frequency, spell lengths);
     - a closing section shows the smooth-daily variant (`season = 1`, `Parametric` margins).
   - `docs/make.jl` converts it with plain `julia` fences, so Documenter does not run it. `SWG_TUTO_SMALL=true` runs
     a very small case: 12 sites, 1 year.
   - A models page (the model, the R defects, §7), an API page and nav entries.

   Exit: the docs FAST build passes.

---

## 11. Verification (math and edges; no R)

- **Seasons and bases:**
  - every month belongs to one group, or an error is raised; DJF wraps; Feb 29 (t = 60) is in February's group;
  - `Monthly()` equals `month_of_index`; an Int gives `TrigBasis`.
- **Indicator equivalences:**
  - the joint TVP covariance fit with an `IndicatorBasis` equals the separate per-level fits;
  - the softmax transition fit with an `IndicatorBasis` equals the count frequencies.
- **Structure:**
  - the full (variable × site × lag) covariance matrix is PSD on random sites, lags and parameters;
  - C_ii(0, 0) = 1, and the matrix is symmetric;
  - with one variable, A = B = C = 0 and w = 0, it equals the codepaper `GneitingMatern`;
  - θ_k(t) lies within its bounds for every t (links).
- **Pair likelihood:**
  - each unconditional term matches quadrature, including ρ → ±1, extreme thresholds and one-sided censoring;
  - the accumulator matches a brute-force sum;
  - same-label lag filtering works;
  - the result does not depend on the thread count.
- **Margins:**
  - `Empirical`:
    - forward and inverse agree, with ties;
    - the tails are continuous and monotone at the ends of the data range;
    - P(Y = 0) = f₀, and beyond the maximum P(Y > y) = (1 − f₀)(1 − F(y));
    - pooling works;
    - constant data and a `ZeroInflated` variable without zeros are handled.
  - `Parametric`:
    - the PIT is uniform on data simulated from known curves;
    - p₀ is recovered.
  - Standardization: a known smooth mean and sd are recovered.
- **Calendar:**
  - Dec 31 and Jan 1 are neighbours, and no transition is counted across a gap;
  - empty rows and labels absent from a window or level are handled;
  - simulating years outside the training period keeps the seasonal transitions.
- **VAR:**
  - within runs, the latent autocovariances match C(0..M) within Monte Carlo error;
  - after a switch, the variance matches C_k(0) + B_k(C_{k′}(0) − C_k(0))B_kᵀ (§7a);
  - M = 2 uses the lags in the right order, and segments shorter than M work;
  - nodes: only visited cells are built, and with indicator seasons the factors are exact.
- **End to end**, on small synthetic data with `Seasons`, `Monthly()` and `season = 1`:
  - fit and simulate run, and the wet frequency and quantiles per (season, site) are within Monte Carlo error;
  - the same seed gives the same output, whatever the thread count;
  - save and load give the same simulation;
  - errors are raised for a path that does not cover the data, for bad `Seasons`, for a label absent in some month
    with a smooth season, and for `past`.
- **Commands:**
  - `julia --project=lib/StochasticWeatherGeneratorsSpaceTime -t 4 -e "using Pkg; Pkg.test()"`
  - the same for Blocks and for the new library
  - `SWG_DOCS_FAST=true julia --project=docs docs/make.jl`

---

## Appendix: is the covariance valid?

- **Valid.** Write the space-time cross-spectrum in space as a Gamma mixture. The R code's C_ij(h, u) is then a valid
  cross-covariance in 2-D space whenever ρ⁽²⁾ and β⁽¹⁾ are PSD. The reason:
  - η_ij(u) = [ψ₁^c − 1] + [1 − A_iA_j ψ₂^{−c}];
  - e^{−λη_ij(u)} is a valid matrix function of u, because the first bracket is a variogram and the exponential of the
    second expands into rank-one PSD terms;
  - the same argument covers the 1/κ and 1/τ factors.

  With TVP, validity holds at each t because θ_k(t) stays in the parameter space.
- **Not the paper's printed form.** The paper (eq. 7–10) has an exponential regional term and divides by
  (η + 1)^{d/2}; the code has a generalized-Cauchy regional term and divides by η. Both forms are valid, and the port
  follows the code.
- **Smaller deviations from the paper:**
  - the code's window is about ±15 days, not L = 30; the port uses `Window(30)`, as in the paper;
  - the pair-sampling weights are computed in degrees, not distance; the port uses km with `scale`.
