# Stage B implementation plan: SWG 2.0 (Blocks, RegimeHMM, WGEN, umbrella, tutorials)

This plan is ready for Sonnet-class agents to execute. Every type, signature, algorithm and test is fixed below; agents should not redesign anything. Where this plan says "decision Dn", 00-plan was silent, and the reason is given in §1.

It covers the author's `penalty` addendum (Dn 30–33), and lists the code defects being fixed and where (§7).

---

## 0. Ground rules, schedule, path ownership

**Repo rules (all agents)**
- Repo is `SWG = c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators`, branch `evolution`. Local commits only: no push, no registration.
- **Stage files with explicit paths only.** Never use `git add -A`, `git add .`, `git stash`, or `git checkout -- <path>`. The author has an uncommitted edit in `examples/tuto_add_station_variable.jl`, line 242 (`;` added). **Never touch, stage or revert that file.**
- Do not edit `lib/StochasticWeatherGeneratorsCore`. The only exception is a Core bug blocking you: fix it as its own commit `Core: <fix>` with a test.
- Do not edit `test/reference/make_legacy.jl` or `test/reference/fixtures/*`. The one allowed addition is WP-W's new files (§4.6).
- **Getting UUIDs.** Copy them from `test/reference/Manifest.toml`, `lib/StochasticWeatherGeneratorsCore/Project.toml` or `Pkg`. Never invent one, except the three new packages, which are pre-assigned here. Before use, check with `Pkg.Registry` that they are not in General.
  - Blocks: `5d2e8c4a-7b13-4f6e-a9d2-3c81f0b6e7a4`
  - RegimeHMM: `b17f4e92-3a6c-4d85-8e0b-9c2d71a5f6e3`
  - WGEN: `e4a9c360-12d8-4b7f-b5e1-6f03d8a2c9b7`
- **SPSM 4.2 is unregistered**, so every project that resolves SPSM lists the sibling checkout in `[sources]`:

  | Project | `[sources]` path to SPSM |
  |---|---|
  | `lib/X/Project.toml` | `"../../../SmoothPeriodicStatsModels"` |
  | `lib/X/test/Project.toml` | `"../../../../SmoothPeriodicStatsModels"` |
  | root `Project.toml` | `"../SmoothPeriodicStatsModels"` |
  | root `test/` and `docs/` | `"../../SmoothPeriodicStatsModels"` |

  - Every test env also lists **all** sibling libraries by path. Do not rely on `[sources]` of dependencies being followed.
  - Every `lib/X` copies Core's layout: `.gitignore` (Manifest), `LICENSE` (copy of the root one), `README.md`, `CHANGELOG.md`, `[workspace] projects = ["test"]`.
- Run tests with `julia --project=lib/X -t 4 -e "using Pkg; Pkg.test()"` (PowerShell or Git Bash).

**Schedule and parallelism**

| Phase | Work | Runs in parallel with |
|---|---|---|
| 1 | WP-B commit **B1** (API freeze: every type, signature and stub) | nothing |
| 2 | WP-B B2–B7 | WP-W (Blocks stub files + WGEN lib), WP-R (preset code), WP-U-a (readers, pretrained, module skeleton), WP-T (drafting scripts) |
| 3 | End-to-end tests of WP-R, WP-W, WP-U-b, WP-T | each other. They start after the commit with subject prefix `Blocks B7:` |
| 4 | WP-U-final (legacy deletion) | nothing. Only after every L1/L2/L3 test of Blocks, RegimeHMM and WGEN passes |

All agents share one working tree. Each agent edits only the paths it owns:

| WP | Owns |
|---|---|
| WP-B | `lib/StochasticWeatherGeneratorsBlocks/**`, except the three files owned by WP-W |
| WP-W | `lib/StochasticWeatherGeneratorsWGEN/**`, `lib/StochasticWeatherGeneratorsBlocks/src/parts/occurrence_monthly.jl`, `lib/StochasticWeatherGeneratorsBlocks/src/dependence/moment_matching.jl`, `lib/StochasticWeatherGeneratorsBlocks/test/monthly.jl`, `test/reference/make_wgen_omega.jl`, `test/reference/fixtures/wgen_omega_ref.json`, `test/reference/fixtures/checksums_wgen_omega.json` |
| WP-R | `lib/StochasticWeatherGeneratorsRegimeHMM/**` |
| WP-U | root `Project.toml`, `src/**`, `ext/**`, `test/runtests.jl`, `test/Project.toml`, `test/data/**`, `docs/Project.toml` (only `[sources]` and compat) |
| WP-T | `examples/v2/**` |

If a test fails because another agent's uncommitted work is half-done, wait and rerun. Do not edit their files.

---

## 1. Decisions not in 00-plan

| # | Decision | Reason |
|---|---|---|
| D1 | Blocks deps: Core, SPSM, Distributions, NearestCorrelationMatrix, plus LinearAlgebra, Random, Statistics, Dates, StatsAPI, StatsBase (`corspearman`), LogExpFunctions (`logistic`) | bit-exact ports of legacy formulas |
| D2 | Every SPSM call goes through `src/spsm.jl`. It holds verbatim ports of `_ar1_init`, `mix_ini` (as `_mix_ini`), `ρₜ`/`polynomial_trigo` (as `_rho_t`). Use `coef(m)`, not `parameters(m)` | SPSM 4.2 does not ship them; 5.0 removes `ρₜ` and `parameters`; one-file cutover in P7 |
| D3 | New abstract type `AbstractProductClass <: AbstractGenerator` with one required method `product(alg)::ProductGenerator`. ProductGenerator, RegimeHMM and WGEN subtype it and inherit fit, simulate, readouts and persistence | one engine; WGEN lowering; third parties can build classes on Blocks |
| D4 | Block-level context is named `BlockSimContext`, wrapping Core's `SimContext` | avoids a name clash with the public `Core.SimContext` |
| D5 | `Occurrence` and `Mixture` are *parts* (`AbstractPart`), not blocks; `Rain` is the block | outputs belong to the variable |
| D6 | `Occurrence(from = :regimes \| :data)`. `:regimes` (default) reuses the regime emission when it covers exactly these stations (as a set; rows reordered) with the same memory and season; otherwise it refits given ẑ with an info line. `:data` always refits | 00-plan semantics, made explicit |
| D7 | Fit day-set F of Rain (occurrence **and** amounts): all window days when `past` has ≥ `memory` complete days, else days `memory+1:N`, with the first `memory` days as `Y_past`. The rain copula uses all window days | reproduces `fit_mle_RO` (`fit_mle_rain.jl:39-46`), `fit_mle_RR` (`:68`) and `cor_RR`, and tuto_paper when `past` = 1955-12-31 |
| D8 | Learned regimes without `past`: the effective window starts at day `memory+1`. Days `1:memory` become `past` for every block (info line) | ẑ is undefined on the `Y_past` days |
| D9 | AR(1) fits pass `past = (; Y = [y₀])` when a complete past day exists (adds the transition into y₁); residual n = 1 then exists | §3 "days before the window serve as past"; no past gives exactly legacy |
| D10 | Regime with zero weight (or < 2 obs) for a block at a station: `@warn` naming block, station and regime, then copy the pooled fit (all days, K = 1) into that regime | Verification edge case; legacy silently mislabels (fit_TN) or crashes |
| D11 | Copula pair with < 2 joint observations or a NaN rank correlation: impute 0.0 with `@warn`, then `nearest_cor!` on all K matrices (legacy behaviour when nothing is missing) | legacy left `missing` and the sampler failed |
| D12 | The correlation stored and used is `cov2cor(Σ)` | Copulas 1.0.1 `GaussianCopula` calls `make_cor!` (checked), so legacy used the correlation |
| D13 | Gaussian factor F with F Fᵀ = C: `cholesky(Symmetric(C); check = false)`; if not successful, `V*Diagonal(sqrt.(max.(λ, 0)))` from `eigen`. Computed eagerly at fit and at load | thread-safe, \|ρ\| → 1 edge, §4.1 "one read-only cached factor" |
| D14 | `independent = :last` sentinel, resolved to `(K,)` once K is known. `Rain()` default copula is `MultisiteGaussian(by = :regime, estimator = PairwiseRank(), independent = :last)`. An explicit `MultisiteGaussian(...)` defaults to `independent = ()` | K unknown at spec time |
| D15 | Burn-in start of AR(1): `y₀ = μ/(1-ρ) + σ/√(1-ρ²)·ε₀` at (z₁, t₁), ε₀ = F_{z₁} ξ | fixes "y₁ reads σ[1,1] whatever z₁" |
| D16 | First regime: with `past::Date` d, z₁ ~ A[ẑ(d), :, t(d)], with t(d) = `period_index(cal, d)`. Otherwise z₁ ~ `clim[:, t₁]`, the frequency of the stored path at period index t₁ (fallback: overall frequency) | a table `past` carries no regime; pretrained `a` is degenerate |
| D17 | `past = Date(d)`: the state at the end of training day d, whatever the simulated dates. It needs `ProductParams.training`, which is **not persisted** (clear error after `load_generator`) | §3 "pulled from the training data"; JSON size |
| D18 | Missing occurrence lags (past shorter than memory) are drawn Bernoulli(p̄ₛ), p̄ₛ being the station's wet frequency over F, stored in θ. No past at all means zero lags (legacy default) | §3 "short lags drawn from the fitted conditional" |
| D19 | `order_by = :wetness` relabels learned regimes after Baum-Welch by decreasing mean over (s, t) of p[k, s, h = 1, t], with the exact θᴬ re-referencing of §2.7. Frozen and external regimes are never relabelled | keeps regime K driest, which `independent = (K,)` assumes |
| D20 | `Regimes()` defaults are tuto_paper's: `init = SliceEM([-12,-7,0,6,13], 1, 0.8)`, `em = (maxiter = 10_000, tol = 1e-3, robust = true)`, `ref_station = 1` | defaults reproduce legacy |
| D21 | `season` accepts an Int, a NamedTuple of Ints, or `Monthly()` (closed-form occurrence tables only). `Seasons(...)` and SPSM basis objects raise "not available in this version" | launch = today's combinations |
| D22 | Dependence `by ∈ (:regime, :month, :pooled)`; `(:regime, :season_node)` is reserved. Occurrence copula only with `season = Monthly()`, K = 1, `by = :month`, `MomentMatching` | today's WGEN |
| D23 | WGEN occurrence output is variable `:RO`, valued 0.0/1.0 | Core buffers are floats |
| D24 | Likelihood bookkeeping (see the list below) | IFM; one N for the total |
| D25 | Errors: `TN ≥ TX` on a fit day raises an `ArgumentError` listing the first 3 (station, date, TX, TN) and the fix; `RR < 0` raises | Gamma logpdf(0) breaks the fit |
| D26 | `MomentMatching`: common random numbers Z = `randn(rng, 2, nsim)` per (month, pair), drawn in legacy loop order; bisection 60 iterations or width < 1e-8; no sign change → warn and keep the endpoint with the smaller \|f\| | §5 |
| D27 | The umbrella adds deps Distributions (re-exports), JSON (pretrained), DataFrames and DataFramesMeta (legacy readers), Dates, Random. Legacy data utilities stay **`public`, not exported** (except plot functions) | 00-plan's dep table omits them; export count ≈ 60 |
| D28 | `read_stations(MeteoFrance(), …)` throws "disabled (data.gouv.fr API changed in 2024)" | legacy code is commented out |
| D29 | Name clash: SPSM 4.2 exports `AR1`. With `using StochasticWeatherGenerators, SmoothPeriodicStatsModels`, `AR1` is ambiguous until SPSM 5.0 (where it is public-only). The test marks this `@test_broken`; tutorials do not `using SmoothPeriodicStatsModels` except the spatial one, which writes `StochasticWeatherGenerators.AR1()` | cannot be fixed without piracy |
| D30 | `penalty = nothing` field on Occurrence, Mixture, Variable, Difference and Regimes, passed to SPSM only when non-`nothing` (`_pen(p) = p === nothing ? (;) : (; penalty = p)`) | WP-B does not wait for SPSM's penalty work |
| D31 | Penalty and Monthly closed-form tables: not available. The Difference coupling ρ(t) is never penalized (only the Gamma marginal) | addendum: SPSM fits only |
| D32 | Persisting a penalty: `RidgePenalty` and `DifferencePenalty` are encoded as tagged NamedTuples; any other value makes `save_generator` throw `ArgumentError("a user penalty function cannot be saved; …")` | addendum |
| D33 | `aic`/`aicc`/`bic` and `bic(g; by = :block)` throw when any block or the regimes are penalized; a K range with penalized `Regimes` throws at resolve | addendum, plus K selection uses BIC |
| D34 | Amount quantile: specialised safeguarded Newton–bisection for `MixtureModel` of Exponentials (tol 1e-13 relative), with `Distributions.quantile` as the fallback; u clamped to [nextfloat(0), prevfloat(1)] | Distributions' generic mixture quantile is too slow for the 37 × 50 y × 300 budget |
| D35 | Budget target (P4 exit): 37 synthetic stations, frozen K = 4, 50 years × 300 members with `sink` on 4 threads: ≤ 15 min, `Sys.maxrss()` ≤ 3 GB | 00-plan gives no numbers |
| D36 | `pretrained(name)` returns a `FrozenRegimes`; `Regimes(::FrozenRegimes)` is the identity | `Regimes(pretrained(:…))` must work; avoids building a fake FitInfo |
| D37 | `FitInfo.history` is a plain NamedTuple (§2.11); SPSM `FitHistory` objects are never stored | Core persists FitInfo |
| D38 | Optimizer version pins in lib test envs: `Optim = "~2.3.2"`, `OptimizationOptimJL = "~0.4.23"`, `Optimization = "~5.9.1"`, `LineSearches = "~7.8.2"`. If the resolve fails, relax to minor and note it in CHANGELOG | L1 at 1e-6/1e-4 against fixtures made with these |

Likelihood bookkeeping (D24):
- Block log-likelihoods cover **margins only**. Copula and coupling parameters are not counted in `dof`.
- Total log-likelihood = (learned) Stage-1 Baum-Welch log-likelihood + the log-likelihoods of blocks not owned by Stage 1.
- `nobs(g)` = number of days in the effective window.
- `bic(g; by = :block)` uses each block's own nobs.

---

## 2. WP-B: `lib/StochasticWeatherGeneratorsBlocks` 1.0.0

### 2.1 Project.toml
```toml
name = "StochasticWeatherGeneratorsBlocks"
uuid = "5d2e8c4a-7b13-4f6e-a9d2-3c81f0b6e7a4"
version = "1.0.0"
authors = ["David Métivier <david.metivier@inrae.fr>"]
[workspace]
projects = ["test"]
[deps]  # Dates Distributions LinearAlgebra LogExpFunctions NearestCorrelationMatrix Random SmoothPeriodicStatsModels Statistics StatsAPI StatsBase StochasticWeatherGeneratorsCore
[sources]
StochasticWeatherGeneratorsCore = {path = "../StochasticWeatherGeneratorsCore"}
SmoothPeriodicStatsModels = {path = "../../../SmoothPeriodicStatsModels"}
[compat]  # Dates/LinearAlgebra/Random/Statistics "1.11", Distributions "0.25", LogExpFunctions "0.3", NearestCorrelationMatrix "1", SmoothPeriodicStatsModels "4.2", StatsAPI "1.7", StatsBase "0.34", StochasticWeatherGeneratorsCore "1", julia "1.12"
```

`test/Project.toml`:
- deps: Aqua, CSV, Dates, Distributions, JSON, LineSearches, LinearAlgebra, Optim, Optimization, OptimizationOptimJL, Random, SimpleNonlinearSolve, SmoothPeriodicStatsModels, Statistics, StochasticWeatherGeneratorsBlocks, StochasticWeatherGeneratorsCore, Tables, Test.
- `[sources]`: Blocks `".."`, Core `"../../StochasticWeatherGeneratorsCore"`, SPSM `"../../../../SmoothPeriodicStatsModels"`.
- compat: pins of D38.

### 2.2 Files

| File | Content |
|---|---|
| `src/StochasticWeatherGeneratorsBlocks.jl` | `using`/`import` lines, exports, `public`, the includes in the order of this table, `__init__() = _register_types()` |
| `src/spsm.jl` | SPSM wrappers and ports (D2) |
| `src/season.jl` | `Monthly`, `Seasons`, `_bases`, `month_of_index` |
| `src/reserved.jl` | `not_available`, `latent_past`, `FactorCache`, `marginal`, `pit`, `register_family`, capability keys |
| `src/protocol.jl` | `AbstractBlock`, `AbstractPart`, scopes, traits, `FitContext`, `BlockSimContext`, `BlockOutput`, protocol functions |
| `src/dependence/types.jl` | dependence, structure and estimator types; `GaussianDependenceParams`; `cov!`, `draw!`, `fit_dependence`, `factor` |
| `src/dependence/pairwise_rank.jl` | `PairwiseRank` |
| `src/dependence/pearson.jl` | `PearsonResiduals` |
| `src/dependence/moment_matching.jl` | **WP-W**. B1 ships the stub `fit_dependence(::MultisiteGaussian, ::MomentMatching, args...; kw...) = not_available("MomentMatching (WP-W)")` |
| `src/regimes/types.jl` | `NoRegimes`, `Regimes`, `FrozenRegimes`, `BIC`, `ICL`, `BaumWelch`, `TwoStage`, `Viterbi`, `Posterior` |
| `src/regimes/fit.jl` | `fit_regimes`, `_relabel`, K selection |
| `src/regimes/simulate.jl` | `simulate_regimes!`, decoding |
| `src/parts/occurrence.jl` | `Occurrence`, trig fit via SPSM, reuse, samplers |
| `src/parts/occurrence_monthly.jl` | **WP-W**. B1 stub: `_fit_monthly_table(args...; kw...) = not_available("Monthly() occurrence (WP-W)")` |
| `src/parts/mixture.jl` | `Mixture`, fit, `_quantile` |
| `src/blocks/rain.jl` | `Rain` |
| `src/blocks/variable.jl` | `AR1`, `Variable`, `Temperature` |
| `src/blocks/difference.jl` | `Difference` |
| `src/product/types.jl` | `AbstractProductClass`, `ProductGenerator`, `product`, `expand`, `ProductParams`, `FittedBlock`, `FittedRegimes` |
| `src/product/resolve.jl` | validation, DAG |
| `src/product/fit.jl` | `fit_generator` |
| `src/product/simulate.jl` | `simulate_member!`, `simulate_noise`, `simulate_block_noise`, conditioning on `given` |
| `src/product/readouts.jl` | `component`, `curve`, `transitions`, `correlation`, `regime_model`, `decode`, `bic_by`, `nregimes`, `simulated_variables`, IC refusal |
| `src/show.jl` | runnable printing; `==`/`hash` for spec types |
| `src/persistence.jl` | `_encode`/`_decode`, `to_plain`/`from_plain`, `_register_types` |

Exports: `Regimes, NoRegimes, Rain, Occurrence, Mixture, Variable, Temperature, AR1, Difference, MultisiteGaussian, PairwiseRank, PearsonResiduals, MomentMatching, Monthly, TwoStage, ProductGenerator, expand, curve`. `curve` is re-exported as the SPSM function object: `using SmoothPeriodicStatsModels: curve`.

`public`:
- protocol: `AbstractBlock, AbstractPart, StateScope, EdgeScope, outputs, inputs, memory, scope, fit_block, simulate_block!, innovations, nparams, logdensities!, FitContext, BlockSimContext, BlockOutput, hard_regimes, weights, observations, past_observations, parent_output, noise_for, ispenalized`;
- engine: `AbstractProductClass, product, FittedBlock, ProductParams, FittedRegimes, FrozenRegimes`;
- dependence: `AbstractDependence, AbstractStructure, Unstructured, AbstractDependenceEstimator, cov!, draw!, fit_dependence, GaussianDependenceParams, factor, FactorCache`;
- reserved and regimes: `Seasons, BIC, ICL, BaumWelch, Viterbi, Posterior, latent_past, marginal, pit, register_family, not_available`;
- test hooks: `simulate_noise, simulate_block_noise`.

### 2.3 Protocol (`protocol.jl`)
```julia
abstract type AbstractBlock end
abstract type AbstractPart end
abstract type AbstractScope end
struct StateScope <: AbstractScope end
struct EdgeScope  <: AbstractScope end

outputs(b::AbstractBlock, name::Symbol) = (name,)        # multi-output blocks override
inputs(b::AbstractBlock) = ()            # entries: Symbol (variable) or Pair{Symbol,Symbol} (variable => derived quantity; only :innovations implemented)
memory(b::AbstractBlock) = 0
scope(b::AbstractBlock) = StateScope()
SWGC.likelihood_kind(b::AbstractBlock) = :none
SWGC.capabilities(b::AbstractBlock) = (;)   # keys: logdensities, sequential_only, approximate_conditional, handles_missing
derived_quantities(b::AbstractBlock) = (:innovations,)
ispenalized(b::AbstractBlock) = false
function fit_block end            # fit_block(b, ctx::FitContext) -> θ (block-owned, read-only after fit)
function simulate_block! end      # simulate_block!(rng, out::BlockOutput, b, θ, ctx::BlockSimContext) -> out
innovations(b::AbstractBlock, θ, y::NamedTuple, ctx) = nothing   # D×L standardized innovations of given values y
function nparams end              # nparams(b, θ)::Int (likelihood-fitted coefficients only)
StatsAPI.loglikelihood(b::AbstractBlock, θ) = nothing   # optional: margin log-likelihood given ẑ
StatsAPI.nobs(b::AbstractBlock, θ) = 0
logdensities!(LL, b, θ, ctx) = not_available("logdensities! for $(nameof(typeof(b)))")
latent_past(b::AbstractBlock, past) = nothing
```

`FitContext`:
```julia
struct FitContext{D<:WeatherData,W<:AbstractMatrix,R,S,G<:AbstractRNG}
    name::Symbol; data::D; past::NamedTuple      # var => D×M Matrix{Float64} (complete) or nothing
    W::W; z::Vector{Int}; K::Int; n2t::Vector{Int}; T::Int; calendar
    parents::NamedTuple                          # parent var => (values = D×N, innovations = D×N or nothing)
    regimes::R                                   # FittedRegimes or nothing
    solver::S; rng::G; verbose::Bool
end
FitContext(data::WeatherData; name, z = ones(Int, length(dates(data))), K = maximum(z), past = (;),
           parents = (;), regimes = nothing, solver = nothing, rng = Random.Xoshiro(0), verbose = false)
```
- The keyword constructor builds `W = OneHot(z, K)`, `n2t = period_index.(Ref(cal), dates(data))`, `T = SWGC.period(cal)`, and converts a `past::WeatherData` to the NamedTuple form.
- Accessors: `hard_regimes(ctx) = ctx.z`, `weights(ctx) = ctx.W`, `observations(ctx, v)::Matrix{Float64}`, `past_observations(ctx, v, m)` (D×m, or `nothing` when fewer than m complete days), `parent_output(ctx, v)`.

`BlockSimContext` and `BlockOutput`:
```julia
struct BlockSimContext{C<:SWGC.SimContext}
    core::C; n2t::Vector{Int}; z::Vector{Int}; K::Int
    parents::NamedTuple   # parent var => BlockOutput
    past::NamedTuple      # var => D×M Matrix{Float64} or nothing
    noise::Any            # nothing, or this block's noise (format per block, §2.8–2.10)
end
struct BlockOutput
    values::NamedTuple                    # var => D×L writable matrix (views of SimBuffer arrays)
    innovations::Union{Nothing,Matrix{Float64}}
    derived::Dict{Symbol,Any}             # e.g. :occurrence => BitMatrix
end
noise_for(ctx::BlockSimContext, f) = ctx.noise === nothing ? f() : ctx.noise
```

### 2.4 Seasons and reserved slots
- `struct Monthly end`.
- `struct Seasons; groups; end`; using it calls `not_available`.
- `month_of_index(t) = searchsortedlast((0,31,60,91,121,152,182,213,244,274,305,335), t-1)`.
- `_bases(season, names::Tuple, T)`: an Int d gives `TrigBasis(T, d)` for every name; a NamedTuple of Ints gives one per name (exactly those names, else `ArgumentError`); anything else calls `not_available`.
- `not_available(what) = throw(ArgumentError("$what is not available in this version of StochasticWeatherGeneratorsBlocks"))`.
- **Slot values raising `not_available` at construction or resolve:**
  - `Variable(F)` with F ≠ Normal, or with `dynamics ≠ AR1()`;
  - `LatentAR1`: define `struct LatentAR1 end`, public, constructor errors;
  - `Difference(…; coupling = :innovation)`, `Difference(…; copula ≠ nothing)`;
  - `TwoStage(decode = Posterior())`, `Regimes(criterion = ICL())`, `Regimes(estimator ≠ BaumWelch())`;
  - `MultisiteGaussian(by = (:regime, :season_node))`, a structure other than `Unstructured()`;
  - `draw!(…; lower/upper ≠ nothing)`, `cov!(…; lag ≠ 0)`, `pit`, `curve(…; history = true)`, soft weights in `FitContext`;
  - penalty with `Monthly()`;
  - Occurrence copula other than D22;
  - `clip` not a Real.
- `FactorCache(factors::Vector{Matrix{Float64}})`, eager. `factor(c, g) = c.factors[g]`; `Base.summarysize` is reported in `show`.
- `marginal(fb::FittedBlock, s::Int, k::Int, t::Int)::UnivariateDistribution`: Rain gives the amount `MixtureModel`; Difference gives `Gamma`; Variable calls `not_available` (conditional law). `cdf`/`quantile` go through Distributions on `marginal`.
- `register_family(D::Type; tag = string(nameof(D)))` adds to `FAMILIES::Dict{String,Type}`, pre-filled with Normal, Gamma, Exponential, Weibull, LogNormal.

### 2.5 Dependence (`dependence/*`)
```julia
abstract type AbstractDependence end
abstract type AbstractStructure end
struct Unstructured <: AbstractStructure end
abstract type AbstractDependenceEstimator end
struct PairwiseRank <: AbstractDependenceEstimator end          # Spearman → 2 sin(π ρₛ/6)
struct PearsonResiduals <: AbstractDependenceEstimator end      # cov of residuals → cov2cor
Base.@kwdef struct MomentMatching <: AbstractDependenceEstimator
    nsim::Int = 2000; bracket::Tuple{Float64,Float64} = (-0.999, 0.999); maxiter::Int = 60; tol::Float64 = 1e-8
end
struct MultisiteGaussian{S<:AbstractStructure,E,I} <: AbstractDependence
    by::Symbol; structure::S; estimator::E; independent::I   # E: estimator or nothing (= block default); I: Tuple{Vararg{Int}} or :last
end
MultisiteGaussian(; by = :regime, structure = Unstructured(), estimator = nothing, independent = ())
memory(::MultisiteGaussian) = 0
struct GaussianDependenceParams
    by::Symbol
    estimated::Vector{Matrix{Float64}}   # per group, after the posdef step
    used::Vector{Matrix{Float64}}        # = estimated, or I for groups in `independent`
    independent::Tuple{Vararg{Int}}
    cache::FactorCache                   # factors of `used` (D13), not persisted
end
group_index(p, k, t) = p.by === :regime ? k : p.by === :month ? month_of_index(t) : 1
cov!(C, ::Unstructured, θ::AbstractMatrix, coords; lag = 0, vars = nothing) = lag == 0 ? copyto!(C, θ) : not_available("lagged cov!")
draw!(rng, x, p::GaussianDependenceParams, g::Int; lower = nothing, upper = nothing)   # x .= F_g * randn(rng, D)
fit_dependence(dep, est, X, mask, groups; rng, weights = nothing) -> Vector{Matrix{Float64}}
```

Estimators:
- **`PairwiseRank`.** Legacy `cor_RR`, `correlations.jl:102-132`. For each group g and each pair in the order `j1 in 2:D, j2 in 1:j1-1`:
  - `idx = [n ∈ groups[g] : mask[j1,n] && mask[j2,n]]`;
  - `c = length(idx) > 1 ? 2sin(corspearman(permutedims([X[j1,idx]'; X[j2,idx]']))[1,2] * π/6) : missing`, the exact legacy expression of `Σ_Spearman2Pearson`, `:34-42`;
  - D11 imputation;
  - finally `nearest_cor!` on every group matrix (legacy force_PosDef).
- **`PearsonResiduals`.** Legacy `cov_ar1`, `AR1/fit_mle.jl:256-280`, defects fixed. For group g: `idx = [n ∈ groups[g] : all(mask[:, n])]`, `S = cov(permutedims(X[:, idx]))`, `C = cov2cor(S)`. If `!isposdef(C)`: `nearest_cor` with `@warn`. Fewer than D+1 observations: `@warn`, then `nearest_cor`.

### 2.6 Regime sources (`regimes/types.jl`)
```julia
struct NoRegimes <: SWGC.AbstractRegimeSource end
struct BIC end;  struct ICL end;  struct BaumWelch end;  struct Viterbi end;  struct Posterior end
struct TwoStage{D}; decode::D; end;  TwoStage(; decode = Viterbi()) = TwoStage(decode)
struct Regimes{KT,I,E,P} <: SWGC.AbstractRegimeSource
    K::KT; season::Int; init::I; em::E; order_by::Symbol; criterion::Any; estimator::Any; ref_station::Int; penalty::P
end
Regimes(; K = 4, season = 1, init = SPSM.SliceEM([-12, -7, 0, 6, 13], 1, 0.8),
        em = (maxiter = 10_000, tol = 1e-3, robust = true), order_by = :wetness,
        criterion = BIC(), estimator = BaumWelch(), ref_station = 1, penalty = nothing)
        # K::Int ≥ 2 or AbstractUnitRange with first ≥ 2; init::SliceEM or SmoothARPeriodicHMM
struct FrozenRegimes{H} <: SWGC.AbstractRegimeSource
    hmm::H                       # SmoothARPeriodicHMM | SmoothARPeriodicHMMSpatial
    path::Vector{Int}; dates::Vector{Date}
    stations::Union{Nothing,Vector{String}}   # emission station ids as strings
    coords::Union{Nothing,NamedTuple}
    name::Union{Nothing,Symbol}  # pretrained name (printing)
    external::Bool               # true for Regimes(hmm, path)
end
Regimes(f::FrozenRegimes) = f
Regimes(g::FittedGenerator)      # see below
Regimes(hmm, path; stations = nothing)   # path: Tables table with a date column and a z/regime column, or (dates, z)
```
- `Regimes(g::FittedGenerator)` requires `g` to be an `AbstractProductClass` with K ≥ 2.
  - If its source was a `FrozenRegimes`, return it unchanged (full path).
  - Otherwise build `FrozenRegimes(hmm = learned model, path = ẑ, dates = dates(g), stations = string.(stations(g)), coords, name = nothing, external = false)`.
- Path checks:
  - dates must be consecutive (`check` step Day(1));
  - labels must lie in `1:K`, with K = `size(curve(hmm, :A), 1)`.

### 2.7 Regime fit (`regimes/fit.jl`)

**Signature**

`fit_regimes(src, data, pastnt, rain::Union{Nothing,Pair{Symbol,Rain}}; seed, solver, verbose) -> (R::FittedRegimes, idx::UnitRange)`, where `idx` is the effective window as indices into `dates(data)`.

**`FittedRegimes`**
```julia
struct FittedRegimes{S,H}
    source::S; hmm::H; K::Int
    A::Array{Float64,3}      # K×K×T (cache)
    path::Vector{Int}        # over the effective window
    pathdates::Vector{Date}  # dates of `path`
    fullpath::Vector{Int}; fulldates::Vector{Date}   # frozen: whole frozen path; learned: = path
    clim::Matrix{Float64}    # K×T frequency of fullpath by period index
    freq::Vector{Float64}
    loglikelihood::Union{Nothing,Float64}; dof::Int; selection::Any   # Vector of NamedTuples or nothing
    owns_occurrence::Bool    # Stage-1 emission reused as the RR occurrence
end
```

**Cases**
- **`NoRegimes`:** K = 1, `path = ones`, `A = ones(1,1,T)`, `idx = 1:N`.
- **`FrozenRegimes`:**
  - `idx` = the days of `dates(data)` that lie in `src.dates`. If empty: `ArgumentError("frozen regimes cover $a … $b, the data $c … $d: no overlap")`. If `idx ≠ 1:N`: `@info "Regimes cover … : fitting on the overlap … (n days not used)"`.
  - `A = curve(src.hmm, :A)`, and `path = src.path[matching]`.
  - Calendar must be `Leap366`, else `ArgumentError`.
- **`Regimes` (learned)** needs `rain` (the single Rain block). Otherwise: `ArgumentError("Regimes(K = …) learns the regimes from rain occurrence: add an RR column, or use NoRegimes() or Regimes(pretrained(...))")`.
  - `m = memory(rain.occurrence)`, `Y = observations(:RR) .> 0` (`Matrix{Bool}`).
  - If past has ≥ m complete days: `Y_past = last m columns`, `idx = 1:N`. Else `Y_past = Y[:, 1:m]`, `idx = m+1:N` (D8, info line).
  - Warn when D < 8: `"regimes learned from $D stations are weakly identified; consider Regimes(pretrained(...))"`.
  - For each K in `src.K` (`rng = SWGC.stream(seed, :fit, "regimes/K=$K")`):
    - `m0 = SPSM.SmoothARPeriodicHMM(K, D, T; memory = m, season = (A = src.season, B = occ.season))`;
    - start: `init isa SliceEM ? SPSM.initialize(rng, m0, Y_fit; n2t, past = (; Y = Y_past), method = init, robust = src.em.robust, ref_station = src.ref_station) : init` (size-check `init`: K, D, memory);
    - `sf = SPSM.fit(SeasonalFit, start, Y_fit; n2t, past = (; Y = Y_past), solver, maxiter, tol, robust, _pen(src.penalty)...)`.
  - If K is a range: `selection = [(K, loglikelihood, dof, bic) …]`, choose `argmin(bic)` (first on ties), `@info`. A penalty raises at resolve (D33).
  - Relabel (D19): `π = sortperm(w; rev = true)` with `w[k] = mean(curve(sf.model, :p)[k, :, 1, :])`. With `θᴬfull[k, l, :] = (l < K ? θᴬ[k, l, :] : 0)`:
    - `θᴬ′[i, j, :] = θᴬfull[π[i], π[j], :] - θᴬfull[π[i], π[K], :]` for j < K;
    - `θᴮ′ = θᴮ[π, …]`; `a′ = a[π]`;
    - rebuild `SmoothARPeriodicHMM(a′, θᴬ′, θᴮ′, T; basis_A, basis_B)`;
    - assert that `curve(:A)` and `curve(:p)` are the permuted originals (rtol 1e-12).
  - `ẑ = SPSM.viterbi(model, Y_fit; n2t, past = (; Y = Y_past))`.
  - `owns_occurrence = (occ.from === :regimes)`; `loglikelihood = loglikelihood(sf)`; `dof = dof(sf)`.

### 2.8 Rain (`parts/occurrence.jl`, `parts/mixture.jl`, `blocks/rain.jl`)

**Specs**
```julia
struct Occurrence{S,C,P} <: AbstractPart
    memory::Int; season::S; from::Symbol; copula::C; counting::Symbol; penalty::P
end
Occurrence(; memory = 1, season = 1, from = :regimes, copula = nothing, counting = :calendar, penalty = nothing)
struct Mixture{F<:Tuple,E,P} <: AbstractPart
    families::F; season::Int; em::E; penalty::P
end
Mixture(D::Type{<:Distribution}, n::Integer; season = 1, em = (maxiter = 5000, tol = 2e-4, robust = true), penalty = nothing)
Mixture(Ds::Type{<:Distribution}...; kw...)         # heterogeneous
struct Rain{O<:Occurrence,A,C} <: AbstractBlock
    occurrence::O; amount::A; copula::C   # amount::Union{Nothing,Mixture}
end
Rain(; occurrence = Occurrence(), amount = Mixture(Exponential, 2),
       copula = MultisiteGaussian(by = :regime, estimator = PairwiseRank(), independent = :last))
outputs(r::Rain, name) = r.amount === nothing ? (:RO,) : (name,)
memory(r::Rain) = r.occurrence.memory
likelihood_kind(::Rain) = :conditional
derived_quantities(::Rain) = (:occurrence, :pdry)   # :pdry reserved
```

**Fitted parameters**
```julia
struct OccurrenceParams{M}
    model::M                   # SmoothARPeriodicHMM (trig), the frozen/learned HMM (reuse), or nothing (Monthly)
    P::Array{Float64,4}        # trig: K×D×H×T = curve(model, :p); Monthly: K×D×H×12
    thresholds::Union{Nothing,Array{Float64,4}}   # quantile.(Normal(), P) when copula
    copula::Union{Nothing,GaussianDependenceParams}
    pwet::Vector{Float64}      # D18
    reused::Bool; delegate::Bool   # delegate = sample via SPSM (spatial emission)
    monthly::Bool
    loglik::Float64; nobs::Int; dof::Int
end
struct RainParams{A}
    occurrence::OccurrenceParams
    amounts::A                 # Matrix{SmoothSeasonalMixture} D×K, or nothing
    expmix::Union{Nothing,NTuple{2,Array{Float64,4}}}   # (weights C×T×K×D, scales C×T×K×D) for exponential mixtures
    mixtures::Union{Nothing,Array{MixtureModel,3}}      # K×T×D, heterogeneous only
    copula::Union{Nothing,GaussianDependenceParams}
    amount_loglik::Float64; amount_nobs::Int; amount_dof::Int
end
```

**Occurrence fit (trig season, given ẑ)**
- Reuse case: when `from === :regimes` and the regime source qualifies under D6, `θ.model = regimes hmm`, rows reordered to the data station order. `reused = true`. `delegate = !(hmm isa SmoothARPeriodicHMM)`.
- Otherwise: `m0 = SmoothARPeriodicHMM(K, D, T; memory, season = (A = Rsea, B = occ.season))`, where `Rsea = 1` when the regimes are not learned. Then `model = fit_mle(m0, Y[:, F], OneHot(z[F], K); n2t = n2t[F], past = (; Y = Y_past), fixed = (:A,), solver, _pen(occ.penalty)...)`.
  - This is bitwise legacy `fit_mle_RO(df, m, d, K, T; solver)` per station (`fit_mle_rain.jl:38-49`), which the SPSM 4.2 report establishes.
- `P = curve(model, :p)`; `pwet[s] = mean(Y[s, F])`.
- `loglik = Σ_{n∈F, s} log(Y ? p : 1 - p)`, using h from the lags.
- `dof = K·D·H·nbasis`, or 0 when reused.

**Mixture fit (D7, D10)**

For each `s`, `k`: `idx = [n ∈ F : z[n] == k && RR[s,n] > 0]` (order of n). Then `(mk, h) = fit_mle(mix0, RR[s, idx]; n2t = n2t[idx], maxiter, tol, robust, display = :none, solver, _pen(...)...)`.
- For `(Exponential, Exponential)`: `mix0 = _mix_ini(T, season)` = `SmoothSeasonalMixture(Exponential, 2, season, T; init = [zeros(2season+1), [2.0; zeros(2season)]])`, with `coef(mix0).α[:, 1] .= 0`. This is legacy `mix_ini` (`fit_mle_rain.jl:97-102`) and `fit_mle_RR` (`:67-87`).
- Heterogeneous: `SmoothSeasonalMixture([D_c => season for c], T; dα = season, init = [start_c])`, with start_c = `e^{2(c-1)}` as the scale-like parameter (Exponential θ; Gamma/Weibull `(α = 1.0, θ = e^{2(c-1)})`; LogNormal `(μ = 2(c-1), σ = 1.0)`).
- Cache `mixtures(mk)` into `expmix` or `mixtures`.

**Amount copula**

`fit_dependence(copula, PairwiseRank(), RR, RR .> 0, groups(by, all window days))`, then `independent` (D14) gives `used`.

**Simulation**
1. Occurrence, n-outer and s-inner (`rand_emissions!` order):
   - `h = 1 + Σ_{i=1}^{M} O[s, n-i]·2^{M-i}`; lags from `ctx.past.RR .> 0` (D18 when short; zeros when absent);
   - independent case: `u = noise.occurrence[s,n]` or `rand(rng)`; `O[s,n] = u <= P[z[n], s, h, t[n]]` (Monthly uses the month index);
   - copula case: per day `x = noise.occurrence[:, n]` or `F_m·randn(rng, D)`, then `O[s,n] = x[s] <= thresholds[1, s, h, m]`;
   - delegate case: `O = SPSM.rand(rng, evaluated_hmm, z, n2t; Y_past)`, block-major over the member.
2. Amounts: per day with a non-empty wet set W:
   - `x = noise.amount[:, n]` or `F_g · randn(rng, D)` (all D drawn; F = I when the group is in `independent`);
   - `RR[s,n] = _quantile(mix(k, t, s), cdf(Normal(), x[s]))` for s ∈ W; 0.0 otherwise.

   This is legacy `rand_RR` (`generation.jl:192-229`), regime K independent at `:217`, in distribution; exact given the noise.
3. `amount === nothing`: write `RO = Float64.(O)`. Set `out.derived[:occurrence] = O`.

Rain `noise` format: `(occurrence = D×L, amount = D×L)`.

`nparams` is the sum of the parts' dof. `loglikelihood` is the occurrence loglik when not owned by the regimes, plus `Σ` of the mixture histories' log-likelihoods.

### 2.9 Variable / AR1 (`blocks/variable.jl`)
```julia
struct AR1 end
struct Variable{F,D,S,C,X,P} <: AbstractBlock
    marginal::Type{F}; dynamics::D; season::S; copula::C; clip::X; penalty::P
end
Variable(marginal::Type; dynamics = AR1(), season = 1,
         copula = MultisiteGaussian(by = :regime, estimator = PearsonResiduals()), clip = nothing, penalty = nothing)
Temperature(; kw...) = Variable(Normal; kw...)
memory(::Variable) = 1;  likelihood_kind(::Variable) = :conditional
struct AR1Params{M}
    models::Vector{M}                 # SmoothAR1 per station (K columns, or single when K == 1)
    μ::Array{Float64,3}; ρ::Array{Float64,3}; σ::Array{Float64,3}   # K×T×D caches
    init::Vector{Any}                 # the _ar1_init starts
    copula::Union{Nothing,GaussianDependenceParams}
    clip::Union{Nothing,Float64}; loglik::Float64; nobs::Int; dof::Int
end
```

**Fit.** Legacy `fit_AR1`, `fit_mle_AR.jl:123-175`. Per station s:
- `y = observations(v)[s, :]`, `spec = ParamSpec(μ = bμ => IdentityLink(), ρ = bρ => IntervalLink(-1, 1), σ = bσ => LogLink())`, with bases from `_bases(season, (:μ, :ρ, :σ), T)`. An Int season is `SPSM.ar1_spec(d, T)`.
- `init = _ar1_init(y, n2t, degμ, T)`: verbatim port, keeping the `Dict` accumulation and `X \ b` row order.
- K > 1: `(m, h) = fit_mle(SmoothAR1(spec, T; K, init), y, OneHot(z, K); n2t, past, solver, _pen(...)...)`.
- K = 1: `fit_mle(SmoothAR1(spec, T; init), y; n2t, past, solver, …)` (legacy single branch).
- `past = (; Y = [y₀])` per D9.

**Innovations.** Legacy `cov_ar1` residual (`AR1/fit_mle.jl:276`), exact operation order: `ε[s,n] = (y[s,n] - ρ[k,t,s] * y[s,n-1] - μ[k,t,s]) / σ[k,t,s]`, with `k = z[n]`, `t = n2t[n]`, for n ≥ 2 (n = 1 only with past). The mask marks valid residuals. **Fixed defects:** no zero first residual, no bridging (the window is complete and consecutive).

**Copula.** `fit_dependence(copula, PearsonResiduals(), ε, mask, groups)`.

**Simulation.** Legacy `rand(ARs, ϵ, n2t, z, Σ; y₁)`, SPSM `src/AR/AR1.jl:112-133, 159-191`:
- `ε[:, n] = noise[:, n]` or `F_{g(z[n],t[n])} · randn(rng, D)`;
- `y[s,n] = μ[k,t,s] + ρ[k,t,s] * y[s,n-1] + σ[k,t,s] * ε[s,n]` (this operation order exactly);
- `y[s,0]` comes from `ctx.past`, or D15 when absent;
- output `y > c ? y : c` when `clip = c` (legacy `indicatrix`), the recursion staying unclipped;
- `out.innovations = ε`.

`innovations(b, θ, (v = M,), ctx)` applies the residual formula; it is used for `given`.

### 2.10 Difference (`blocks/difference.jl`)
```julia
struct Difference{F,S,P} <: AbstractBlock
    parent::Symbol; marginal::Type{F}; season::S; coupling::Symbol; coupling_season::Int; copula::Nothing; penalty::P
end
Difference(parent::Symbol, marginal::Type = Gamma; season = 1, coupling = :raw, coupling_season = 1, copula = nothing, penalty = nothing)
inputs(d::Difference) = (d.parent,);  likelihood_kind(::Difference) = :conditional
struct DifferenceParams{M}
    marginals::Vector{M}               # SmoothDistribution per station (K states)
    shape::Array{Float64,3}; scale::Array{Float64,3}   # K×T×D caches (Gamma α, θ)
    u::Array{Float64,3}                # (2c+1)×K×D coupling coefficients
    ρ::Array{Float64,3}                # K×T×D cache
    loglik::Float64; nobs::Int; dof::Int
end
```

**Fit.** Legacy `fit_TN` and `cor_groupbyTXTN`, `fit_mle_TN.jl:14-102`; regime-order defect fixed (`:28-29`, `:63`). Per station s:
- `Δ = X_parent[s,:] - X_TN[s,:]`. Any Δ ≤ 0 raises D25.
- Marginal: `m = fit_mle(SmoothDistribution(F, T; K, season), Δ, OneHot(z, K); n2t, solver, _pen(...)...)`, bitwise `_fit_seasonal_gamma` per regime.
- Coupling, for `k in 1:K` explicitly (fix):
  - for each t in `1:T` ascending, `idx = [n : n2t[n] == t && z[n] == k]`, `c = cor(X_parent[s, idx], Δ[idx])`, NaN dropped;
  - loss `ℓ(u, x) = sum(abs2, _rho_t(t/T, u) - x[i] for (i, t) in enumerate(days)) / length(x)`;
  - `u = SPSM.solve_unconstrained(ℓ, zeros(2c+1), cor_values; solver)`;
  - D10 handling for an empty k.
- `_rho_t(τ, u) = 2 * LogExpFunctions.logistic(_polytrig(τ, u)) - 1`, with `_polytrig(τ, β) = β[1] + sum(β[2l]*cos(2π*l*τ) + β[2l+1]*sin(2π*l*τ) for l = 1:d; init = zero(τ))` (SPSM `utilities.jl:35-74`).

**Simulation.** Legacy `rand_cond`, `fit_mle_TN.jl:114-124`. Station-major:
- `η = noise[s, n]` or `randn(rng)`;
- `v = muladd(sqrt(1 - ρ^2), η, ρ * ε_parent[s,n])`;
- `Δ = quantile(Gamma(shape[k,t,s], scale[k,t,s]), cdf(Normal(), v))`;
- `TN = parent_value - Δ`.

A parent without innovations is an `ArgumentError` at resolve.

### 2.11 Product engine (`product/*`)
```julia
abstract type AbstractProductClass <: SWGC.AbstractGenerator end
function product end            # product(alg::AbstractProductClass)::ProductGenerator (alg already resolved)
expand(alg::AbstractProductClass) = product(alg)
struct ProductGenerator{R,B<:NamedTuple,E} <: AbstractProductClass
    regimes::R; blocks::B; estimation::E
end
ProductGenerator(regimes = NoRegimes(); estimation = TwoStage(), blocks...)
product(p::ProductGenerator) = p
struct FittedBlock{S,P}; spec::S; θ::P; loglik::Union{Nothing,Float64}; dof::Int; nobs::Int; end
Base.getproperty(fb::FittedBlock, s::Symbol) = s in fieldnames(FittedBlock) ? getfield(fb, s) : getproperty(getfield(fb, :θ), s)   # swg[:TX].models[1]
struct ProductParams{R,B<:NamedTuple}; regimes::R; blocks::B; order::Vector{Symbol}; maxmemory::Int; training::Any; end
```

**Resolve** (`_resolve_product(p, data)`):
1. Outputs are unique. Each output is a data variable, or `:RO`.
2. Inputs exist. Kahn topological sort with ties in declared order. A cycle raises an error naming it.
3. A learned `Regimes` needs exactly one `Rain`.
4. `independent = :last` becomes `(K,)` when K is an Int.
5. Slot checks (§2.4) and penalty checks (D33).

**Class hooks**
- `SWGC.resolve(alg::AbstractProductClass, data)` returns `alg` after validating `_resolve_product(product(alg), data)`. RegimeHMM and WGEN override and call it.
- `SWGC.capabilities(alg::AbstractProductClass) = (regimes = !(product(alg).regimes isa NoRegimes),)`.
- `likelihood_kind(alg::ProductGenerator)` = the weakest of the blocks' kinds (order `exact > conditional > plugin > composite > mc_noisy > none`), combined with `:plugin` when K > 1.

**`SWGC.fit_generator(data, alg::AbstractProductClass; past, seed, rng, solver, verbose, kw...)`**
1. `p = _resolve_product(product(alg), data)`, `solver = something(solver, SWGC.default_solver())`.
2. `pastnt`: last `maxmemory` complete days of `past` per variable.
3. `R, idx = fit_regimes(...)`. If `idx ≠ 1:N`: `data2 = data[dates(data)[first(idx)]:Day(1):dates(data)[last(idx)]]`, and the dropped leading days are merged into `pastnt`.
4. For each `name` in topological order: `ctx = FitContext(...; rng = SWGC.stream(seed, :fit, String(name)))`, `θ = fit_block(block, ctx)`. Parents get `(values, innovations = innovations(block, θ, …))`.
5. Wrap each block in `FittedBlock(spec, θ, loglikelihood(b, θ), nparams(b, θ), nobs(b, θ))`.
6. `info = SWGC.FitInfo(data2; loglikelihood = total, dof, nobs = length(dates(data2)), history = (regimes = (converged, iterations, loglikelihood), blocks = (name = (loglikelihood, dof, nobs),…), selection, penalized::Bool))`.
7. Return `FittedGenerator(_with_selected_K(alg, R), ProductParams(R, fitted, order, maxmemory, data2), info)`.

**`SWGC.simulate_member!(rng, buf, g::FittedGenerator{<:AbstractProductClass}, ctx)`**
1. `z = simulate_regimes!(...)` with `stream(ctx, "regimes")`; write `regimes(buf)` when K ≥ 2 (Core needs it).
2. Build `pastnt` from `past(ctx)`:
   - `WeatherData`: last M days; a missing value raises naming var, station and date;
   - `Date`: from `training`, D17;
   - `nothing`: nothing.
3. Blocks in order, each with `stream(ctx, String(name))`:
   - if all of a block's outputs are in `given(ctx)`: copy the values, and set `innovations = innovations(b, θ, given values, …)`;
   - if only some outputs are in `given`, or a given block's parent is not given: `ArgumentError("conditioning $v needs its parent $p in `given` (it is a child of $p)")`.

**`simulate_regimes!`.** Rule D16. Draws use `_draw(rng, p)`: one `rand(rng)` and inverse CDF over the row, with A[:, :, t[n-1]] for the step n-1 → n (SPSM convention).

**Hooks**
- `simulate_noise(g, dates; past, given = (;), noise::NamedTuple)` builds `SWGC.SimContext(dates, period_index.(cal, dates), 0, 1, UInt64(0), past, given, stations(g), calendar(g))`. Blocks absent from `noise` draw from `stream(0, 1, name)`. Returns `(values = NamedTuple var => D×N, regimes = z)`.
- `simulate_block_noise(b, θ; dates, z, past = (;), parents = (;), noise, stations = 1:D, calendar = Leap366())` returns a `BlockOutput`. It is used by the block-level L2 tests.

**Readouts** (`readouts.jl`; all on `FittedGenerator{<:AbstractProductClass}`)
- `nregimes` gives K, or `nothing` for NoRegimes.
- `simulated_variables` is the concatenation of outputs in declared order.
- `component(g, v)` returns the `FittedBlock` owning `v`.
- `transitions(g)` returns `R.A` (NoRegimes calls Core's `_unavailable` path).
- `regime_model(g)` returns the SPSM HMM.
- `correlation(g, v; regime = nothing, month = nothing)` returns `used[g]`. When `by = :regime` and `regime === nothing`: `ArgumentError`.
- `decode(g[, data]; method = :viterbi, rng = nothing)` returns `(datecol => pathdates, :regime => path)`:
  - without `data`: the stored path;
  - with `data`: Viterbi with an HMM built from (frozen or learned θᴬ, the Rain occurrence θᴮ of g's stations) when both are `SmoothARPeriodicHMM`; with the external HMM's own stations otherwise (`rng` is passed to the spatial `viterbi`).
- `SPSM.curve(g, var, par; station, regime = :, history = false)`:
  - Rain: `:p` (kw `h = 1`), `:α` (mixture weights, kw `component`), `:θ` (scales, kw `component`);
  - Variable: `:μ`, `:ρ`, `:σ`;
  - Difference: `:α`, `:θ`, `:ρ`.

  `station` is matched by id string. Returns a T-vector for an Int `regime`, else K×T. Unknown names raise an `ArgumentError` listing the valid ones.
- `SWGC.bic_by(g, :block; criterion)` returns a NamedTuple `(regimes?, var…)` with −2ℓ + dof·log(nobs) (or 2dof, or aicc). It raises when penalized (D33).
- `StatsAPI.bic/aic/aicc(g::FittedGenerator{<:AbstractProductClass}; by = :total)` check `history.penalized`, then `invoke(StatsAPI.bic, Tuple{SWGC.FittedGenerator}, g; by)`.

### 2.12 Show and `==`
- `Base.show(io, x)` for every spec type prints **runnable Julia** that uses only umbrella exports, with keywords that differ from the constructor defaults (compared with `==` to a default instance):
  - a `Variable` with Normal, AR1 and no clip prints as `Temperature(...)`;
  - `FrozenRegimes` with `name` prints as `Regimes(pretrained(:name))`; otherwise `Regimes(#= frozen: K = 4, D stations, a … b =#)`;
  - families print by name;
  - a penalty prints as `penalty = RidgePenalty(λ)` only when set.
- Define `Base.:(==)` and `hash` field-wise for all spec types.
- `show(::MIME"text/plain", ::FittedBlock)` prints a summary.

### 2.13 Persistence
- `_register_types()` calls `register_type` for: every spec type, `Monthly`, `AR1`, `Unstructured`, the estimators, `NoRegimes`, `Regimes`, `FrozenRegimes`, `TwoStage`, `Viterbi`, `BIC`, `BaumWelch`, `ProductGenerator`, `ProductParams`, `FittedBlock`, `FittedRegimes`, `OccurrenceParams`, `RainParams`, `AR1Params`, `DifferenceParams`, `GaussianDependenceParams`.
- **Encoding.** `_encode(v)` maps:
  - a `Type` to `(family = "Gamma",)` (decoded through `FAMILIES`);
  - SPSM penalty helpers to `(penalty = "RidgePenalty", λ = …)` or `(penalty = "DifferencePenalty", λ, order, cyclic)` (read the field names from SPSM's source);
  - `Function` → throws (D32);
  - `SliceEM` to `(sliceem = (window, n_random, dirichlet))`.
- `to_plain(x::Union{spec types…}) = to_plain(x, map(_encode, fields))`, with the matching generic `from_plain(::Type{T}, fields, v) where {T<:Union{…}}`.
- **Params types** store only:
  - plain arrays (coefficient matrices, `T`, degrees);
  - for HMMs: `a`, `θᴬ`, `θᴮ` and the degrees (a spatial HMM raises "saving external spatial regimes is not available in this version");
  - `from_plain` rebuilds the SPSM models and every cache (`P`, `thresholds`, curves, `FactorCache`).
- `ProductParams.training` and FitHistories are never written.

### 2.14 Tests (`lib/…Blocks/test/`)

`helpers.jl`:
- `FIX = normpath(joinpath(@__DIR__, "..", "..", "..", "test", "reference", "fixtures"))`;
- `fixture_data()` returns `(wd = WeatherData(CSV.File(FIX*"/data.csv"); variables = [:RR, :TX, :TN, :QQ, :ETPP], verbose = false), z = Int[...] per day)`;
- a JSON reader; `legacy_h(state)`, which maps a legacy WGEN state vector to h: `1 + Σ_{i=1}^{p} s[p-i+1]·2^{p-i}`.

**L1 against fixtures (true z; tolerances per 00-plan §7.7)**

| Test | Call | Compare | rtol |
|---|---|---|---|
| occurrence | `fit_block(Rain(occurrence = Occurrence(from = :data)), FitContext(wd; name = :RR, z, K = 2, solver = LBFGS()))` | θᴮ vs `rain_occurrence.json`; P vs `_curves.csv` | 1e-6 |
| amounts | same | α/components vs `rain_amounts.json`; curves vs `rain_amounts_curves.csv` | 1e-4 |
| `cor_RR` | same | `used/estimated` vs `rain_cov.json` `cor_RR` | 1e-8 |
| `cov_RR` | `cor2cov(estimated[k], std.(wet RR in k))` | `cov_RR` | 1e-8 |
| AR init | `_ar1_init` | `ar1.json` `init` | 1e-12 |
| AR fits | `Variable` (TX, QQ, ETPP) | coefficients, `ar1_curves.csv` | 1e-4 |
| TX_no_z | K = 1 on station 1 | `ar1_curves.csv` rows `TX_no_z` | 1e-4 |
| `cov_ar1` formula | residual formula with fixture curves, plus a zero column in regime z[1] | `ar1_cov.json` | 1e-10 |
| `cov_ar1` fitted | Blocks residuals, plus the zero column | `ar1_cov.json` | 1e-4 |
| fixed `cov_ar1` | `cov2cor(cov(ε without first residual))` equals `used` | internal | 1e-12 |
| Gamma | `Difference(:TX)` | `tn.json` α, θ; `tn_curves.csv` | 1e-4 |
| coupling | same | `cor_txtn.json` u; `tn_curves.csv` `rho_TX_DT` | 1e-4 |
| HMM | `ProductGenerator(Regimes(K = 2, init = SmoothARPeriodicHMM(a0, θᴬ0, θᴮ0, 366), em = (maxiter = 1000, tol = 1e-8, robust = true)); RR = Rain())`, no past | `a`, θᴬ, θᴮ vs `hmm_occurrence.json`; `decode(g).regime == hmm_viterbi.csv z_hat` (exact) | 1e-6 |

**L2 (`simulate_block_noise`, dates 2007-01-02:2008-12-31)**
- Setup: z = fixture z[2:end]; past = the 2007-01-01 values (= `y1`).
- **TX, QQ, ETPP:** `AR1Params` built from the `ar1.json` coefficients; check its curves against `ar1_curves.csv` at 1e-12.
  - noise `eps_X[:, 2:end]`;
  - expect `X[:, 2:end]`, with QQ and ETPP clipped at 0, rtol 1e-12.
- **TN:** `DifferenceParams` from the `tn.json` and `cor_txtn.json` coefficients, the TX output as parent, noise `eta_TN[:, 2:end]`; DT and TN at rtol 1e-10.
- **Rain self-consistency:** given noise, `RR[s,n] ≈ Distributions.quantile(mixture, cdf(Normal(), x))` at rtol 1e-10. `_quantile` agrees with `Distributions.quantile` at rtol 1e-10 on a grid of 10⁴ u values.

**Edge cases**

| Case | Expected |
|---|---|
| missing in window | Core error |
| 29 Feb under `Leap366` / `NoLeap365` (fit and simulate both) | t = 60 handled; never produced under `NoLeap365` |
| D = 1 station, single-site wet days, wet sets of varying size | sampler correct |
| non-PD PairwiseRank estimate, with and without `independent` | projected, factor exists |
| duplicated station data (\|ρ\| = 1) | eigen factor; F Fᵀ ≈ C |
| regime never visited | D10 warning, pooled parameters |
| TN ≥ TX | message names station and date |
| `OneHot` path | same result as the fixture (not caught by `Y_past`) |
| past shorter than memory (`Occurrence(memory = 2)`, 1 past day) | D18 |
| `given` child without parent; `given` without regime | errors |
| frozen regimes with no overlap; partial overlap | error; info line and shrink |
| threads 1 vs 4; `members = 3:5` vs a full run; Int vs UInt seed | identical |
| JSON round trip (frozen regimes, coords, toy block, unknown type) | equal simulation after load; unknown type gives "load package X first" |
| `RidgePenalty` round trip; user-function penalty | round trips; save throws |
| unimplemented slot values (list of §2.4) | each raises `not_available` |
| `show` round trip | `eval(Meta.parse(repr(spec))) == spec` in a module with `using StochasticWeatherGeneratorsBlocks, Distributions` |
| penalty | when `isdefined(SPSM, :RidgePenalty)`: `Variable(Normal; penalty = RidgePenalty(1.0))` changes the coefficients, and `bic(g)` throws |

**Openness**
- `test/openness/ToyBlocks.jl`: module `ToyBlocks` with `import StochasticWeatherGeneratorsBlocks as B, StochasticWeatherGeneratorsCore as SWGC`.
  - It defines `RegimeAnalog <: B.AbstractBlock`, the analog resampler of 01-unified §3 T2a, using only `B.fit_block`, `B.simulate_block!`, `B.nparams`, `B.memory`, `B.scope`, `B.hard_regimes`, `B.observations`, `B.BlockOutput`, `B.BlockSimContext`, and registers it.
  - It defines `ToyClass <: B.AbstractProductClass` with `B.product(::ToyClass) = B.ProductGenerator(B.NoRegimes(); TX = RegimeAnalog())`.
- `openness.jl` fits and simulates both, round-trips through JSON, and checks with a regex (as in Core's `runtests.jl`) that every `B.x` and `SWGC.x` used is `Base.ispublic`.

`aqua.jl`: `Aqua.test_all(StochasticWeatherGeneratorsBlocks; ambiguities = false)`.

`runtests.jl` includes, in order: helpers, protocol, show, regimes, rain, variable, difference, product, persistence, edge_cases, openness, monthly (WP-W; B1 creates the empty testset), aqua.

### 2.15 Commits (each with its tests green)

| Commit | Content |
|---|---|
| **B1** | `Blocks B1: protocol, spec types, show, resolve, reserved slots`: every file; fits and samplers stubbed with `error("B<n>")`; the WP-W stubs; show/`==`/DAG/slot-error tests. API freeze |
| **B2** | `Blocks B2: product engine and regime sources`: fit/simulate engine, NoRegimes/Frozen/learned/external regimes, readouts for regimes, HMM L1 |
| **B3** | `Blocks B3: Rain (occurrence, mixture, PairwiseRank)`: rain L1, self-consistency |
| **B4** | `Blocks B4: Variable/AR1, PearsonResiduals, clip`: AR L1 and L2 |
| **B5** | `Blocks B5: Difference`: TN L1 and L2 |
| **B6** | `Blocks B6: persistence, curve/bic_by/correlation/decode, penalty`: round trips, IC refusal |
| **B7** | `Blocks B7: edge cases, openness test, Aqua, CHANGELOG/README`: sync point for phase 3 |

**Exit criteria:** all of the above green with `-t 4`; L1 and L2 pass at the stated tolerances; Aqua clean; no edits outside the owned paths.

---

## 3. WP-R: `lib/StochasticWeatherGeneratorsRegimeHMM` 1.0.0

- **Project:** deps are Core, Blocks, Distributions, Dates. `[sources]`: Core `"../StochasticWeatherGeneratorsCore"`, Blocks `"../StochasticWeatherGeneratorsBlocks"`, SPSM `"../../../SmoothPeriodicStatsModels"`. The test env adds CSV, JSON, Optimization, OptimizationOptimJL, SimpleNonlinearSolve, SmoothPeriodicStatsModels, Statistics, Test, Aqua, Tables, plus the D38 pins.
- **Files:** `src/StochasticWeatherGeneratorsRegimeHMM.jl` (single file); tests `runtests.jl`, `preset.jl`, `selection.jl`, `equivalence_L1.jl`, `equivalence_L2.jl`, `equivalence_L3.jl`, `tiers.jl`, `aqua.jl`; script `bench/budget.jl`.

```julia
export RegimeHMM
struct RegimeHMM{R,B<:NamedTuple,E} <: Blocks.AbstractProductClass
    regimes::R; blocks::B; estimation::E; kinds::NamedTuple; others::Symbol; preset::Symbol
end
function RegimeHMM(; K = nothing, regimes = nothing, estimation = TwoStage(), kinds = (;), others = :auto, preset = :legacy, blocks...)
    # K and regimes both given → ArgumentError; regimes = something(regimes, Regimes(K = something(K, 4)))
    # preset ∉ (:legacy,) → ArgumentError("preset = :$preset is reserved; only :legacy in this version")
end
RegimeHMM(base::RegimeHMM; overrides...)          # copy with override (blocks merged by name)
SWGC.requested_variables(a::RegimeHMM) = a.others === :ignore ? collect(keys(a.blocks)) ∪ parents : nothing
SWGC.declared_kinds(a::RegimeHMM) = a.kinds
SWGC.likelihood_kind(::Type{<:RegimeHMM}) = :plugin
Blocks.product(a::RegimeHMM) = ProductGenerator(a.regimes; estimation = a.estimation, a.blocks...)
```

**`resolve(a, data)`:**
- blocks ordered by `variables(data)`;
- user blocks kept;
- a user block for a variable absent from the data raises `ArgumentError("no column $v; …")`;
- auto blocks come from the table below;
- `:custom` kinds without a block raise `ArgumentError("declare a block: RegimeHMM($v = …)")`;
- `others = :ignore` drops variables that have no block;
- then validate through `Blocks.SWGC.resolve` (the engine resolve).

Default block per kind (`preset = :legacy`):

| Kind | Block |
|---|---|
| `:rain` | `Rain()` |
| `:temperature` | `Temperature()` |
| `:lower_temperature` | `Difference(p, Gamma)`, if exactly one `:temperature` variable p exists; otherwise `Temperature()` |
| `:radiation`, `:evapotranspiration`, `:wind`, `:positive` | `Variable(Normal; dynamics = AR1(), clip = 0.0)` |
| `:continuous` | `Variable(Normal; dynamics = AR1())` |

**Show:** unresolved prints `RegimeHMM()  # blocks chosen from your columns at fit time`; resolved prints `RegimeHMM(regimes = …, RR = Rain(), TX = Temperature(), …)` (runnable). `__init__` registers `RegimeHMM` with `_encode` of Blocks for its fields: `Blocks.to_plain` generic is public through `register_type`; reuse `Blocks._encode` via a `public` alias `Blocks.encode_field`. Add that alias in B1.

**K selection:** `RegimeHMM(K = 2:6)` puts the range into `Regimes(K = 2:6)`; selection happens in Blocks (§2.7). WP-R tests:
- `spec(g).regimes.K == argmin` of the table;
- `fitinfo(g).history.selection` has one row per K;
- the info line is emitted.

**Tests**
- `preset.jl`: kind table; Difference only when TX is present; `others = :ignore`; `:custom` error; the copy-override constructor; `show` round trip.
- `equivalence_L1.jl`: `fit(wd, RegimeHMM(regimes = Regimes(fixture_hmm, (DATE = dates, z = z)), RR = Rain(occurrence = Occurrence(from = :data))); solver = LBFGS(), seed = 1)`. Every block's parameters match the §2.14 fixtures with the same tolerances (generator-level wiring).
- `equivalence_L2.jl`: `simulate_noise` on the generator built from the fixture coefficients, for TX, TN, QQ and ETPP at once, with `given = (regime = z[2:end],)` and `past` = a table of 2007-01-01.
- `equivalence_L3.jl`:
  - Same generator. `simulate(g, Date(2007,1,1):Day(1):Date(2008,12,31); nsim = 300, seed = 2007, past = Date(2006,12,31))`.
  - Compute the `summary.json` statistics, porting `statistics()` from `make_legacy.jl:478-500`.
  - For each statistic: `zscore = (m_new - m_leg)/sqrt((sd_new² + sd_leg²)/300)`. Pass when `|z| < 4` for ≥ 99 % of the finite statistics and `|z| < 6` for all.
  - Report failures by name.
- `selection.jl`: `K = 2:3` on the fixture data.
- `tiers.jl`: the T1 snippet of 00-plan §2 on fixture data (with `Regimes(fixture_hmm, path)`); `curve`, `transitions`, `correlation`, `bic(g; by = :block)`, `fit(wd, spec(g))` refits to identical parameters.
- `bench/budget.jl`: not run in CI; D35; prints wall time and maxrss.

**Commits:** R1 preset and show (after B1); R2 L1 and L2 (after B7); R3 L3, selection and budget. **Exit:** tests green, L3 criterion met, budget script results recorded in `CHANGELOG.md`.

---

## 4. WP-W: WGEN (lib plus two Blocks files)

### 4.1 Class (`lib/StochasticWeatherGeneratorsWGEN/src/StochasticWeatherGeneratorsWGEN.jl`)

Deps are Core, Blocks, Dates. `[sources]` as for WP-R. WGEN never depends on RegimeHMM, not even in tests.

```julia
export WGEN
struct WGEN{S,A,C} <: Blocks.AbstractProductClass
    order::Int; season::S; amount::A; copula::C; counting::Symbol
end
WGEN(; order = 1, season = Monthly(), amount = nothing,
       copula = MultisiteGaussian(by = :month, estimator = MomentMatching(nsim = 2000)), counting = :calendar)
Blocks.product(w::WGEN) = ProductGenerator(NoRegimes();
    RR = Rain(occurrence = Occurrence(memory = w.order, season = w.season, from = :data, copula = w.copula, counting = w.counting),
              amount = w.amount, copula = nothing))
SWGC.requested_variables(::WGEN) = [:RR]
SWGC.likelihood_kind(::Type{<:WGEN}) = :none
```

Validation: `order ≥ 1`; `season === Monthly()`, otherwise `not_available("WGEN with season = $season")`; `copula` is `nothing` or `MultisiteGaussian(by = :month, estimator::MomentMatching)`; `counting ∈ (:calendar, :legacy)`. `show` prints `WGEN(order = 4)` style. `expand(spec(g))` prints the ProductGenerator form.

### 4.2 Monthly tables (`Blocks/src/parts/occurrence_monthly.jl`)

`_fit_monthly_table(Y::AbstractMatrix{Bool}, Ypast::Union{Nothing,Matrix{Bool}}, z, K, n2t, memory, counting) -> (P::Array{Float64,4}, total::Array{Int,4})`, both of size K×D×H×12.
- **`:calendar`:** for n ∈ F (D7), `h = 1 + Σ_{i=1}^{M} Y[s, n-i]·2^{M-i}` (lags from `Ypast` when n - i ≤ 0), `m = month_of_index(n2t[n])`, `tot[z[n], s, h, m] += 1`, `wet[…] += Y[s,n]`.
- **`:legacy`** (K must be 1, else `ArgumentError`). Exactly `fit_markov_chain(Y[j, idx_m], p)`, `wgen.jl:84-110`:
  - `seq = Y[s, idx_m]`, where `idx_m` is every window day of month m in date order;
  - `for i in 1:length(seq)-M`: state `seq[i:i+M-1]`, outcome `seq[i+M]`;
  - `h = 1 + Σ_{j=1}^{M} state[j]·2^{j-1}`, so the newest day is most significant, matching SPSM's h.
- `P = wet ./ tot`, with 0.0 where `tot == 0` and `@warn "unobserved states …"` (legacy).
- **The Occurrence fit dispatches here when `season isa Monthly`.** Wire this in `occurrence.jl`: WP-B in B3 calls `_fit_monthly_table`, wrapped so the call is the only coupling.
- `loglik` = Σ over cells of `wet·log p + (tot - wet)·log(1 - p)` (0·log 0 = 0); `dof` = number of cells with `tot > 0`.

### 4.3 MomentMatching (`Blocks/src/dependence/moment_matching.jl`)

`fit_dependence(dep::MultisiteGaussian, est::MomentMatching, Y::AbstractMatrix{Bool}, P, months::Vector{Int}, memory; rng) -> Vector{Matrix{Float64}}` (12 matrices). It reproduces `fit_Ω`, `wgen.jl:174-213`, with common random numbers:

```
for m in 1:12, i in 1:D-1, j in i+1:D                 # legacy loop order
    idx = days with month m;  ρ = cor(permutedims(Float64.(Y[[i,j], idx])))[1, 2]
    isnan(ρ) && (@warn …; ω = 0.0; continue)
    Z = randn(rng, 2, est.nsim)                          # CRN, drawn once per (m, pair)
    f(ω) = (X = _chain2(Z, ω, P[1, [i,j], :, m], memory); c = cor(permutedims(Float64.(X)))[1,2]; isnan(c) ? -ρ : c - ρ)
    lo, hi = est.bracket; flo, fhi = f(lo), f(hi)
    if flo > 0 || fhi < 0: @warn "Ω: no sign change for month $m, pair ($i, $j), ρ = $ρ"; ω = abs(flo) < abs(fhi) ? lo : hi
    else bisection maxiter times or until hi - lo < tol: mid = (lo + hi)/2; f(mid) ≤ 0 ? (lo = mid) : (hi = mid); ω = (lo + hi)/2
    Ω[m][i,j] = Ω[m][j,i] = ω
for m: isposdef(Ω[m]) || (Ω[m] .= nearest_cor(Ω[m]); @warn "Ω[m] not positive definite for m = $m -> nearest_cor")
```

`_chain2`:
- `U₁ = Z[1,:]`, `U₂ = ω·Z[1,:] + sqrt(1 - ω²)·Z[2,:]`, which is the Cholesky factor of `[1 ω; ω 1]`, as `MvNormal` draws it;
- lags start at zero (legacy `Y_past = zeros(Int, 2, p)`);
- `X[j,n] = U_j[n] ≤ quantile(Normal(), p_j(h))`, state updated as `simulate_markov_gaussian`, `wgen.jl:121-135`.

The Occurrence copula fit calls this with `rng = ctx.rng`. Store `GaussianDependenceParams(:month, Ω, Ω, (), FactorCache(F.(Ω)))` and `thresholds = quantile.(Normal(), P)`.

### 4.4 Simulation

Rain's occurrence copula path (§2.8). The month comes from `month_of_index(t[n])`. Noise format: `(occurrence = D×L correlated normals U,)`.

### 4.5 Tests

`Blocks/test/monthly.jl` (table and Ω unit tests):
- `:legacy` tables equal (`==`) `wgen.json` `p_wet` and `row_total`, for p = 1 and p = 4. Index with `legacy_h(state)`; month m; site s.
- The golden test: `WGEN(order = 1, copula = nothing, counting = :calendar)` tables equal those of `ProductGenerator(NoRegimes(); RR = Rain(occurrence = Occurrence(memory = 1, season = Monthly()), amount = nothing, copula = nothing))`.
- Under `:calendar`, cross-year transitions count Dec 31 → Jan 1 in January, with the true previous day. Hand-built 2-year check.

WGEN lib tests:
1. Construction, show, validation errors.
2. L1 Ω at fixed seeds: 10 fits with seeds 1:10 of `WGEN(order = p, counting = :legacy)` on the fixture RR over 2001–2006. Per (m, i, j): `|mean_new - Ω_leg| ≤ 4·sd_new·sqrt(1 + 1/10)`. Exclude the pairs named in `wgen.json` warnings (p = 4, October) and assert that the new fit also warns or lands within the bracket.
3. If `wgen_omega_ref.json` exists: `|Ω_new(seed 1) - Ω_ref| ≤ 4·sd_new`.
4. L2: `simulate_noise` of a WGEN generator built from the fixture p = 4 tables and `Omega[1]` (`OccurrenceParams` via the internal constructor), dates 2007-01-01:2007-01-31, past = the last 4 days of 2006 (RR = RO), `noise = (RR = (occurrence = U,),)`. Expect `RO == X` exactly.
5. Seeds: same seed gives an identical Ω; `likelihood_kind(g) == :none`; `loglikelihood(g)` throws.
6. `fit(…, WGEN(amount = Mixture(Exponential, 2)))` runs, and the output has an `RR` column.

### 4.6 Optional high-nsim reference (keep it; it is cheap)

`test/reference/make_wgen_omega.jl` runs in the legacy env:
- for p = 1, 4, each month and each pair, a deterministic bisection on the legacy objective with `simulate_markov_gaussian(StableRNG(9000 + 100m + 10i + j), 200_000, [1 ω; ω 1], tp[[i,j], m]; Y_past = zeros(Int, 2, p))` (a fresh RNG per evaluation, which makes the numbers common);
- writes `fixtures/wgen_omega_ref.json` plus `fixtures/checksums_wgen_omega.json`;
- updates `README.md` with one row.

It does not touch `make_legacy.jl`.

**Commits:** W1 class and stubs (after B1); W2 tables (after B3); W3 MomentMatching and L1 Ω; W4 L2 and the reference script. **Exit:** `:legacy` tables `==`; Ω within the Monte Carlo SE; pathwise `RO == X`.

---

## 5. WP-U: umbrella 2.0.0 (root)

### 5.1 `Project.toml`

`version = "2.0.0"`, same UUID, `[workspace] projects = ["test", "docs"]`.
- deps: the 4 libraries, Optimization, OptimizationOptimJL, SimpleNonlinearSolve, ForwardDiff, CSV, Downloads, Impute, Distributions, JSON, DataFrames, DataFramesMeta, Dates, Random, Printf, LinearAlgebra (D27).
- weakdeps and extensions: GeoMakie, Makie, NaturalEarth (`MakieExt`, `GeoMakieExt` kept).
- **Removed:** Copulas, NonlinearSolve, OrderedCollections, RollingFunctions, StatsBase, NearestCorrelationMatrix, and the SPSM weakdep and its extension.
- `[sources]`: `lib/*` paths plus SPSM `"../SmoothPeriodicStatsModels"`.
- compat: the libraries `"1"`, SPSM is indirect.
- `test/Project.toml` and `docs/Project.toml`: `[sources]` add `../lib/*` and `../../SmoothPeriodicStatsModels`; SPSM compat `"4.2"`. Change nothing else in docs: the docs build stays broken until P6, which is stated in the CHANGELOG.

### 5.2 Module (`src/StochasticWeatherGenerators.jl`)

Explicit `using X: names` and exports:
- Core: `WeatherData, WeatherSimulation, FittedGenerator, Leap366, NoLeap365, Day360, fit, simulate, decode, spec, fitinfo, params, loglikelihood, aic, aicc, bic, dof, nobs, likelihood_kind, members, dates, stations, variables, coords, distances, check_complete, transitions, correlation, regime_model, save_generator, load_generator, longest_spell, pmf_spell, monthly_agg, VCX3`;
- Blocks: its 18 exports;
- `RegimeHMM`, `WGEN`;
- own: `read_stations, INRAE, ECA, MeteoFrance, pretrained, example_data`;
- Distributions: `Normal, Gamma, Exponential, Weibull, LogNormal`;
- SPSM: `RidgePenalty, DifferencePenalty`, when defined (guarded `@static if isdefined`);
- plot functions: `errorline, errorline!, errorscatter, errorscatter!, errorlinehist, errorlinehist!, errorscatterhist, errorscatterhist!, map_with_stations`.

`public`: legacy data utilities `collect_data_ECA, collect_data_ECA!, collect_data_INRAE, clean_data, select_in_range_df, isvalid_data_ECA, shortname, dms_to_dd, haversine, LLA, distance_x_to_y, distance_x_to_all_stations, onefy, zerofy, vec_triu, my_color, whole_year, dayofyear_Leap`.

`__init__` keeps the Makie error hint. The solver comes from Core's extension, triggered because OptimizationOptimJL is a dependency.

### 5.3 Files
- `src/data/extracting.jl`, `src/data/stations.jl`, `src/utilities.jl`, `src/plot_recipes.jl`: kept as they are. Verify that `distance_x_to_y` uses `station_y.LON` (already fixed in bb4d8bf) and add a test.
- `src/data/readers.jl`:
  ```julia
  abstract type StationSource end; struct INRAE <: StationSource end; struct ECA <: StationSource end; struct MeteoFrance <: StationSource end
  read_stations(::INRAE, files::AbstractVector{<:AbstractString}; impute = Symbol[], warn_missing = false) -> DataFrame
  # URLs (startswith "http") → Downloads.download to tempname(); each file via collect_data_INRAE(f; show_warning = warn_missing, impute_missing = impute);
  # drop :CO2; vcat; columns DATE, STAID, RR, TN, TX, QQ, ETPP
  read_stations(::ECA, staids::AbstractVector{<:Integer}, path::AbstractString; var = "RR", dates = nothing, scale = 0.1, url = false, stations_file = nothing) -> DataFrame
  # collect_data_ECA (dated form when `dates = (a, b)`), keep DATE, STAID, var*scale renamed :RR (or var); LAT/LON from stations_file via dms_to_dd when given
  read_stations(::MeteoFrance, args...; kw...) = throw(ArgumentError(...D28...))
  ```
- `src/pretrained.jl`:
  - `pretrained()` returns `[:france10_K4_d1_m1]`;
  - `pretrained(name::Symbol)` reads `pkgdir(@__MODULE__, "assets", "pretrained", "$name.json")` with `JSON.parsefile`, validates exactly like `load_pretrained` in `test/reference/check_pretrained.jl:42-67` (port it), checks the embedded `check` block (A and p_wet at t = 1, 60, 183, 366, rtol 1e-12), and returns `Blocks.FrozenRegimes(SmoothARPeriodicHMM(a, θᴬ, θᴮ, 366), z, dates, string.(STAID), (LAT, LON), name, false)`. SPSM is reached via `Blocks`.
- `src/example_data.jl`: `example_data(:france10_rr)` reads `weather_files/ECA_blend_rr` for the 10 pretrained STAIDs over 1955-12-31…2019-12-31 through `read_stations(ECA(), …; stations_file = "weather_files/stations.txt")`, and returns a DataFrame with DATE, STAID, RR (mm), LAT, LON.
- **WP-U-final deletes:** `src/rain/`, `src/AR1/`, `src/temperature/`, `src/climate_indices.jl` (Core replaces it), `ext/SmoothPeriodicStatsModelsExt/`. During WP-U-a these files are no longer included but stay on disk until the gate.

### 5.4 Tests (`test/runtests.jl`, rewritten)
1. Name resolution: `using StochasticWeatherGenerators, Distributions, SmoothPeriodicStatsModels, DataFrames` in a fresh module (`@eval module M … end`). Every exported name resolves (`isdefined`, no ambiguity warning), except `AR1` (`@test_broken`, D29); `curve`, `fit`, `params`, `loglikelihood` and `Normal` are the same bindings as in SPSM/Distributions.
2. Readers: an INRAE sample file `test/data/INRAE_STATION_TEST.csv` (synthetic: 12 header lines, then columns `NUM_POSTE;AN;MOIS;JOUR;TN;TX;RG;ETPP;RR`, matching `CSV.read(…, header = 13)`'s delimiter detection, 60 days); ECA on `weather_files/ECA_blend_rr/RR_STAID000032.txt`; MeteoFrance error.
3. `pretrained`: shape, path, the check block, malformed-file errors.
4. T0 in ≤ 6 lines on the fixture data (stations 1–3, dates inside 1956–2019): `fit(obs, RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1))))`; simulate with `nsim = 3`; `DataFrame(sims)` has the expected columns.
5. End to end on the paper data:
   - `g = fit(example_data(:france10_rr), RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1)), RR = Rain()); window = Date(1956):Date(2019,12,31))`;
   - the occurrence is reused (`g[:RR].occurrence.reused`); `curve(g, :RR, :p; …)` equals the pretrained `p_wet`;
   - `decode(g, example_data(:france10_rr)).regime == path` (all 23 376 days, so ẑ equals `z_hat_K_4_d_1_m_1.csv`).
6. The Makie extension tests from the legacy `runtests.jl:27-71`, kept.
7. Legacy utilities: `onefy`, `dms_to_dd`, `haversine`, `distance_x_to_y`.

**Commits:** U1 module, Project, readers, pretrained, example_data (WP-U-a, after B1); U2 tests (after B7, R2, W2); **U-final** `git rm` of the legacy dirs, deps cleanup and CHANGELOG, only when all lib test suites pass, including L1/L2/L3. **Exit:** root `Pkg.test()` green; no legacy file left; `test/reference` untouched and still reproducible, since it pins bb4d8bf.

---

## 6. WP-T: tutorials on the 2.0 API (`examples/v2/`)

Write **new files only**:
- `examples/v2/tuto_add_station_variable.jl`
- `examples/v2/tuto_paper.jl`
- `examples/v2/tuto_paper_HMMspatial.jl`

`docs/make.jl` reads only `examples/*.jl` (not recursive), so the docs build is unaffected. Never edit `examples/tuto_*.jl`; swapping them in is P6 and the author's call. Keep the Literate structure (`md"""` blocks, `#src` lines), the plotting code (validate is deferred) and the narrative. Replace only the model code.

**Crop tutorial**

T0 block:
```julia
using StochasticWeatherGenerators, DataFrames, Dates
files = string.("https://forgemia.inra.fr/david.metivier/weather_data_mistea/-/raw/main/INRAE_stations/INRAE_STATION_", [49215002, 80557001, 40272002, 63345002], ".csv")
obs  = read_stations(INRAE(), files; impute = [:RR, :TX, :TN, :QQ, :ETPP])
swg  = fit(obs, RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1))); seed = 1)
sims = simulate(swg, 1986:2035; nsim = 300, seed = 50000, past = Date(1999, 12, 31))
```
Notes:
- The `impute` list is wider than legacy, because 2.0 needs complete data. Say so in the text.
- Then `show(swg)`, a T1 variant mirroring 00-plan §2, `curve`/`transitions`/`correlation` read-outs, and `dicts_simu = Dict(v => sims[v] for v in (:RR, :TN, :TX, :QQ, :ETPP))` (the same D×N×nsim layout as legacy, so the plotting code is unchanged).
- `data_stations` is rebuilt for the plots with `groupby(DataFrame(obs), :STAID)`.
- STICS files are written with `for p in Tables.partitions(sims)`.
- Yields are labelled "computed on the legacy ensemble".

**Paper tutorial**
- `obs = example_data(:france10_rr)`.
- `swg = fit(obs, RegimeHMM(K = 4, RR = Rain(occurrence = Occurrence(memory = 1, season = 1))); window = Date(1956):Date(2019, 12, 31), seed = 1)`.
- Show agreement of `decode(swg)` with the shipped path.
- A frozen alternative: `Regimes(pretrained(:france10_K4_d1_m1))`.
- `transitions`, `curve(…, :p)`, `simulate(swg, 1956:2019; nsim = 1000, seed = 1234)`.
- `fit(obs, WGEN(order = 4); window)`, with the existing plots fed from `sims[:RR]`/`sims[:RO]`.
- An optional K-selection cell `RegimeHMM(K = 2:6)`, not run in docs (`#src`).

**Spatial tutorial**
- Stage 1 stays SPSM code (the `SmoothARPeriodicHMMSpatial` fit, as today).
- Then `regimes = Regimes(hmm_spa, (DATE = dates, z = ẑ); stations = string.(STAID))` and `swg = fit(obs, RegimeHMM(regimes = regimes, RR = Rain(occurrence = Occurrence(from = :regimes))); window)`, so occurrences come from the spatial emission.
- Compare with `Regimes(hmm_ind, …)`; use `StochasticWeatherGenerators.AR1` if needed (D29).

**Verification:** each script runs top to bottom with `julia --project=docs` once U2 lands, with network for the INRAE files. Record run time. A failure is reported, not worked around. **Commit:** T1, the three files, after phase 3.

---

## 7. Code defects fixed (00-plan §4.1), where, and how they are tested

| Defect | Legacy location | Fix in | Test |
|---|---|---|---|
| `cov_ar1` bridging gaps; zero first residual | `src/AR1/fit_mle.jl:264, 271-279` | `blocks/variable.jl` innovations (n ≥ 2 or with past; consecutive complete window) | §2.14 "fixed `cov_ar1`" and the defect-compensated fixture comparison |
| Regime labels by `groupby(:z)` order | `fit_mle_TN.jl:28-29, :63` | `blocks/difference.jl` explicit `k in 1:K` plus D10 | regime-never-visited edge test (K = 3, path without 2) |
| AR(1) default `y₁` reads σ[1,1] | SPSM `src/AR/AR1.jl:159, 185` | D15 in `blocks/variable.jl` | burn-in start uses z₁: stub curves where σ differs by regime; check that the y₀ spread matches σ(z₁) |
| `rand(::AR1{<:AbstractMatrix}, N)` MethodError | SPSM (fixed in 4.2) | not used by Blocks | SPSM tests |
| WGEN cross-year counting | `wgen.jl:84-110` | `occurrence_monthly.jl` `:calendar` | §4.5 cross-year test |
| Ω root-find advancing the RNG | `wgen.jl:180` | `moment_matching.jl` common random numbers plus bisection | same seed gives the same Ω; Ω is deterministic in ω |
| `distance_x_to_y` longitude | `src/data/stations.jl:54-58` (already fixed in bb4d8bf) | kept | §5.4 |

Each row goes into the migration guide in P6.

### Critical Files for Implementation
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators\lib\StochasticWeatherGeneratorsCore\src\interface.jl (plus fitted.jl, simulate.jl, persistence.jl, simcontext.jl): the class protocol Blocks implements
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators\test\reference\make_legacy.jl and fixtures\: the equivalence targets
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators\ext\SmoothPeriodicStatsModelsExt\fit_mle_TN.jl, fit_mle_AR.jl, fit_mle_rain.jl: the legacy fits to port
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\StochasticWeatherGenerators\src\rain\correlations.jl, generation.jl, wgen.jl, src\AR1\fit_mle.jl: the legacy estimators and samplers
- c:\Users\metivier\Dropbox\PC (2)\Documents\dev\SmoothPeriodicStatsModels\src\fit\weighted_hmm.jl, src\fit\ar1.jl, src\fit\distribution.jl, src\initialize.jl, src\AR\AR1.jl: the SPSM 4.2 calls Blocks wraps

---

## 8. CORRECTION (authoritative): `penalty` is renamed `additional_loss`

This section replaces every mention of `penalty` above: decisions D30–D33, Blocks §2.4 and §2.6–§2.14, §3 and §5.2. Apply it as written; the rest of the plan stands.

**Keyword and helpers**
- **Field and keyword.** `additional_loss = nothing`, following NeuralPDE.jl exactly. It goes on `Occurrence`, `Mixture`, `Variable`, `Difference` and `Regimes`, as the last struct field and the last constructor keyword.
- **User loss signature.** SPSM calls it once per M-step subproblem as `additional_loss(phi, θ, p)`:
  - `phi(t, θ)` evaluates the subproblem's seasonal parameters at period index t;
  - `θ` holds its coefficients;
  - `p = (; part, index, T)`.
- **Blocks only passes it through.** It never calls it, and goes through one helper in `src/spsm.jl`:
  ```julia
  _aloss(f) = f === nothing ? (;) : (; additional_loss = f)
  ```
  Every SPSM fit call splats `_aloss(spec.additional_loss)...`.
- **Helpers.** `RidgePenalty(λ)`, `DifferencePenalty(λ; order = 2, cyclic = true)` and `CurvePenalty(λ; order = 2)` are SPSM types.
  - The umbrella re-exports them, guarded by `@static if isdefined(SPSM, :X)`.
  - Blocks does not export them.

**Rules (they replace D30–D33)**
- **D30.**
  - Every SPSM fit call in these paths splats `_aloss(...)`: Occurrence (trig fit given ẑ), Mixture, AR1, the Difference marginal, and the Regimes Baum-Welch (`fit(SeasonalFit, …; _aloss(src.additional_loss)...)`).
  - `SPSM.initialize` never receives it.
- **D31.**
  - With `season = Monthly()`, an `additional_loss` raises `not_available("additional_loss with Monthly() tables")`.
  - The Difference coupling ρ(t) never receives it; only the Gamma marginal does.
- **D32.** `_encode` writes the three helpers as tagged NamedTuples:
  - `(additional_loss = "RidgePenalty", λ = …)`;
  - `(additional_loss = "DifferencePenalty", λ, order, cyclic)`;
  - `(additional_loss = "CurvePenalty", λ, order)`.

  `_decode` rebuilds them through SPSM. Read the field names from SPSM's source.
  - Any other non-`nothing` value makes `to_plain` throw, before anything is written: `ArgumentError("a user additional_loss function cannot be saved; refit after loading, or use RidgePenalty/DifferencePenalty/CurvePenalty")`.
- **D33.**
  - The trait `has_additional_loss(b)::Bool` replaces `ispenalized`. It is true for a block whose own field is set, for a `Rain` whose occurrence or amount field is set, and for `Regimes` whose field is set.
  - `FitInfo.history` stores `additional_loss::Bool`.
  - `aic`, `aicc` and `bic` (`by = :total` and `:block`) on `FittedGenerator{<:AbstractProductClass}` throw `ArgumentError("aic/bic are not available when a block or the regimes use additional_loss (effective degrees of freedom are not computed in this version); blocks: …")`.
  - A K range combined with `Regimes(additional_loss = …)` throws at resolve.
  - `loglikelihood(g)` still returns the unpenalized value.
- **Show.**
  - `additional_loss` is printed only when non-`nothing`.
  - Helpers print as their constructor call; a user function prints as `#= user function =#`, and that spec is excluded from the show round-trip test.
- **Protocol.** `FitContext` gets a field `additional_loss::Any`, filled from the block spec. `p.index` is opaque to Blocks. A future joint or cross-cell fit then needs no protocol change.

**Tests** (gated on `isdefined(SPSM, :RidgePenalty) && isdefined(SPSM, :CurvePenalty)`)
- `RidgePenalty(1.0)` on `Variable` changes the AR(1) coefficients.
- `CurvePenalty(10.0)` lowers the curve roughness.
- A user `f(phi, θ, p) = 0.0` reproduces the unpenalized fit bitwise, and `p.part` and `p.T == 366` are observed inside it.
- JSON round-trip of each of the three helpers.
- A user function makes `save_generator` throw before any file is written.
- `bic(g)`, `aic(g)` and `bic(g; by = :block)` throw for each launch block in turn and for `Regimes`.
- `Occurrence(season = Monthly(), additional_loss = RidgePenalty(1.0))` raises `not_available`.
- WP-R: `Regimes(K = 2:3, additional_loss = RidgePenalty(1.0))` through `RegimeHMM` throws at resolve.
