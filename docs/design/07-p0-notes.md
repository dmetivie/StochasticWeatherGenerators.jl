# P0 "safety net": notes

Phase P0 of `00-plan.md` §8, on branch `evolution`. Local commits only.

## Status

| Item | Status |
|---|---|
| Stray `docs/design/-X` | Not present on `evolution`; nothing to delete. |
| CI | `.github/workflows/CI.yml`: projects `.`, `lib/StochasticWeatherGeneratorsCore`, `…Blocks`, `…RegimeHMM`, `…WGEN` × Julia `1.12`, `1`; `julia-buildpkg`/`julia-runtest` with `project:`; coverage of `<project>/src` to Codecov. A project without `Project.toml` is skipped with a notice. |
| TagBot | Root job unchanged (token + `DOCUMENTER_KEY` ssh), plus the standard `permissions` block, the `lookback` input and a `TagBot-libs` job over a `subdir` matrix of the four launch libraries. |
| Dependabot | Julia directories `/`, `/docs`, `/test`, `/lib/*`, `/lib/*/test`; `StochasticWeatherGenerators*` ignored (path `[sources]`); `test/reference` left out on purpose. |
| `test/reference` | Environment pinned to legacy SWG `bb4d8bf` + SPSM 4.1.0, committed Manifest, `make_legacy.jl`, 21 fixture files, README. Two runs give byte-identical files. |
| Pretrained artifact | `assets/pretrained/france10_K4_d1_m1.json` + README, converter `test/reference/make_pretrained.jl`, check `test/reference/check_pretrained.jl`. |
| STICS weather ensemble | Does not exist; nothing fabricated (below). |
| Météo-France download at load time | Already disabled in `bb4d8bf` (`src/data/extracting.jl`, the functions and `df_api_url` are inside a `#= … =#` block). Not touched. |
| Legacy root tests | 81/81 pass (see Verification). |

## Findings

### Legacy reference environment

- `[sources] StochasticWeatherGenerators = {url = "../..", rev = "bb4d8bf3…"}` resolves offline:
  Pkg 1.13 reads a relative url against the Manifest's folder and records
  `repo-url = "../.."`, `git-tree-sha1 = "a79270e7…"` (the tree of `bb4d8bf`). Checked from the
  repository root as well as from `test/reference`.
- On Windows, `Pkg.add`/`Pkg.update` rewrite the url as `"..\\.."`, which changes the Manifest's
  `project_hash`. The committed files use `"../.."` with the matching hash; the README says how
  to restore it.
- The data generator and the samplers only use seeded `StableRNG`s; the fits, the ensemble of
  300 members and every file are byte-identical across two runs.
- Every legacy function of the task ran: `SmoothPeriodicStatsModels.fit_mle_RO`, `fit_mle_RR`,
  `cor_RR`, `cov_RR`, `fit_AR1` (both branches), `cov_ar1`, `fit_TN`, `cor_groupbyTXTN`,
  `fit_markov_chain`, `fit_wgen`, `simulate_markov_gaussian`, `rand(::wgen, …)`, the SPSM 4.1
  occurrence HMM (`fit_mle` converged in 244 iterations; Viterbi agrees with the true regimes on
  82.7 % of the days), `rand_RR`, the joint AR(1) `rand`, `rand_cond`.
- Pathwise (L2) reproduction given the saved noise is exact for the joint AR(1) (`TX`, `QQ`,
  `ETPP`), for `rand_cond` once written as `muladd(√(1-ρ²), η, ρϵ)` (Distributions draws
  `Normal(μ, σ)` as `muladd(σ, randn(rng), μ)`; `ρϵ + √(1-ρ²)η` differs in the last bits), and
  for the WGEN thresholding of `U`.
- Legacy behaviour recorded, not fixed: `fit_mle_RO` exported but undefined in SWG 1.4.0;
  `cov_ar1` keeps a zero first residual; `rand_RR` drops the copula in regime `K`; `fit_TN` and
  `cor_groupbyTXTN` return fits in sorted regime order; with `p = 4`, one `fit_Ω` root find has
  no sign change ("Fail with ρ = 0.187…") and October's `Ω` is replaced by its nearest
  correlation matrix.

### Pretrained artifact

- `hmm_fit_K_4_d_1_m_1.jld` (written by SPSM 4) stores `Y_param` in the SPSM ≥ 4 convention:
  `logistic(+X θᴮ)` gives `succprob.(hmm.B)` exactly (max error 0), `logistic(-X θᴮ)` misses by
  0.996; `Q_param` gives `hmm.A` to 2.2e-16. The JSON stores `θᴮ` as is.
- Viterbi re-run offline (`weather_files/ECA_blend_rr`, 10 stations, 1955-12-31 as `Y_past`):
  the decoded path equals `z_hat_K_4_d_1_m_1.csv` on all 23 376 days, although the CSV was last
  committed in 6a942cc (2024) and the `.jld` in 647dd83. `source.viterbi_agreement = 1.0`, so no
  re-decoded path is stored.
- `check_pretrained.jl` rebuilds an SPSM 4.1 `SmoothARPeriodicHMM` from the JSON and matches the
  `.jld` model to 1e-12 on `a`, `A` (4×4×366) and `succprob.(B)` (4×366×10×2), checks the
  embedded `check` block, and rejects malformed files with `ArgumentError`.
- The model covers 10 stations (STAID 32, 33, 39, 203, 737, 755, 758, 793, 11244, 11249), not 37.
  The name follows `00-plan.md` (`france10_K4_d1_m1`), not `france_eca37` of `01-unified-design.md`.

### STICS weather ensemble (crop tutorial)

- `assets/tuto_2/results_yield.jld` holds one key, `res_YIELDs`: a 300 × 4 `Matrix` of
  `Vector{Union{Missing, Float64}}`, 50 yearly yields each, no missing value (60 000 yields).
  sha256 `cf5c9b98bb434772d7535c1cb1853f964a3b582fc525066f90f8ba6791aa5b68`, 20 421 879 bytes,
  last changed in 647dd83.
- The weather ensemble those yields were computed on (`dfs_simus`, 300 members × 4 INRAE
  stations × 50 years) is not in the repository, not in its history (`git log --all` over
  `assets/` shows only the `.jld`/CSV model files, the yield file and a gif), and not in the
  local STICS work folder, which keeps only the last run's `climat.txt` and an older
  `results_yield.jld` (2025-01-14, other hash).
- It cannot be regenerated bit for bit: it came from the global `Random.seed!(50000)` stream
  through the then-current Manifest and Julia version (not recorded), on INRAE station files
  downloaded at run time, and STICS itself is an external INRAE program.
- Options for the author: (1) ship a copy if one exists elsewhere; (2) generate a new seeded
  legacy ensemble in `test/reference`, rerun STICS, and ship the hashed pair; (3) keep the yields
  as illustrative, labelled "computed on the legacy ensemble", and assert only their hash.

## Deviations from the agent plans

- Branch `evolution` (the plans sometimes say `next`); HEAD was `9c947de`, not `b6ca90c`.
- CI lists the 4 launch libraries + umbrella (00-plan §1.1), not the deferred
  `…CensoredGaussian` of the fixer plan; the presence guard makes later additions a one-line edit.
- TagBot lists the four libraries active instead of Core only: the file only runs from the
  default branch, where all four exist after the merge; an unregistered package is skipped by
  TagBot. Tags of libraries registered from `evolution` before the merge need a
  `workflow_dispatch` run with a larger `lookback` after it.
- No edit of `src/data/extracting.jl` (lazy Météo-France table): the code is inside a comment
  block, nothing downloads at load time, and the legacy `src` is replaced by the umbrella.
- No Aqua or `@time_imports` budget on the legacy root: it is not Aqua-clean (undefined export
  `fit_mle_RO`) and is replaced at cutover; these belong to each `lib/X` test suite.
- No high-precision Monte Carlo reference for WGEN `Ω` (optional in the plan): left to P5.
- The legacy samplers use the fitted HMM transitions with the `fit_mle_RO` emissions, as in
  `tuto_add_station_variable.jl`; fits are on the true regimes, independent of the HMM fixture.

## Verification

- `julia --project=. -e "using Pkg; Pkg.test()"` at the root failed while loading SPSM: the
  gitignored root Manifest dev-links `../SmoothPeriodicStatsModels`, which another track is
  editing (`src/initialize.jl` missing at that moment). On a clean `git archive HEAD` copy with
  the same Manifest but SPSM 4.1.0 from the registry: 81/81 pass (2 min 35 s).
- `julia --project=test/reference test/reference/make_legacy.jl` twice: identical bytes for all
  21 files, 2 to 4 minutes per run.
- `julia --project=test/reference test/reference/make_pretrained.jl`: θᴮ as stored, Viterbi
  agreement 1.0; a second run changes nothing but an edited comment string.
  `julia --project=test/reference test/reference/check_pretrained.jl`: 27/27 pass.
- The three workflow and config files parse with YAML.jl.

## Open issues

- Pushing `master`/`evolution` is the author's call; the reference environment needs a clone
  that contains `bb4d8bf` (a future CI job on it needs `fetch-depth: 0`).
- `CODECOV_TOKEN` is not verified to exist in the repository secrets.
- Blocks' development `[sources]` link to `../../../SmoothPeriodicStatsModels` will fail in CI
  until it is replaced by a registered compat (00-plan §1).
- The root Manifest dev-links the sibling SPSM checkout, so local root tests follow that
  checkout's state.
- The `tuto_3` `.jld` and `results_yield.jld` are not converted to plain formats; the forward-
  backward posterior of the frozen regimes is not shipped; STICS ensemble (author decision).
