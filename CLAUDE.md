# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

StochasticWeatherGenerators.jl (SWG) defines, fits and simulates stochastic weather generators (multisite daily rain,
temperature and other variables, driven by seasonal hidden-Markov "regimes"). Version 2.0.0 (unreleased) is a monorepo:
the root package is a thin umbrella over libraries in `lib/`, and the seasonal statistics come from the sibling
checkout `../SmoothPeriodicStatsModels` (SPSM).

## Commands

Every package is its own Julia project and has its own `test/` (and `Project.toml` declared as a workspace member).
Julia ≥ 1.12. CI (`.github/workflows/CI.yml`) runs the umbrella and each library separately, on 1.12 and latest.

- Umbrella tests: `julia --project=. -e "using Pkg; Pkg.test()"`
- One library: `julia --project=lib/StochasticWeatherGeneratorsBlocks -e "using Pkg; Pkg.test()"` (same for `Core`,
  `RegimeHMM`, `SpaceTime`, `MSTWeatherGen`, `Wilks`).
- One test file: there is no filter. A library's `test/runtests.jl` includes its files inside one `@testset`, after
  `test/helpers.jl`. To run one file, run the project's `test/` environment (`--project=<lib>/test`), evaluate the
  `using`/`include("helpers.jl")` lines of its `runtests.jl`, then `include` the file.
- Docs: `julia --project=docs docs/make.jl`. It renders the Literate scripts `examples/v2/tuto_*.jl` into
  `docs/src/examples/` (regenerated, do not edit there), executes them with Documenter, and links SPSM's docs through
  InterLinks. The tutorials are slow.

## Architecture

**The package graph** (`[sources]` path entries in each `Project.toml`; a change in a lower package reaches the others
at once):

```
SmoothPeriodicStatsModels (../SmoothPeriodicStatsModels, path outside the repo)
Core  ←  Blocks  ←  RegimeHMM, Wilks, SpaceTime  ←  MSTWeatherGen (also uses SpaceTime)
```

- **Core**: the interface. `WeatherData`, calendars (`Leap366`, `NoLeap365`, `Day360`), the generator protocol
  (`AbstractGenerator`, `fit_generator`, `simulate_member!`), `fit(gen, data, alg)`/`simulate`, the algorithm types
  (`AbstractFitAlgorithm`, `default_algorithm`, `Chain`), likelihood terms, ensemble `WeatherSimulation`,
  Tables.jl output, persistence (`save_generator`/`load_generator`), read-outs, climate indices. It re-exports
  StatsAPI's `fit`, `params`, `loglikelihood`, …
- **Blocks**: the product engine. A `ProductGenerator` is a set of blocks (`AbstractBlock`: `Rain` with its
  `Occurrence` and `Mixture` parts, `Temperature`, `AR1`, `Difference`, …) given regimes (`Regimes`/`NoRegimes`) and
  a dependence (`MultisiteGaussian`, …). The models hold the law only; the estimators (`BaumWelch`, `SpatialEM`,
  `MaximumLikelihood`, `PairwiseRank`, …) go in the algorithm `TwoStage(; regimes, decode, blocks...)`, whose tree
  mirrors the slots of the blocks (`product/algorithm.jl`). `protocol.jl` defines what a block implements;
  `src/spsm.jl` is the only place that wraps SPSM calls (this is the file to touch when an SPSM call changes).
- **RegimeHMM**, **Wilks**: the classes `RegimeHMM` and `Wilks1998`, fitted by `fit(model, data[, alg])`, each returning
  a `FittedGenerator`.
- **SpaceTime**, **MSTWeatherGen**: the spatial rain field and MSTWeatherGen. They are **not** dependencies of the
  umbrella (absent from the root `[deps]`), but docs and tests load them.
- **Umbrella** (`src/`): re-exports Core, Blocks, `RegimeHMM` and `Wilks1998`; adds the data readers (`read_stations` for
  `INRAE`/`ECA`/`MeteoFrance`), pretrained regimes, `example_data`, and plot functions whose methods live in the
  package extensions `ext/MakieExt` and `ext/GeoMakieExt`.

**Exports are tested exactly.** `test/runtests.jl` holds `EXPECTED_EXPORTS` and compares it with the module's exported
names, and checks that every name resolves next to `Distributions`, `SmoothPeriodicStatsModels` and `DataFrames`
without a clash (`AR1` is a known `@test_broken`). Adding or renaming an export means editing that list.

**Fitting needs a solver stack loaded.** The umbrella imports `ForwardDiff`, `Optimization`, `OptimizationOptimJL` and
`SimpleNonlinearSolve` so that SPSM's fitting extensions activate. A library used alone (its tests do this) must load
them itself.

**Seasonal and period conventions** come from SPSM (period index `t ∈ 1:T`, `n2t`, `additional_loss` penalties such as
`RidgePenalty`, `DifferencePenalty`, `CurvePenalty`). `Day360` is only
partly supported; known gaps are listed in `todo.md`.

## Versions and downstream use

- `docs/migration/` holds `names_*.txt` dumps of the exported names per version and the scripts that build the
  version-1 → 2.0 migration page. `test/migration.jl` and `test/reference/` hold the equivalence fixtures against
  version 1.
- Design documents are in `docs/design/` (`00-plan.md` is the reference). `todo.md` lists deferred work, including
  changes that would alter the last digits of simulations.
- Each library has its own `CHANGELOG.md` (Keep a Changelog). Development happens on the `evolution` branch here and in
  SPSM; CI runs on `master`, `evolution` and PRs.

## Conventions

- Reuse established SciML/Julia names and call forms (`solver`, `additional_loss`, `adtype`).
- Docstrings are short: one short opening sentence that says what the function does, with no rationale or change
  narration. The block protocol is marked "Experimental: may change in minor releases".
- Tests should hunt edge cases, not only round trips. Do not add a regression test for each one-off fix.
- Each library's `test/aqua.jl` runs Aqua: new dependencies need a `[compat]` entry and no unused or stale ones.
