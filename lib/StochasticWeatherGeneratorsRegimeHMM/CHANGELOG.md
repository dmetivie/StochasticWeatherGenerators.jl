# Changelog

## [1.0.1] - Unreleased

### Changed before the first release
- `RegimeHMM(; K, regimes, kinds, others, preset, blocks...)` has no `estimation`, and `K` is one number: the estimators
  are those of `fit(model, data, TwoStage(…))`, and `bic`, `aic` and `icl` compare the fits of several `K`. The
  likelihood of a fit is a set of terms, so the `likelihood_kind` below is gone.

### Fixed
- `likelihood_kind` of a `RegimeHMM` instance is as weak as its declared blocks and regimes: `:composite` with a
  composite dependence of the rain amounts and `:mc_noisy` with `Regimes(emission = Spatial())`. The kind of the type
  `RegimeHMM` stays `:plugin`.

## [1.0.0] - Unreleased

### Added
- `RegimeHMM(; K, regimes, estimation, kinds, others, preset, blocks...)`: the regime-switching generator as a class on
  the product engine. A variable without a block gets the block of its kind (the `:legacy` preset: the model of the legacy
  tutorial), `K` can be a range selected by BIC, and `RegimeHMM(base; overrides...)` copies a class with changes.

### Verified against the legacy code
- L1: with the true regimes frozen, every block of `RegimeHMM` matches the legacy fits (rain occurrence at 1e-6, amounts at
  1e-4, copula at 1e-8, AR(1) and Gamma coefficients at 1e-4); learned regimes from the legacy starting point give the
  legacy HMM and the legacy Viterbi path.
- L2: given the legacy noise, the regimes and the state of the first day, TX, TN, QQ and ETPP equal the legacy samplers
  (1e-12 for the AR(1) variables, 1e-10 for TN).
- L3: 300 members over 2007-2008 against the legacy ensemble: of 359 finite summary statistics none has a z-score of the
  ensemble means at or above 4 (criterion: at most 1 % at or above 4 and none at or above 6).

### Budget (decision D35)
`bench/budget.jl`: 37 synthetic stations, frozen K = 4, 50 years x 300 members written to a sink on 4 threads,
with the default blocks (RR, TX, TN, QQ, ETPP), on a loaded machine (other Julia sessions running):

| | Result | Target |
|---|---|---|
| `simulate` (202 719 300 rows) | 7.98 min (479 s) | at most 15 min |
| peak memory (`Sys.maxrss()`, fit included) | 1.54 GB | at most 3 GB |
| `fit` (1096 days of data) | 111 s, 1.03 GB | not part of the target |

The target is met.
