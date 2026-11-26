# Changelog

## [1.0.0] - Unreleased

### Added
- Block protocol (`public`, experimental): `AbstractBlock`, `AbstractPart`, `fit_block`, `simulate_block!`, `outputs`,
  `inputs`, `memory`, `scope`, `innovations`, `nparams`, `FitContext`, `BlockSimContext`, `BlockOutput`.
- Spec types: `Regimes`, `NoRegimes`, `FrozenRegimes`, `Rain`, `Occurrence`, `Mixture`, `Variable`, `Temperature`,
  `AR1`, `Difference`, `MultisiteGaussian`, `PairwiseRank`, `PearsonResiduals`, `MomentMatching`, `Monthly`,
  `TwoStage`, `ProductGenerator`, with validation, runnable `show` and field-wise `==` and `hash`.
- Product engine on `AbstractProductClass` (`product`, `expand`, `with_regimes`): resolve-time validation (unique
  outputs, dependency order, cycles, learned regimes need one `Rain`, `independent = :last`), `fit_generator`,
  `simulate_member!`, conditioning on `given` values, and the test hooks `simulate_noise` and `simulate_block_noise`.
- Regime sources: none, frozen from a SmoothPeriodicStatsModels HMM and its path (overlap with the data, `Leap366`),
  learned by Baum-Welch with `K` selected by BIC over a range and regimes ordered by wetness.
- Blocks: `Rain` (occurrence reused from the regimes or refitted given them, seasonal exponential and heterogeneous
  amount mixtures, Gaussian copula by regime, month or pooled), `Variable`/`Temperature` (seasonal AR(1), `clip`,
  Pearson-residual dependence) and `Difference` (Gamma difference coupled to the innovation of its parent).
- `additional_loss` keyword on `Occurrence`, `Mixture`, `Variable`, `Difference` and `Regimes`, passed to the
  SmoothPeriodicStatsModels fits; `aic`/`aicc`/`bic` are refused when it is set.
- Read-outs: `component`, `transitions`, `regime_model`, `decode(g[, data])`, `curve`, `correlation`,
  `bic(g; by = :block)`, `marginal`.
- JSON persistence of generators (`save_generator`/`load_generator`): spec types, coefficients and every cache are
  rebuilt on load; the training data and spatial regimes are not saved.
- Reserved slots that raise "not available": `Seasons`, `LatentAR1`, `ICL`, `Posterior`, node-based seasons,
  structured dependence, soft weights, `curve(…; history = true)`.

### Differences from the legacy implementation
- The residual correlation of AR(1) blocks no longer includes the artificial zero first residual and no longer bridges
  gaps (`cov_ar1`); the regime order of the difference fits follows the regime labels, not the order of the data.
- The AR(1) burn-in starts at the stationary law of the first regime; a regime without observations falls back, with a
  warning, to the fit of all days.
- Amount quantiles of exponential mixtures use a safeguarded Newton-bisection (relative precision 1e-13).
