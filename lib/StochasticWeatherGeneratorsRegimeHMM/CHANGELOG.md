# Changelog

## [1.0.0] - Unreleased

### Added
- `RegimeHMM(; K, regimes, estimation, kinds, others, preset, blocks...)`: the regime-switching generator as a class on
  the product engine. A variable without a block gets the block of its kind (the `:legacy` preset: the model of the legacy
  tutorial), `K` can be a range selected by BIC, and `RegimeHMM(base; overrides...)` copies a class with changes.
