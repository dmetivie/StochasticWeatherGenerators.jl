# Changelog

## [1.0.0] - Unreleased

### Added
- `WGEN(; order, season, amount, copula, counting)`: the WGEN rain-occurrence generator as a class on the product
  engine, with monthly closed-form transition tables, a Gaussian copula fitted by moment matching, and the occurrence
  as the variable `RO`.

### Changed from the legacy `fit_wgen`
- Transitions are counted on the true previous day, so the 31 December to 1 January transition belongs to January
  (`counting = :legacy` restores the legacy counts).
- The latent correlation is found by bisection on common random numbers instead of a root find on a fresh Monte Carlo
  draw at each evaluation: the same seed gives the same matrices, and a pair without sign change is reported.
