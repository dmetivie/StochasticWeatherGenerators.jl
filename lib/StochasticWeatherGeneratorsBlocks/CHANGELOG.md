# Changelog

## [1.0.0] - Unreleased

### Added
- Block protocol (`public`, experimental): `AbstractBlock`, `AbstractPart`, `fit_block`, `simulate_block!`, `outputs`,
  `inputs`, `memory`, `scope`, `innovations`, `nparams`, `FitContext`, `BlockSimContext`, `BlockOutput`.
- Spec types: `Regimes`, `NoRegimes`, `FrozenRegimes`, `Rain`, `Occurrence`, `Mixture`, `Variable`, `Temperature`,
  `AR1`, `Difference`, `MultisiteGaussian`, `PairwiseRank`, `PearsonResiduals`, `MomentMatching`, `Monthly`,
  `TwoStage`, `ProductGenerator`, with validation, runnable `show` and field-wise `==` and `hash`.
- `additional_loss` keyword on `Occurrence`, `Mixture`, `Variable`, `Difference` and `Regimes`.
- Product engine: `AbstractProductClass`, `product`, `expand`, resolve-time validation (unique outputs, dependency
  order, cycles, learned regimes need one `Rain`, `independent = :last`), fitted parameter types and read-outs
  (`nregimes`, `simulated_variables`, `component`, `transitions`, `regime_model`, information-criterion refusal with
  `additional_loss`).
- Reserved slots that raise "not available": `Seasons`, `LatentAR1`, `ICL`, `Posterior`, node-based seasons, structured
  dependence, soft weights.

### Not yet
- Fits and samplers (commits B2 to B7): regimes, rain, AR(1), difference, persistence of fitted parameters, curves,
  `correlation`, `decode`, `bic(g; by = :block)`.
