# Changelog

## [0.1.0] - Unreleased

### Added
- Statistics of a `WeatherData` as column tables: `wet_probability`, `mean_wet_amount`, `monthly_mean`, `monthly_std`,
  `monthly_total_quantile`, `monthly_total_std`, `mean_spell`, `spell_distribution`, `station_quantile`,
  `pair_probability`, `amount_correlation`, `correlation_by_distance`, `region_share_pmf` and `region_share_autocor`.
- `compare`, which sets a statistic of the data against that of the members of a `WeatherSimulation`, with the scores
  `crps`, `energy_score` and `variogram_score` and their values on the members themselves.
- `split_years`.
