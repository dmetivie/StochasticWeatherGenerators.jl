# Changelog

## [1.0.0] - Unreleased

### Changed before the first release
- `fit(gen, data, alg = default_algorithm(gen); window, seed, solver, verbose)`: the algorithm is positional, after
  the data. A class implements `fit_generator(gen, data, alg; past, seed, rng, solver, verbose)` and may define
  `default_algorithm(gen)` and `resolve_algorithm(gen, alg, data)`. `AbstractFitAlgorithm`, `Chain(stages...)` and
  `stages(x)` are the algorithm types; `fitalgorithm(g)` is the resolved algorithm, saved with the generator.
- Likelihood terms: `LikelihoodTerm(loglikelihood, dof, nobs; objective, numerics, penalized)` in
  `FitInfo.likelihood`, one per part. `loglikelihood`, `dof`, `bic`, `aic` and `aicc` take `by = :total`,
  `:components` or a term name; a total needs one objective, and a criterion refuses composite and penalized terms.
  `likelihood_kind` is removed. `icl(g)` is declared for the classes with regimes. `FitInfo.flags` holds what a fit
  flags.
- Saved files are of format 2; a file of format 1 is refused with "refit".
- `check_count`, `check_positive` and `check_distances` (public) validate the arguments of the classes.
- `Day360` maps each month of 30 days on the days of the same month of the 366-day index, so that a month keeps its
  own period indices; 15 and 16 February share one.

### Added
- `WeatherData` from wide or long Tables.jl tables, 3-D arrays (gridded data) or NamedTuples of matrices:
  variable aliases and kinds, site metadata, `coords`, `distances` (haversine, R = 6371 km), `data[a:b]`, `merge`.
- Calendars `Leap366`, `NoLeap365`, `Day360`; `check_complete` and the default common window.
- `fit(data, alg; window, seed, solver, verbose)` returning a `FittedGenerator` (`spec`, `params`, `fitinfo`,
  `loglikelihood`, `dof`, `nobs`, `aic`, `aicc`, `bic(g; by)`, `likelihood_kind`, `g[:var]`).
- `simulate([rng,] g, dates | years; nsim, seed, members, past, burnin, given, sink, chunk, threads, eltype)` and
  `rand`, returning a `WeatherSimulation` (lazy Tables.jl table, `partitions`, `members`, `member`, `provenance`).
  `past` holds the past observations, a table or `WeatherData` ending the day before the first date; the latent states
  never come from it, and a date is an `ArgumentError`. `given` needs `past` unless the class declares the capability
  `given_without_past`.
- Read-outs `transitions`, `correlation`, `regime_model`, `decode` for classes that provide them.
- `save_generator` / `load_generator` (JSON with type tags, `to_plain`, `from_plain`, `register_type`; no `eval`).
- Climate indices `longest_spell`, `pmf_spell`, `VCX3`, `monthly_agg`.
- Class-author protocol (`public`, experimental): `AbstractGenerator`, `fit_generator`, `simulate_member!`,
  `resolve`, `requested_variables`, `declared_kinds`, `capabilities`, `timestep`, `regime_source`, `nregimes`,
  `component`, `simulated_variables`, `bic_by`, `FitInfo`, `SimContext`, `SimBuffer`, `stream`, `default_solver`.
