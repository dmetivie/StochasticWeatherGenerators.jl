# Design

The design documents of version 2.0 are in the repository, in [`docs/design/`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/tree/master/docs/design). They are for contributors: they explain why the packages are built as they are, and what is planned.

## The plan

[`00-plan.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/00-plan.md) is the plan of the release, and the reference of these pages:

- the architecture: the monorepo of four packages and the umbrella, the documentation, the tests and the release process;
- the public API at three levels (impact modelers, applied statisticians, experts) and the verbs;
- the semantics of the data, the calendar, the initial conditions, the random numbers and the persistence;
- the launch models and the defects they fix;
- the **extension points** reserved now, and the **catalogue of deferred models** (section 4.3) that plug into them in later releases: the generic atom at zero, the censored latent AR(1), non-Gaussian copulas, soft-weight estimation, the censored latent Gaussian class, MSTWeatherGen and `validate`;
- the changes of SmoothPeriodicStatsModels 4.2 and 5.0, the equivalence tests against the previous version, and the phases of the work.

## Background documents

| Document | Content |
|---|---|
| [`01-unified-design.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/01-unified-design.md) | the merged design the plan follows, with the improved blocks of the later releases |
| [`02-state-of-the-world.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/02-state-of-the-world.md) | the survey of the code before the redesign |
| [`03-critiques.json`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/03-critiques.json) | the issues that reviewers raised against the design, and their resolution |
| [`04-research-monorepo.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/04-research-monorepo.md) | the monorepo: workspaces, tests, documentation and registration |
| [`05-research-codepaper.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/05-research-codepaper.md) | the spatial model of the paper code, mapped onto the architecture |
| [`06-research-mstweathergen.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/06-research-mstweathergen.md) | MSTWeatherGen, a seasonal and improved version, and what it needs |
| [`07-p0-notes.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/07-p0-notes.md) | the notes of the first phase: CI, the reference fixtures and the pretrained regimes |
| [`08-stage-b-plan.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/08-stage-b-plan.md) | the implementation plan of the blocks, the classes and the tutorials |
| [`09-stage-c-plan.md`](https://github.com/dmetivie/StochasticWeatherGenerators.jl/blob/master/docs/design/09-stage-c-plan.md) | the implementation plan of the rain model of the paper: spliced amounts, spatial regimes and the conditional rain field |
| `10-design-A.md` to `10-design-D.md` | the four independent designs that the unified design merges |

## Contributing a model

A new model is a block (`AbstractBlock`) or a class (`AbstractGenerator`), written against the protocols of the [Blocks](api/blocks.md) and [Core](api/core.md) packages. The deferred models of the plan, and the places they plug into, are listed on the pages of the [rainfall](models/rain.md#Deferred-models) and [other variables](models/others.md#Deferred-models) models. Open an issue or a pull request to discuss a model.
