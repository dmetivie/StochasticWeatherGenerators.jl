# StochasticWeatherGenerators.jl

A Julia package to define, fit and generate from Stochastic Weather Generators (SWGs).

## Stochastic Weather Generators

Stochastic Weather Generators (SWGs) are statistical models designed to simulate realistic sequences of weather variables, such as rainfall or temperature, by capturing key statistical properties observed in training data. SWGs are calibrated to reproduce important features like spatial and temporal correlations, frequency and intensity of extremes, and seasonal patterns.
Simply put, they are like random number generators but for weather data.

```@raw html
<img src="https://raw.githubusercontent.com/dmetivie/StochasticWeatherGenerators.jl/master/docs/src/assets/fig_swg_dice.svg" width="95%" alt = "Illustration of a SWG"/>
```

SWGs are used to assess climate variability and change, especially for analyzing rare or extreme events. They provide synthetic weather data for driving impact models in fields such as hydrology, agriculture, ecology, energy, and insurance, enabling robust risk assessments under current and future climate scenarios.

For more background, see the [IPCC note on weather generators](https://www.ipcc-data.org/guidelines/pages/weather_generators.html).

### Difference with (physics based) climate models

Climate models are based on physical principles, relying mostly on partial differential equations (PDEs) to simulate the dynamics of the atmosphere, oceans, and land surfaces. These models discretize the entire Earth into a grid and solve for many variables (e.g., temperature, pressure, humidity) at each grid point.

- This approach is computationally intensive and typically very slow, especially for generating large ensembles or long time series.
- Climate models often struggle to accurately reproduce rare or extreme events due to limitations in spatial resolution and the complexity of underlying processes.

These models are essential for understanding long-term climate trends, feedback mechanisms, and interactions between different components of the Earth system. They are used for climate projections, scenario analysis, and understanding the impact of climate change. In particular, simulations from these models are used in the IPCC reports.
In Julia there is the [CliMA organization](https://github.com/CliMA) that is building a new Earth system model.

In contrast, **Stochastic Weather Generators** provide a **fast** and **flexible** way to generate synthetic weather sequences only for **a few variables of interest** and for the **desired spatio-temporal resolution** making them suitable for impact studies.

## Version 2: fit a class of models, simulate an ensemble

The models are classes: `fit(RegimeHMM(), data)` and `fit(Wilks1998(), data)` both return a [`FittedGenerator`](@ref), and `simulate(generator, dates; nsim, seed)` returns a [`WeatherSimulation`](@ref), a Tables.jl table.
The model says what the generator is, and an optional third argument of `fit`, the algorithm, says how each part is estimated: see [Fitting: models and algorithms](fitting.md).

- [`RegimeHMM`](@ref): the multisite, multivariable model of the paper tutorial. A hidden Markov model of rain occurrence gives the weather regimes, and each variable is modelled given them: rain (occurrence, amounts, Gaussian copula between stations), temperature (a seasonal AR(1)), a lower temperature (a seasonal Gamma difference to the maximum) and positive variables.
- [`Wilks1998`](@ref): the daily multisite rain-occurrence model of [1998_wilks_MultisiteGeneralizationDaily](@cite) and [2009_srisrikanthan_NestedMultisiteDaily](@cite), a Markov chain of order `p` per station and month with a Gaussian copula between stations.

Both are assembled from blocks, so a model can be read, changed and extended: see [Rainfall and regimes](models/rain.md) and [Temperature and other variables](models/others.md).
The models are those of version 1 (code defects aside, see the [migration guide](migration.md)); the package is built so that new models are added without breaking these ones, see the [deferred models](models/rain.md#Deferred-models).
The spatial rain model of the paper is built this way, a `RegimeHMM` with spatial regimes, `EGPD` amounts and a conditional rain field: see [the model](models/rain.md#The-spatial-rain-model-of-the-paper) and its [tutorial](examples/tuto_paper_rain_field.md).
The multivariate space-time generator of [2024_obakrim_MultivariateSpacetimeStochastic](@citet), `MSTWeatherGen`, is a class of its own package, `StochasticWeatherGeneratorsMSTWeatherGen`: see [the model](models/mstweathergen.md) and its [tutorial](examples/tuto_mstweathergen.md).

### Install

```julia
import Pkg
Pkg.add("StochasticWeatherGenerators")
```

### Fit and simulate in a few lines

`example_data(:france10_rr)` is the daily rainfall of ten French stations, and `pretrained(:france10_K4_d1_m1)` the four weather regimes of [2025_gobet_InterpretableSeasonalMultisite](@cite) on these stations.
This fits the rain model of every station given the regimes, on three stations and thirty years to be quick, and simulates three years of three members.

```@example index
using StochasticWeatherGenerators, DataFrames, Dates

obs = example_data(:france10_rr)
three = parse.(Int, pretrained(:france10_K4_d1_m1).stations[1:3])
obs = obs[obs.STAID .∈ Ref(three) .&& Date(1980) .<= obs.DATE .<= Date(2009, 12, 31), :]

swg = fit(RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1))), obs; seed = 1, verbose = false)
sims = simulate(swg, 2010:2012; nsim = 3, seed = 2)
first(DataFrame(sims), 5)
```

With your own stations, `read_stations` reads station files into the table `fit` takes, and the same three lines fit every variable of the table (see [Weather Data](data.md)):

```julia
obs  = read_stations(INRAE(), station_files; impute = [:RR, :TX])   # DATE, STAID, RR, TN, TX, QQ, ETPP
swg  = fit(RegimeHMM(regimes = Regimes(pretrained(:france10_K4_d1_m1))), obs)
sims = simulate(swg, 1986:2035; nsim = 300, seed = 50000)
df   = DataFrame(sims)
```

Printing the fitted generator shows the model that was resolved from the data, as code that you can run again and edit:

```@example index
swg
```

Customise it with the [blocks](models/rain.md): the occurrence memory, the amount distribution, the dependence between stations, the seasonal degree of each parameter, or another class. The algorithm of the fit sets the estimator of each part ([Fitting: models and algorithms](fitting.md)), [penalized fits](additional_loss.md) smooth the seasonal curves, and [Comparing models](comparing.md) reads the criteria of several fits.

### Where to go next

- [Get started](getstarted.md): what to load, the conventions and a first `Wilks1998` and `RegimeHMM` fit.
- [Fitting: models and algorithms](fitting.md) and [Comparing models](comparing.md): the estimators of each part, and the likelihood terms and criteria of a fit.
- [Validating a generator](validation.md): the statistics of simulations against those of held-out years.
- [Tutorials](examples/tuto_paper.md): the paper on multisite rainfall, its spatial variant and the multivariable model with a crop model.
- [Migration from version 1](migration.md): every function exported by versions 1.3.1 and 1.4.0 and what replaces it.
- [API](api/umbrella.md): the packages, and [Design](design.md) for contributors.

!!! note "More models ? => Contribute"
    The objective of this package is not only to show *one* model, but also to propose several classic (and newer) SWG models.
    Hence, **feel free to open an issue or open a PR** with ideas and models.
    This would allow easy model comparison and, in some cases, combination.
