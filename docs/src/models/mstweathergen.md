```@meta
CurrentModule = StochasticWeatherGeneratorsMSTWeatherGen
```

# Several variables in space and time: MSTWeatherGen

```@contents
Pages = ["mstweathergen.md"]
Depth = 3
```

[`MSTWeatherGen`](@ref) is the multivariate space-time weather generator of [2024_obakrim_MultivariateSpacetimeStochastic](@citet), written for the R package [MSTWeatherGen](https://github.com/Chair-Geolearning/MSTWeatherGen). The port follows the model and the paper, in the style of this package, with the defects of the R code fixed and listed [below](#Defects-of-the-R-code-fixed-by-the-port).
Each day has a weather type, given as a path of labels. Given its weather type, the day of every variable at every site is a transform of one latent Gaussian field over the variables and the sites, with a space-time covariance of the weather type and the season. The simulation draws the weather types, then the field day by day by a vector autoregression, then the variables through their margins.

The class is in its own package, because it needs the heavier dependencies of [SpaceTime](../api/spacetime.md). Load it next to the umbrella:

```julia
using StochasticWeatherGenerators, StochasticWeatherGeneratorsMSTWeatherGen

model = MSTWeatherGen(
    regimes     = weather_types,       # table (DATE, z), labels 1..K; nothing = one label
    season      = Seasons(DJF = (12, 1, 2), MAM = 3:5, JJA = 6:8, SON = 9:11),
    variables   = (RR = ZeroInflated(Empirical()),         # zeros below a threshold
                   FF = Empirical(standardize = 2),
                   TX = Empirical(standardize = 2)),
    transitions = Window(30),          # the paper's window counts
    order       = 1)                   # order M of the vector autoregression
alg  = MSTFit(covariance = PairwiseCensored(pairs = SampledPairs(ncenters = 15, npartners = 15), maxlag = 1))
swg  = fit(model, obs, alg; seed = 0)  # obs: DATE, STAID, LAT, LON and the variables
sims = simulate(swg, 1990:2050; nsim = 10, seed = 1)
```

The model says what the generator is, and the algorithm [`MSTFit`](@ref) how it is estimated: the estimator of the covariance and the shrinkage of the `Parametric` margins. `fit(model, obs)` takes the default `MSTFit()`, whose covariance estimator is the one above. See [Fitting: models and algorithms](../fitting.md).
The [tutorial](../examples/tuto_mstweathergen.md) follows the vignette of the R package on its SAFRAN data, and the functions are in the [MSTWeatherGen](../api/mstweathergen.md) API page.

## The model

Write ``Y_n^{v,s}`` for the variable ``v \in \{1, \dots, p\}`` at the site ``s \in \{1, \dots, D\}`` on the day ``n``, ``z_n \in \{1, \dots, K\}`` for the label of the day and ``t_n \in \{1, \dots, 366\}`` for its period index (`n2t`, the day of the year on the 366-day calendar, February 29 included).

### Weather types

The labels are given as a path, a table of dates and labels `z` from 1 to `K` (`regimes`); they are not learned. A label is the same weather type all year: the weather types of the R package, computed per season, are labels that only occur in their season.
The tutorial's labels are the Viterbi path of the rain-occurrence HMM of `RegimeHMM`; any classification works, as long as every data day has a label.

The labels follow a Markov chain with the transition probabilities ``A_{ij}(t)`` of the period index ``t`` of the first day. `transitions(g)` is the `K × K × 366` array.

- `Window(L)`, the default with `L = 30`, is the estimator of the paper: ``A_{ij}(t)`` is the frequency of the transitions ``i \to j`` between consecutive days whose first day is within `L` days of ``t`` on the cyclic 366-day calendar.
- A season value fits the transitions per season level (counts per level for `Seasons(...)` or `Monthly()`) or as a seasonal multinomial logit of SmoothPeriodicStatsModels (an integer degree or a basis).

A row without transitions takes the frequencies of the next-day labels of its window or level.

### Margins

The margin of a variable is its anamorphosis ``Y = \psi(Z)``, the map that turns a standard Gaussian ``Z`` into the variable [2012_chiles_GeostatisticsModelingSpatial](@cite), whose inverse is ``Z = \Phi^{-1}(F(Y))``. There is one margin per variable, site, label and period index:

| Spec | The law ``F`` | Use |
|:---|:---|:---|
| [`Empirical`](@ref)`()` | the transform of the R package ("truncated ordered quantile normalization"): the plotting positions ``(r - 1/2)/n`` of the mid-ranks, linear between the data, and logistic tails beyond them, fitted by maximum likelihood | one table per (season level, label, site); needs an indicator or constant season |
| `Empirical(standardize = d)` | the same, after removing a smooth daily mean and standard deviation per site, fitted by a seasonal Normal of degree `d` on all the days | variables that are not censored; replaces the moving averages of the R package |
| [`Parametric`](@ref)`(F; season)` | a family with a SmoothPeriodicStatsModels `seasonal_family` (`Normal`, `Gamma`, `Weibull`, `LogNormal`, ...), whose parameters are seasonal curves per label and site | any season |
| [`ZeroInflated`](@ref)`(margin; lower = 0.0, season, pool)` | an atom ``p_0`` at `lower`, and `margin` above it | rain, or any variable with an atom at a bound |

Under `ZeroInflated`, the latent value of an observation ``y`` above `lower` is ``\Phi^{-1}\big(p_0 + (1 - p_0) F(y)\big)``, and the field is censored below the threshold ``T = \Phi^{-1}(p_0)`` on a day at `lower`. The probability ``p_0`` is a frequency per (label, season level), or a seasonal Bernoulli law given the labels. Without `ZeroInflated`, a zero is an ordinary value.

A censored cell with at least 80 % of its values at `lower` and fewer than 50 above it adds the values above `lower` of its nearest sites, on the days of its label, until it holds 50, as the R package does; ``p_0`` stays the site's own. The cell is a (season level, label, site) of an `Empirical` table, and a (label, site) of a `Parametric` fit, per level when the season of the margin is an indicator; a borrowed value keeps the period index of its day, for the seasonal curves. The field `npooled` of the fitted [`EmpiricalTables`](@ref) or [`ParametricCurves`](@ref) gives the number of sites of each cell.
This rule is `ZeroInflated(…; pool = NearestSites())`, the default: `NearestSites(; min_values = 50, dry_fraction = 0.8, maxdist = Inf)` sets its two thresholds and the distance of the farthest site a cell may borrow from (in km for LAT and LON), and `pool = nothing` fits each cell on its own values. The amounts of the [rain blocks](rain.md) take the same `pool`.

The algorithm `MSTFit(shrinkage = (TX = Shrink(λ),))` adds ``\lambda \lVert \theta - \theta_0 \rVert^2`` to the loss of the fit of each (label, site) of the `Parametric` margin of `TX`, ``\theta`` its coefficients and ``\theta_0`` those of the fit of the site over all its labels, on its own values, which also starts the fit of each label. A large ``\lambda`` pulls the curves of the labels toward those of the site, which tames the cells with few values; a variable that `shrinkage` does not name, the default, is fitted without it. A site with fewer than two values of its own takes ``\theta_0`` from the fit of the values it pools, with a warning. It combines with `pool`, and an `Empirical` margin has no fit to shrink.
On the SAFRAN data of the vignette with `season = 1`, the rain at or below 0.1 mm set to 0, a zero-inflated `Gamma` still fails at 6 of the 108 cells with this pooling (22 without), five for the driest weather type and one for the next: more than four in five of their pooled wet values are 0.2 mm, the smallest rain above the threshold, so the fit drives the shape of the law to zero, and `fit` names the label and the site. `LogNormal` raises no error, but for the driest weather type its ``\sigma(t)`` leaves ``[0.05, 10]`` in 43 cells (77 without pooling).

### The latent Gaussian field

Given the labels, the latent vector ``Z_n = (Z_n^{v,s})`` of the ``pD`` items (variable, site) is a Gaussian field with unit variances. Between the variables ``i`` and ``j`` at the distance ``h`` (km) and the time lag ``u`` (days), its covariance for the label ``k`` at the period index ``t`` is the multivariate Gneiting-Matérn function `MultivariateGneitingMatern` of [SpaceTime](../api/spacetime.md), with the parameters ``\theta_k(t)``:

```math
\begin{aligned}
C_{ij}(h, u) &= \sqrt{w_i w_j}\, R^1_{ij}\, T_{ij}(u) + \sqrt{(1 - w_i)(1 - w_j)}\, R^2_{ij}\, S_{ij}(h, u), \\
T_{ij}(u) &= \frac{\sqrt{(1 - C_i^2)(1 - C_j^2)}}{\tau_{ij}(u)}, \qquad
S_{ij}(h, u) = n_{ij}\, \frac{M_{\nu_{ij}}\big(h / (c_{ij} \sqrt{\eta_{ij}(u)})\big)}{\eta_{ij}(u)\, \kappa_{ij}(u)}, \\
\eta_{ij}(u) &= \psi(u; a_1, \alpha_1)^{\beta} - A_i A_j\, \psi(u; a_2, \alpha_2)^{-\beta}, \\
\kappa_{ij}(u) &= \psi(u; d_1, \varepsilon_1)^{\delta} - B_i B_j\, \psi(u; d_2, \varepsilon_2)^{-\delta}, \\
\tau_{ij}(u) &= \psi(u; g_1, \lambda_1)^{\mu} - C_i C_j\, \psi(u; g_2, \lambda_2)^{-\mu}, \qquad \psi(u; r, \alpha) = 1 + (|u|/r)^{2\alpha},
\end{aligned}
```

where ``M_\nu`` is the Matérn correlation of smoothness ``\nu``, ``\nu_{ij} = (\nu_i + \nu_j)/2``, ``c_{ij}^{-2} = (c_i^{-2} + c_j^{-2})/2``, and ``n_{ij}`` is the normalization that makes ``C_{ii}(0, 0) = 1``.
The first term is regional: it is the same at all the sites and only decays in time. The second is local: a Matérn function of the distance whose range grows with the lag, as in the class of [2002_gneiting_NonseparableStationaryCovariance](@citet).

| Parameter | Number | Space | Role | R name |
|:---|:---|:---|:---|:---|
| `a₁, α₁, a₂, α₂, β` | shared | ranges > 0 (days), exponents in (0, 1] | the growth of the spatial range with the lag, ``\eta`` | `1/a1, b1, 1/a2, b2, c` |
| `d₁, ε₁, d₂, ε₂, δ` | shared | as above | the decay in time of the local term, ``\kappa`` | `1/d1, e1, 1/d2, e2, f` |
| `g₁, λ₁, g₂, λ₂, μ` | shared | as above | the decay in time of the regional term, ``\tau`` | `1/g1, l1, 1/g2, l2, m` |
| `c_i` | per variable | > 0 (km) | the spatial range | `1/aii` |
| `ν_i` | per variable | > 0 | the smoothness in space | `nuii` |
| `A_i`, `B_i`, `C_i` | per variable | [0, 1) | the interaction of the variables in ``\eta``, ``\kappa`` and ``\tau`` | `Ai`, `Bi`, `Ci` |
| `w_i` | per variable | [0, 1] | the weight of the regional term | in `beta1ij` |
| `π¹_k_j`, `π²_k_j` | per pair ``k < j`` | (-1, 1) | the canonical partial correlations of the correlation matrices ``R^1`` and ``R^2`` | in `beta1ij`, `rho2ij` |

The R code's `beta1ij` is ``\sqrt{w_i w_j}\, R^1_{ij} \sqrt{(1 - C_i^2)(1 - C_j^2)}`` and its `rho2ij` is ``\sqrt{(1 - w_i)(1 - w_j)}\, R^2_{ij}``. There are ``15 + 6p + p(p - 1)`` parameters: 39 for three variables.

The function is a valid cross-covariance in two dimensions of space whenever ``R^1`` and ``R^2`` are correlation matrices: in its spectral form in space, the first bracket of ``\eta_{ij}(u) = [\psi_1^\beta - 1] + [1 - A_i A_j \psi_2^{-\beta}]`` is a variogram, and the exponential of the second expands into positive semi-definite terms of rank one; the same argument covers ``1/\kappa`` and ``1/\tau``. The parametrization keeps every ``\theta`` in this space, with unit variances, so the matrices are valid by construction.
It is the form of the R code, which differs from the printed form of the paper (equations 7-10): the paper has an exponential regional term and divides by ``(\eta + 1)^{d/2}``, the code has a generalized Cauchy regional term and divides by ``\eta``. Both are valid.

### The censored pairwise likelihood

The covariance of each label is fitted by the composite likelihood of pairs [2011_varin_OverviewCompositeLikelihood](@cite) of the latent values, built from the data through the fitted margins. A pair joins the item ``a`` on the day ``n_1`` and the item ``b`` on the day ``n_2 \ge n_1``, at most `maxlag` days apart; the site pairs are drawn by the pair design of `PairwiseCensored`, the `covariance` estimator of `MSTFit`.
Write ``z_a, z_b`` for the latent values, ``T_a, T_b`` for their thresholds on their own days, and ``\rho = C_{v_a v_b}(h_{ab}, n_2 - n_1)`` under ``\theta_k(t_{n_2})``, the parameters at the period index of the later day. The term of the pair is its exact bivariate law, unconditional:

```math
\ell_{ab}(\theta) =
\begin{cases}
\log \varphi_2(z_a, z_b; \rho) & \text{both observed,} \\
\log \varphi(z_a) + \log \Phi\!\left(\dfrac{T_b - \rho z_a}{\sqrt{1 - \rho^2}}\right) & z_b \text{ censored,} \\
\log \Phi_2(T_a, T_b; \rho) & \text{both censored.}
\end{cases}
```

The composite log-likelihood of the label ``k`` sums the terms of the pairs whose two days have the label ``k``. The fit reports their sum as the term `fitinfo(g).likelihood.covariance`, whose objective is `:composite`, so `aic` and `bic` are not defined for it (see [Comparing models](../comparing.md)).

- **The pairs of sites.** [`SampledPairs`](@ref StochasticWeatherGeneratorsSpaceTime.SampledPairs)`(ncenters, npartners)` is the design of the paper (equations 17-18): `ncenters` centres, the sites nearest to the k-means centroids of the coordinates (best of `nstart` starts), each paired with `npartners` sites drawn without replacement with the weight ``1/((h/\text{scale})^2 + 1)``, ``h`` in km. The pairs are drawn once from the fit stream (`seed`). [`AllPairs`](@ref StochasticWeatherGeneratorsSpaceTime.AllPairs)`(maxdist)` takes all the sites at most `maxdist` apart. A pair of sites gives every pair of variables, and a centre gives the pairs of its own variables on the same day.
- **``\Phi_2``** of the pairs where both values are censored is the option `bivariate_cdf` of [`PairwiseCensored`](@ref StochasticWeatherGeneratorsSpaceTime.PairwiseCensored): `:genz`, the quadrature of [2004_genz_NumericalComputationRectangular](@citet), accurate to about ``10^{-15}``, is the default of MSTWeatherGen; `:tsay_ke`, an approximation, is the default of the conditional rain field.
- **Bounds, starts and fixed parameters.** `lower`, `upper` and `start` of `PairwiseCensored` are NamedTuples that name parameters (`w_1`) or groups (`w`, for every `w_i`); they narrow the parameter space of the table above. A parameter is fixed by giving the same value as its lower and its upper bound: `PairwiseCensored(lower = (w_1 = 0.0,), upper = (w_1 = 0.0,))` removes the regional term of the first variable. There is no separate keyword. A fixed parameter keeps its value at every period index and is left out of the steps of the fit.
- **The schedule.** `schedule` of `PairwiseCensored` is the order of the steps of the fit (see [The fit](#The-fit)): `:stepwise`, the schedule of the R package, which `nothing` (the default) stands for, or `:joint`, one step on all the free parameters after the same starts.
- **Seasons.** With an indicator or constant season, each (label, season level) is fitted on its own, on the pairs whose later day is in the level: the design is block-diagonal, so this is the fit per season of the R package. A level without days of the label takes the fit of the label over the year. With a smooth season, the coefficients of each label are fitted at once.

### Simulation

1. **The labels.** They are drawn from the transitions, the first one from the label climatology of the first day. `simulate(g, dates; given = (regime = z,))` imposes the path `z` instead; then the transitions are not used. MSTWeatherGen does not use `past` (an error): the first day is drawn from its law on that day, the label from the label climatology and the latent field from the stationary law of its cell.
2. **The latent field.** It is a vector autoregression of order ``M`` = `order`, whose matrices change with the label ``k`` and the node ``\nu`` of the day:

   ```math
   Z_n = \sum_{m=1}^{M} B_{k,\nu,m}\, Z_{n-m} + L_{k,\nu}\, \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, I_{pD}).
   ```

   ``B_{k,\nu,m}`` and ``L_{k,\nu} L_{k,\nu}^\top`` solve the block Yule-Walker equations of the lag covariances ``C_k(0), \dots, C_k(M)`` at the period index of the node, the same regressions as the rain field of [SpaceTime](../api/spacetime.md). With an indicator season, the nodes are the season levels, so the matrices are exact; with a smooth season, they are `nodes` period indices spread over the year and each day takes the nearest. The first ``M`` days come from the stationary law of the first (label, node) cell, and at each change of label or node the state of the last ``M`` days is moved to the stationary law of the new cell (see [Changes of cell](#Changes-of-cell)).
3. **The variables.** ``Y = \psi(Z)`` per variable, site, label and period index: `lower` at or below the threshold under `ZeroInflated`, and the standardization undone.

Every day has the covariance ``C_k(h, 0)`` of its cell, and within a run of one cell the autoregression reproduces ``C_k(h, u)`` exactly for ``u \le M``, across variables and sites; beyond ``M``, it extends it by the Markov property. The fit uses the lags up to `maxlag`, so `order ≥ maxlag` reproduces everything that is fitted; `fit` warns otherwise.

### Changes of cell

A cell is the label ``k`` of a day with its node ``\nu``: the season level with an indicator season, the nearest node with a smooth season. Write ``S_n = (Z_{n-1}, \dots, Z_{n-M})`` for the state of the last ``M`` days, the most recent first, and

```math
\Gamma_c = \big[C_c(|i - j|)\big]_{i, j = 1, \dots, M}
```

for the block-Toeplitz covariance of ``M`` consecutive days of the cell ``c``.

**Within a cell the autoregression is exact.** ``B_c`` and ``L_c`` solve the block Yule-Walker equations of ``C_c(0), \dots, C_c(M)``. So if ``S_n \sim \mathcal{N}(0, \Gamma_c)``, the day ``Z_n = B_c S_n + L_c \varepsilon_n`` has the covariance ``C_c(0)`` and the lag covariances ``C_c(1), \dots, C_c(M)`` with the days of ``S_n``, and the next state ``(Z_n, \dots, Z_{n-M+1})`` has the law ``\mathcal{N}(0, \Gamma_c)`` again: the law is stationary along a run.

**At a change of cell it is not.** After a run of the cell ``c'``, ``S_n \sim \mathcal{N}(0, \Gamma_{c'})``, and the first day of the cell ``c`` has the covariance

```math
\operatorname{Var} Z_n = C_c(0) + B_c \big(\Gamma_{c'} - \Gamma_c\big) B_c^\top,
\qquad\text{with } M = 1:\quad C_k(0) + W_k \big(C_{k'}(0) - C_k(0)\big) W_k^\top, \quad W_k = C_k(1)\, C_k(0)^{-1},
```

not ``C_c(0)``. When ``C_k(0)`` is nearly singular, the smooth fields of a dry weather type, ``W_k`` is huge: on the SAFRAN data of the tutorial, the latent variance of Marseille in summer after a switch was about 500 instead of 1. The margins assume unit variances, so such a day is far in the tails of the rain: the simulated summer rain at Marseille was about three times the observed.

**The state is moved at every change of cell.** Before the step of the day ``n``, ``S_n`` is replaced by ``\hat S_n = A\, S_n``, with the optimal transport map between ``\mathcal{N}(0, \Gamma_{c'})`` and ``\mathcal{N}(0, \Gamma_c)``:

```math
A = \Gamma_{c'}^{-1/2} \big(\Gamma_{c'}^{1/2}\, \Gamma_c\, \Gamma_{c'}^{1/2}\big)^{1/2}\, \Gamma_{c'}^{-1/2}.
```

- ``A \Gamma_{c'} A = \Gamma_c``, so ``\hat S_n`` has the stationary law of the new cell, and every day has the stationary law of its cell: ``C_c(0)``, and ``C_c(u)`` with the days ``u \le M`` before it in the run.
- ``A`` is symmetric positive definite, ``A = I`` when the two laws are equal, and of the linear maps that send one law to the other it minimizes ``E\|A S - S\|^2``: it changes the state least, so the field keeps as much of its memory across the change as the new law allows. Another map with the right law, such as ``L_c L_{c'}^{-1}`` from the Cholesky factors, would also rotate the state.
- With ``M \ge 2``, the map moves the ``M`` days of the state together, with their block-Toeplitz covariances. The output keeps the days as drawn: only the state that the next days condition on is moved.
- The changes are those of the label, of the season level (indicator seasons) and of the node (smooth seasons). The first ``M`` days still come from the stationary law of the first cell, so the first change compares the next cell with that one.

**The cost.** A map is a ``M p D \times M p D`` matrix. One is built with the factors for each ordered pair of cells that a path following the transitions can reach (from the transition probabilities, the node sequence and the first day), and shared, read-only, by the members and the threads; a given label path that reaches another pair builds it for that simulation. The square roots come from symmetric eigendecompositions, with the eigenvalues of ``\Gamma_{c'}`` floored at ``10^{-10}`` times the largest one: ``A`` stays finite when ``\Gamma_{c'}`` is singular in floating point, and maps the law with the floored ``\Gamma_{c'}`` exactly. A change costs one product by ``A`` in the simulation.

**What changes from the paper.** The paper carries the state over a change unchanged, with the covariance above. The map is consistent with the fit: the pairwise likelihood scores only the pairs of days with the same label (item (c) below), so the fitted ``C_k(u)`` say nothing about the days across a change of label, and the map is the least change that gives every day the law that its label was fitted to.

**The paper's scheme.** `MSTWeatherGen(...; switch = :carryover)` keeps the state at a change of cell, as the paper does, and builds no maps. It is there for comparison and is not the default. After a change, the variance is wrong for a few days, as above. On the fit of the full tutorial, where some cells are close to singular, it is far worse. About a quarter of the simulated days have a latent value beyond 6, up to about 4000, and the median latent variance is about 1200 instead of 1. With the maps, no value goes beyond 6.

### Seasonality through the period index

Every seasonal quantity is a function of the period index `n2t`, through the [TimeVaryingParameters](https://github.com/dmetivie/SmoothPeriodicStatsModels.jl) bases of SmoothPeriodicStatsModels. The `season` of the model is the default of every part; a part with its own `season` keeps it.

| `season` | Basis | Meaning |
|:---|:---|:---|
| `0` | `ConstantBasis()` | one value all year |
| [`Seasons`](@ref StochasticWeatherGeneratorsBlocks.Seasons)`(DJF = (12, 1, 2), …)` | `IndicatorBasis` | constant within groups of months (the seasons of the R package); the default |
| [`Monthly`](@ref StochasticWeatherGeneratorsBlocks.Monthly)`()` | `IndicatorBasis` | constant within each month |
| `d ≥ 1` | `TrigBasis(366, d)` | smooth daily, a trigonometric polynomial of degree `d` |
| any basis | itself | e.g. `CyclicBSplineBasis(366, 8)` |
| a NamedTuple | one per covariance parameter | e.g. `(c = 1,)`: only the ranges are seasonal, the others constant |

| Part | Indicator or `0` | Smooth |
|:---|:---|:---|
| Transitions, `Window(L)` | counts of the consecutive days within `L` days of each period index | the same |
| Transitions, a season value | counts per level | a seasonal multinomial logit given the path |
| `Empirical` margins | one table per (level, label, site) | not available: use `Empirical(standardize = d)` with `season = 0` |
| `Parametric` margins and ``p_0`` | a seasonal law per site given the labels (``p_0`` in closed form) | the same, smooth |
| Covariance ``\theta_k(t)`` | one fit per (label, level) | one fit per label of the coefficients ``\beta_k``, with ``\theta_k(t) = \text{link}^{-1}(B(t)\beta_k)`` |

Each covariance parameter has a link: a log for the ranges, `c` and `ν`, an interval for the exponents, `A`, `B`, `C`, `w` and the partial correlations, and a constant when the estimator fixes it (`lower = upper`). So ``\theta_k(t)`` is in the parameter space at every ``t``, and the covariance is valid at every period index.
A smooth season needs every label in every month of the data, and costs much more to fit (see the [implementation notes](#Cost-of-smooth-seasons)).

## Are the likelihood and the simulation sound?

### Why the critique of the conditional rain field does not carry over

The [conditional rain field](rain.md#The-conditional-rain-field) of the paper model conditions a Gaussian field on occurrences drawn by another model, the HMM. Two approximations follow: the forward simulator ignores the occurrences of the coming days, and the pairwise likelihood of a pair ignores the occurrences of the other sites and days, which biases the temporal parameters.

MSTWeatherGen has no occurrence model: a zero is the field below its threshold. So:

- **The likelihood is sound.** Each censored term is the exact bivariate law of the pair under the model, given the labels. Its score has mean zero, so the estimator is consistent, by the theory of composite likelihoods [2011_varin_OverviewCompositeLikelihood](@cite). Sampled pairs and short lags cost efficiency, not bias. Standard errors would need the Godambe sandwich; neither the R package nor the port gives them.
- **The simulation is sound.** The field is unconditional given the labels, so drawing it day after day is exact within a run of one cell, with no Gibbs sweeps, and the state moved at a change of cell gives every day the law of its cell.

The fit and the simulator target the same model. The shared pairwise accumulator of SpaceTime keeps both kernels: `given = :none` for MSTWeatherGen, and `given = :occurrence` for the conditional rain field, with its approximations.

### Where it is weaker

- **(a) Changes of cell.** The fitted model specifies the field within a label only. Each day has the law of its cell (see [Changes of cell](#Changes-of-cell)), but the dependence between the days across a change is a choice, the least change of the state, that the data do not inform.
- **(b) The labels come from the data.** The weather types are clusters of the same variables (in the R package), or a decoded rain HMM (in the tutorial). Given its label, the field is therefore not Gaussian: the margins per label absorb the marginal effect, and the dependence fitted is the one within labels. The parameters are the pseudo-true values of the working model, which is fine for a generator; the consistency above holds for that working model.
- **(c) Pairs of days across a switch.** The R package scores them with ``C_k(u)``, a covariance that the simulator never produces there. The port only keeps the pairs of days of the same label, so the fitted ``C_k(u)`` is what the autoregression reproduces within runs.
- **(d) The R implementation breaks the exactness.** It drops the zeros of every variable, uses the thresholds of the wrong weather type on the pairs of days, and moment-matches ``R^2`` with the zeros as values. The port fixes the three (table below).
- **(e) The ``\Phi_2`` of Tsay and Ke** is an approximation. It is an option (`bivariate_cdf = :tsay_ke`), not the default: MSTWeatherGen uses the quadrature of Genz.

## What differs from the R package

### Defects of the R code fixed by the port

The references are to the [R code](https://github.com/Chair-Geolearning/MSTWeatherGen/tree/08f525e/R) at commit `08f525e`.

| Defect of the R code (file:line) | The port |
|:---|:---|
| DJF windows: `factor(substr(dates, 6, 11))` sorts the MM-DD alphabetically (`Weather_types.R:236`) and `scale_data` smooths in the order of first appearance (`Transformation.R:286, 306-311`): February 29 neighbours December 1, and December 31 is not next to January 1 | a cyclic 366-day calendar |
| Transitions counted between days that are not consecutive, as February 28 → December 1 of a calendar year (`Weather_types.R:201-208`) | consecutive days only |
| Transitions looked up by the exact training date; any other date uses the last training date (`Weather_types.R:297-305`) | by period index |
| At each change of season, the first ``M`` days repeat the last latent days of the previous season, reversed when ``M \ge 2`` (`Simulation_helper_functions.R:144-146`, `MSTWeatherGen.R:317`) | one continuous autoregression |
| `by_season = FALSE` cannot simulate: `parm$wt` is `NULL` (`MSTWeatherGen.R:147-150`) | `season = 0` is an ordinary season |
| The exact zeros of **every** variable are dropped from the transform and from the likelihood (`Transformation.R:107-114, 412`; `Covariance_and_loglikelihood.R:551-554`); the vignette data has 52 cell-days with `TX = 0.0` °C | zeros are special only under `ZeroInflated` |
| The extrapolated tails lack the rescaling by ``f_0`` of the interior (`Transformation.R:193-215, 243-258` against `:33`) | the same rescaling |
| Unit variances not enforced: `nearPD(cr - ax)` may change the diagonal, and nothing bounds `beta1ii` ≤ ``1 - C_i^2`` (`Covariance_and_loglikelihood.R:219`) | by the parametrization |
| ``R^2`` moment-matched to correlations pooled over all the weather types, with the zeros as 0 (`GRF_helper_functions.R:679-683, 699`) | ``R^2`` by the pairwise likelihood per label |
| Pairs of days use the thresholds of the weather type ``k`` for the earlier day, whatever its type (`GRF_helper_functions.R:405`) | each day's own thresholds |
| A random penalty `abs(rnorm(1)) * 1e20` (`Covariance_and_loglikelihood.R:534, 589`); Nelder-Mead with 100 iterations on about 40 parameters | deterministic, links, automatic differentiation |
| `loglik_spatial`: an `else if` chain that keeps one case only, the threshold 0 instead of ``T``, and no `log` in the both-censored term (`:644-652`) | all the censored terms |
| The initial draw `chol(cov0) %*% z` uses the upper factor; the burn-in reads `wt[1:20]`; `(M+1):num_steps` counts down for short segments (`Simulation_helper_functions.R:149, 176-184`) | the stationary start |
| AR fallback: `$bk$Bk` partially matches `Bk_0`; `j = 0` and `K + 1` are out of range (`:111-117`) | no fallback needed |
| Transform fallback: `order(...)` gives ranks, `next` in a `while` loops forever, `fit$coefficients` is `coef` (`Transformation.R:417-431, 475-477`) | not needed |
| Transition rows with no successor are 0/0 = `NaN` (`Weather_types.R:211`) | a fallback row |
| `names_weather_types` is ignored by the clustering (`Weather_types.R:77`) | the weather types are given |
| `names[1]` is renamed "Precipitation" (`MSTWeatherGen.R:60-61`); the seasons must be named `s1` to `s9` (`Simulation_helper_functions.R:311`); `filter_season_data` reorders the data but not the dates (`Other_helper_functions.R:127`) | free names |

`scale_data` also skips the standardization, with a warning, when the data cover 5 years or fewer (`Transformation.R:281`), so the vignette's run on 2018-2021 is not standardized even with `scale = TRUE`. `Empirical(standardize = d)` always standardizes.

### Modelling choices kept

- The weather types are common to the domain.
- The covariance is the form of the R code rather than the printed form of the paper (see [above](#The-latent-Gaussian-field)).
- The cross-covariances are symmetric: ``C_{ij}(h, u) = C_{ji}(h, u)``.
- The estimation is stepwise by default (`schedule = :joint` fits all the parameters in one step), on a sampled design of pairs.
- The simulation is the regime-switching autoregression.

### Decisions taken during the port

- **``\Phi_2``**: Genz's quadrature is the default of MSTWeatherGen (`bivariate_cdf = :genz`); Tsay and Ke's approximation stays the default of the conditional rain field, whose results are unchanged.
- **k-means restarts**: `SampledPairs(nstart = 10)` runs the k-means of the centres from 10 starts and keeps the best, as R's `kmeans(nstart)` can.
- **The label path in simulation**: drawn from the transitions, or imposed with `given = (regime = z,)`; the transitions are only needed to draw new paths.
- **The changes of cell**: the state of the last ``M`` days is moved by the optimal transport map at each change of label, season level or node, where the paper carries it over; every day then has the law of its cell (see [Changes of cell](#Changes-of-cell)).
- **The pooling of dry cells** extends to the zero-inflated `Parametric` margins, which the R package does not have: the same rule, on the (label, site) cells of the fit. Its thresholds and a largest distance are options (`pool = NearestSites(…)`), and it can be turned off (`pool = nothing`).
- **The shrinkage of the `Parametric` fits** toward the fit of their site over all labels (`MSTFit(shrinkage = …)`) is not in the R package.
- **`Window(L)`** counts the transitions across the season boundaries, and a (label, season level) cell without days takes the fit of the label over the year, as the margins do.
- **Smooth transitions** (a season value with a smooth basis) are fitted without a penalty.
- **The names**: the margin wrapper is `ZeroInflated`, since Distributions exports `Censored`; "anamorphosis" is the word of the docs, not a type.
- **Smaller changes**: the window is `Window(30)` as in the paper (the R code uses about ±15 days); the weights of the pair design use the distance in km with `scale`, where the R code uses degrees; above the largest value, ``P(Y > y) = (1 - p_0)(1 - F(y))``, with the mass of the atom; the logistic tails are fitted to the plotting positions; tied values take the same level; dry sites pool their nearest sites by great-circle distance; the range `c` starts at half the median distance of the pairs of sites rather than 1 km.

## Implementation notes

### The fit

`fit` runs the steps in order: the labels of the data days, the transitions, the margins and the latent field, then the covariance of each label (or each (label, season level) cell) by the stepwise schedule of the R package, in link space:

1. a Matérn start per variable ``v``: ``(c_v, \nu_v)`` of the Matérn correlation alone, on the pairs of the same variable at lag 0;
2. a spatial step at lag 0, on `w`, `π¹`, `π²`, `C`, `c` and `ν`;
3. twice: a temporal step on all the lags (the 15 shared parameters, `A`, `B` and `C`), then the spatial step on all the lags.

With `PairwiseCensored(schedule = :joint)`, the steps 1 and 2 are the same, and the step 3 is one step on all the free parameters, on all the lags; the `history` names it `:joint`. `schedule = nothing` is `:stepwise` (`DEFAULT_SCHEDULE`). On the data of the vignette with four seasons and `maxiters = 100`, `:joint` is faster (18 s instead of 48 s with `SampledPairs(ncenters = 3, npartners = 3)`, 11 min instead of 15 with the default pairs), but most of its joint steps stop at `maxiters`, and its composite log-likelihood is lower in total (by 1807 and 2454), mostly for the driest weather type.

Each step runs the solver of the estimator (by default `LBFGS` with a backtracking line search, [`default_covariance_solver`](@ref StochasticWeatherGeneratorsSpaceTime.default_covariance_solver)) with ForwardDiff gradients, for at most `maxiters` iterations; it is deterministic. The starts are those of the R code moved inside the bounds, with `c` at half the median distance of the pairs; `start`, `lower` and `upper` of the estimator name parameters (`c_2`) or groups (`c`). `fitinfo(g)` and the `history` of the [`CovarianceFit`](@ref) record each step.

### Numerical safeguards

- A structure with a smoothness ``\nu > 50`` scores ``-\infty``: the Bessel function takes ``\lfloor \nu \rfloor`` recurrence steps, so a far step of the solver would run for ever. A point where the special functions raise a numerical error (`DomainError`, `InexactError` or `OverflowError`) also scores ``-\infty``; other errors propagate.
- The objective of each step is divided by the absolute value of its start, so that the first quasi-Newton step stays near the start in link space. A step that ends on a worse or non-finite value keeps its start.
- The fit warns when some of its steps stop before converging, and `show` of the [`CovarianceFit`](@ref) gives their number.
- A weight `w` fixed at 0 or 1 is moved inside ``(0, 1)`` by a rounding under automatic differentiation: ``\sqrt{w_i w_j}`` has no derivative there, and its zero partials would give `NaN`.
- The thresholds are clamped to ``\pm 6`` (`threshold_clamp`).
- The simulation adds ``10^{-8}`` to the diagonal of each ``C_k(0)`` before it builds the factors and the maps. A fitted covariance can be singular in floating point: a smooth Matérn on a dense grid, or two sites at one place. The rain of a weather type that is almost always dry is barely constrained by the data, so its fit can end anywhere, such as a smoothness at the bound of 50. Without the nugget, the simulated state departs from ``\Gamma_c`` in the near-null directions, and the maps amplify that error. On the full tutorial, the latent rain of the dry type in spring had a condition number of ``6 \cdot 10^{16}``. About 4 % of the simulated days had a latent value beyond 6, up to 128, and the logistic tails turned these into winds of ``-1280`` m/s. With the nugget, no value goes beyond 6, and the monthly means match the observed. The variances change by ``10^{-8}``. The read-out `covariance` keeps the fitted model, without the nugget.
- A `Parametric` fit that leaves the domain of its family (a `DomainError`, such as a Gamma shape of zero) raises an `ArgumentError` that names the label, the site and its number of values.

### Cost of smooth seasons

The pairs of a season level share one covariance structure, so a fit with `Seasons` or `Monthly()` evaluates one structure per (label, level) cell.
With a smooth season, the likelihood of a label evaluates one structure per period index of the later days of its pairs, up to 366, each with its own constants for every (pair of items, lag): up to 366 times the cost of a season level, so the fit is much slower. The structures are scored in batches of consecutive period indices, at most ``2^{15}`` (structure, pair of items, lag) at a time, which bounds the memory.
`Seasons` is the fast route and the default.

### The factors of the simulation

The factors are built once per (label, node) cell that the transitions can visit, and shared by the members and the threads; a given path that visits another cell builds it for that simulation only. A cell holds, for ``m = 0, \dots, M``, the regression on ``m`` previous days (``pD \times m\,pD``) and the factor ``L`` (``pD \times pD``), so

```math
\frac{(M + 1)(M + 2)}{2}\, (pD)^2 \times 8 \text{ bytes}
```

per cell, and a map of a change of cell ``(M p D)^2 \times 8`` bytes per ordered pair of cells that a path can reach (none when the two laws are equal). At the size of the vignette (``p = 3``, ``D = 108``, ``M = 1``) a cell takes 2.4 MiB and a map 0.8 MiB: the 16 cells of 4 labels and 4 seasons take 38 MiB, and their 112 maps 90 MiB. `show(g)` prints the memory of the factors and the maps. A member draws and transforms its latent field 365 days at a time, carrying the state of the autoregression from one block to the next: 1 MiB at the size of the vignette, whatever the length of the simulation.

**Reproducibility.** A seed fixes the simulation whatever the number of Julia threads. The factors and the maps come from BLAS and LAPACK, whose last digits depend on the number of BLAS threads (`LinearAlgebra.BLAS.get_num_threads()`), so one seed can give simulations that differ in the last digits on two machines. `LinearAlgebra.BLAS.set_num_threads(1)` before `fit`, `load_generator` and `simulate` removes that dependence; different processors can still differ in the last digits, because OpenBLAS picks its kernels by processor.

## References

```@bibliography
Pages = ["mstweathergen.md"]
```
