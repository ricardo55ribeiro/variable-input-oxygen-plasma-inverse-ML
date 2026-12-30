# Variable input species in the three-coefficient problem

## Data

The simulations come from the [O2_novib dataset used in PIC 1](https://github.com/ricardo55ribeiro/inverse-estimation-oxygen-plasmas-ML/tree/f928739064a8e683a8c37a7fe683fcb11bd086f6/data). The three files in [data](../data/) are copies of those exports.

| File ending | Use |
|---|---|
| `mainNet_2surrog.txt` | 2,000 rate triples, with 1,800 for training and 200 for validation |
| `mainNet_2surrog_test.txt` | The 100 test cases used in PIC 1 |
| `mainNet_3surrog.txt` | A second set of simulations, using only the 1 and 10 Torr blocks |

The two pressure blocks have the same ordering of reaction rates. A case consists of the two rows for one rate triple. The split uses seed 43 and keeps the two rows together.

The three reactions and the reference values used to scale the network outputs are

| Coefficient | Reaction | Reference |
|---|---|---:|
| K1 | O₂(a) + O(³P) → O₂(X,0) + O(³P) | 7.6 × 10⁻²² m³/s |
| K2 | O₂(a) + O(³P) + O₂(X) → O₂(X,0) + O(³P) + O₂(X) | 3.0 × 10⁻⁴⁴ m⁶/s |
| K3 | O₂(b) + O(³P) → O₂(a) + O(³P) | 4.0 × 10⁻²⁰ m³/s |

The estimates are restricted to the range used to generate the simulations, from 0.5 to 2 times each reference value. A prediction at a bound can indicate poor sensitivity or an input outside the fitted range.

## How the inputs change

For the fit, each simulation provides 22 densities. The model takes their logarithms and standardizes each column using the training set. It stores the means and a factor of the covariance matrix of all products of these variables up to degree three.

Suppose four species are known. Their eight measured densities give 164 terms, including products such as the density of O₂(a) at 1 Torr times that of O₂(b) at 10 Torr, after transformation. Only terms that can be calculated from the supplied measurements enter the estimate.

Let $u$ contain these centred terms and let $z$ contain the 22 standardized log densities. For a given set of measurements, the model solves

$$
\left[\operatorname{Cov}(u,u) + \lambda I\right] W = \operatorname{Cov}(u,z),
\qquad \lambda = 10^{-11}.
$$

The estimate is $u^\mathsf{T} W$ for a column vector $u$. The clean calculation restores the measured entries exactly. When the input noise is known, the calculation uses terms up to degree two, adjusts their moments for the assumed noise and estimates all entries, including the measured ones. The correction approximates the errors in log space as Gaussian.

The [network](../src/shared.py) has 384 fixed random `tanh` units, a direct linear connection from the inputs and an intercept. Least squares fits the output weights to the three ratios of rates to their reference values. The hidden layer uses seed 42. A separate network for each set is fitted only in the specialist comparison.

## Measuring the error

For consistency with PIC 1, the reported mean squared error uses the maximum of each coefficient in the 2,000 development cases. These maxima are used only for scoring. If $N$ is the number of predictions and $s_j$ is the maximum of coefficient $j$, the scaled MSE is

$$
\mathrm{MSE}=\frac{1}{3N}\sum_{i=1}^{N}\sum_{j=1}^{3}
\left(\frac{\hat K_{ij}-K_{ij}}{s_j}\right)^2.
$$

Mean absolute percentage error (MAPE) instead divides each absolute error by the true coefficient for that case. The figure below shows the validation choice at 0.5% density noise. Each of the 100 cases has 20 noise draws. The diagonal is exact agreement.

![True and predicted rate ratios for O2(a), O2(b), O3(X) and O3(exc) at 0.5% density noise](predictions.png)

K1 accounts for the largest error in this set. There is also a large difference between choosing species using clean inputs and choosing them with noise. This set ranked 315th out of 330 by clean test MSE and first at 0.5% noise.

## Species rankings

For each positive noise level, every density is multiplied by an independent normal random variable with mean 1 and the specified standard deviation. Nonpositive multipliers are redrawn. Every species set sees the same perturbations for the measurements it shares with other sets. The model receives the noise level.

The rankings use five draws per validation case and 20 per test case. The validation and test seeds are 202612 and 7901 respectively. Clean scores use one observation per case. The validation choice minimizes validation MSE within each set size and noise level.

| Density noise | Mean MSE over 330 sets | Mean MAPE over 330 sets | Test MAPE of the validation choice |
|---:|---:|---:|---:|
| 0.5% | 7.406e-3 | 9.48% | 2.38% |
| 1% | 1.086e-2 | 12.67% | 4.59% |
| 2% | 1.572e-2 | 16.62% | 8.50% |
| 5% | 2.445e-2 | 22.80% | 15.62% |
| 10% | 3.173e-2 | 27.44% | 21.24% |

Each ranking table contains both test and validation ranks. A rank of 1 corresponds to the lowest MSE for that noise level. The columns ending in `_pct` are percentages. The column `p95_abs_pct` combines all rates and draws before taking the 95th percentile.

For the uncertainty estimates, the errors are averaged within each physical case first. The column `case_sd` measures variation across these 100 averages. The columns `ci025` and `ci975` give the limits of a 95% bootstrap interval for the mean. The same 2,000 case resamples are used for each set. The column `first_fraction` gives the fraction of resamples in which the set ranked first. These intervals describe variation between simulated cases for one fitted model.

## Dependence on the training cases

The original four-species result uses a single fitted model and the original test file. The five further fits each use 1,600 development cases and leave out 400, with a fixed permutation from seed 5151. The error threshold below applies to each set's mean over its test cases.

| Evaluation | Mean scaled MSE | Sets below 1e-5 |
|---|---:|---:|
| Original test | 3.182e-9 | 330/330 |
| Fold 1 | 6.312e-9 | 330/330 |
| Fold 2 | 1.170e-8 | 330/330 |
| Fold 3 | 7.822e-6 | 303/330 |
| Fold 4 | 2.345e-9 | 330/330 |
| Fold 5 | 5.321e-9 | 330/330 |
| Secondary file | 3.948e-9 | 330/330 |

In fold 3, development case 184 accounted for 98.88% of the squared error across the 330 sets. Its rate ratios were approximately 0.522, 0.596 and 1.979. This point lies outside the convex hull of that fold's training rates. It remains in the results.

The secondary file uses the original fitted model. The first 300 cases were excluded because individual sampled rate components overlapped with the original test data. The remaining 2,700 cases come from the same family of simulations. No laboratory measurements enter this comparison.

## Tables

| Output | Contents |
|---|---|
| [Species count](tables/species_count.csv) | Summary for each number of species from 2 to 11 |
| [Clean combinations](tables/all_subsets.csv) | All 2,036 input sets |
| [Noise summary](tables/noise_summary.csv) | Mean errors and validation choices |
| [Three species](tables/ranking_3_species.csv) | 165 combinations at each of six noise levels |
| [Four species](tables/ranking_4_species.csv) | 330 combinations at each of six noise levels |
| [Data splits](tables/generalization.csv) | Mean errors, worst case and its share of total squared error |
| [Specialists](tables/specialists.csv) | One comparison per four-species set with identical training cases, scaling, hidden width and seed |

The [main instructions](../README.md) regenerate the tables and plots. The reported run used Python 3.12.10, NumPy 2.5.4, SciPy 1.18.1, threadpoolctl 3.7.0 and Matplotlib 3.11.2 on CPU. Numerical differences between linear algebra libraries can affect closely spaced ranks.
