# Inverse estimation of reaction-rate coefficients in oxygen plasmas with variable input species

When I was working on [PIC 1](https://github.com/ricardo55ribeiro/inverse-estimation-oxygen-plasmas-ML) at Instituto Superior Técnico, I trained a separate neural network for each set of input species. Even replacing one species meant training another network.

I wanted to see whether I could train a model once using all 11 species and then choose which densities to give it. For example, could I estimate the same three reaction-rate coefficients from two sets of four species with no species in common?

This repository contains that experiment. It uses the same LoKI simulations as the original three-coefficient problem. Each species contributes two final densities, one at 1 Torr and one at 10 Torr.

## Changing the input species

Here are three predictions for the first case in the test file. The same fitted model produced all three rows. Sets A and B differ by one species. A and C share none.

| Input species | K1 (m³/s) | K2 (m⁶/s) | K3 (m³/s) |
|---|---:|---:|---:|
| True values | 5.8550745e-22 | 2.9318424e-44 | 2.3926795e-20 |
| A. O₂(X), O₂(a), O₂(b) and O₂(Hz) | 5.8548701e-22 | 2.9317852e-44 | 2.3927023e-20 |
| B. O₂(X), O₂(a), O₂(b) and O(³P) | 5.8540719e-22 | 2.9317047e-44 | 2.3928260e-20 |
| C. O(³P), O(¹D), O₃(X) and O₃(exc) | 5.8545089e-22 | 2.9316025e-44 | 2.3928047e-20 |

The model first estimates the missing log densities from the relationships between species in the training data. A neural network then estimates `K1`, `K2` and `K3` from the complete vector of 22 values. Each choice of species requires a small linear system to be solved using the same stored statistics. The network weights stay fixed.

## Results

The comparison covers all 2,036 combinations of 2 to 11 species on the 100 test cases from PIC 1. The table shows the mean over the combinations of each size for the original densities, before adding noise.

| Species | Combinations | Mean scaled MSE | Mean absolute percentage error |
|---:|---:|---:|---:|
| 2 | 55 | 3.05e-4 | 0.995% |
| 3 | 165 | 1.28e-6 | 0.0523% |
| 4 | 330 | 3.18e-9 | 0.00362% |
| 5 | 462 | 2.86e-10 | 0.00140% |
| 11 | 1 | 1.10e-10 | 0.00100% |

For comparison, fitting 330 separate four-species networks with the same training cases and hidden layer width gave a mean MSE of **3.21e-9**. The two averages are close, although the separate networks had lower errors for 230 of the 330 combinations.

![Test error by number of species and sensitivity to noise for four-species inputs](docs/species_and_noise.png)

The choice of species matters much more once noise is introduced. At 0.5% relative density noise, the mean absolute percentage error across all four-species sets was **9.48%**. Using O₂(a), O₂(b), O₃(X) and O₃(exc), the set selected on the validation data, gave **2.38%**.

The clean result also depends on which simulations are used for training. In one of five additional splits, 27 of the 330 combinations exceeded a mean MSE of 1e-5. A single case near the edge of the sampled rate range accounted for most of the error in that split.

These results apply to simulated data under the PIC 1 operating conditions. The original test cases were already known from that project. The model has not been validated against laboratory measurements.

[Method, error definitions and full results](docs/README.md) · [Three-species rankings](docs/tables/ranking_3_species.csv) · [Four-species rankings](docs/tables/ranking_4_species.csv)

## Running the model

The three data files are included. The results were obtained with Python 3.12. Run the following commands from the repository root in a virtual environment.

```bash
python -m pip install -r requirements.txt
python predict.py --case 1
```

The first prediction fits the model and saves it in `saved_weights/shared.npz`. Later predictions reuse it.

`--case` selects one of the 100 cases in the [LoKI test file](data/datapoints_O2_novib_mainNet_2surrog_test.txt). The script reads the final densities at 1 and 10 Torr for the selected species. It prints the three known coefficients in the `True` row for comparison. The model only receives the densities and the assumed noise level.

Run `--list` to see the species numbers. The next three commands reproduce sets A, B and C from the table above. Keep `--case` fixed to compare different choices of species for the same simulation.

```bash
python predict.py --list
python predict.py --case 1 --species 1 2 3 4
python predict.py --case 1 --species 1 2 3 6
python predict.py --case 1 --species 6 7 10 11
```

You can select 2 to 11 distinct species. If you omit `--species`, the script compares five sets, including all 11 species.

By default the script uses the original densities. To reproduce the first noise draw for the four species selected on the validation set, use the following command. It adds independent Gaussian noise with a standard deviation of 0.5% of each density.

```bash
python predict.py --case 1 --species 2 3 10 11 --noise-pct 0.5 --seed 7901
```

### Reproducing the results

```bash
python train.py
python evaluate.py
python plot_results.py
```

`train.py` refits the model. `evaluate.py` runs the full comparison, including the separate networks and the five data splits. To run one part, use `--mode sizes`, `--mode noise`, `--mode folds` or `--mode specialists`.

The scripts write tables and figures to `Results_NN/`. Git ignores this directory and `saved_weights/`. The tables and figures in [docs](docs/) are copies from the reported run.

## Original project

The [PIC 1 report](https://github.com/ricardo55ribeiro/inverse-estimation-oxygen-plasmas-ML/blob/main/docs/Report.pdf) describes the oxygen chemistry and the original fixed-input networks. The variable-input model is a separate follow-up to that work.
