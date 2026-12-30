"""Scaled errors and species rankings on the PIC 1 simulation cases."""

import csv
from itertools import combinations

import numpy as np

from .pic1 import RESULTS, SPECIES, features, label


def save_table(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def measurements(x, sigma, repeats, seed):
    """Use the same noise for any measurements shared by two species sets."""
    if sigma == 0:
        return x
    rng = np.random.default_rng(seed)
    factors = rng.normal(1, sigma, (repeats, *x.shape))
    bad = factors <= 0
    while bad.any():
        factors[bad] = rng.normal(1, sigma, bad.sum())
        bad = factors <= 0
    return (x * factors).reshape(-1, x.shape[1])


def case_errors(pred, truth, scale):
    """Average over rates and noise draws within each simulated case."""
    errors = (pred.reshape(-1, *truth.shape) / scale - truth / scale) ** 2
    return errors.mean(axis=(0, 2))


def rank_species(model, test, validation, scale, size, sigma):
    x, y = test
    vx, vy = validation
    observations = measurements(x, sigma, 20, 7901)
    val_observations = measurements(vx, sigma, 5, 202612)
    masks = list(combinations(range(len(SPECIES)), size))
    rows, losses, validation_mse = [], [], []

    for mask in masks:
        cols = features(mask)
        val = model.predict(val_observations[:, cols], mask, sigma)
        validation_mse.append(case_errors(val, vy, scale).mean())
        pred = model.predict(observations[:, cols], mask, sigma).reshape(-1, *y.shape)
        errors = case_errors(pred, y, scale)
        losses.append(errors)
        relative = abs(pred / y - 1) * 100
        per_rate = relative.mean(axis=(0, 1))
        rows.append(dict(
            noise_pct=sigma * 100, species=label(mask), test_mse=errors.mean(),
            case_sd=errors.std(ddof=1), validation_mse=validation_mse[-1],
            mean_abs_pct=relative.mean(), p95_abs_pct=np.percentile(relative, 95),
            K1_mean_pct=per_rate[0], K2_mean_pct=per_rate[1], K3_mean_pct=per_rate[2],
        ))

    # Resample whole cases together across masks, keeping all 20 draws for each
    rng = np.random.default_rng(18021)
    n = len(y)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000) / n
    samples = np.asarray(losses) @ weights.T
    lower, upper = np.quantile(samples, [.025, .975], axis=1)
    wins = np.bincount(samples.argmin(axis=0), minlength=len(masks)) / len(weights)
    val_rank = np.argsort(np.argsort(validation_mse)) + 1
    ranked = []
    for rank, i in enumerate(np.argsort(np.mean(losses, axis=1)), 1):
        ranked.append(dict(test_rank=rank, validation_rank=val_rank[i], **rows[i],
                           ci025=lower[i], ci975=upper[i], first_fraction=wins[i]))
    return ranked
