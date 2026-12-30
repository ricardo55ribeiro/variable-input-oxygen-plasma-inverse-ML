"""Compare species sets, density noise, train/test splits and fixed-input models."""

import argparse
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from src.metrics import case_errors, rank_species, save_table
from src.pic1 import QUARTETS, REF, SPECIES, data, features, label, secondary, split
from src.shared import Shared, fit_head, hidden


def species_count(model, test, scale):
    x, y = test
    summary, scores = [], []
    for size in range(2, len(SPECIES) + 1):
        rows = []
        for mask in combinations(range(len(SPECIES)), size):
            pred = model.predict(x[:, features(mask)], mask)
            rows.append(dict(n_species=size, species=label(mask),
                             mean_mse=case_errors(pred, y, scale).mean(),
                             mean_abs_pct=np.mean(abs(pred / y - 1)) * 100))
        scores.extend(rows)
        mse = np.array([r["mean_mse"] for r in rows])
        summary.append(dict(n_species=size, combinations=len(rows), mean_mse=mse.mean(),
                            worst_mse=mse.max(), below_1e_5=(mse < 1e-5).sum(),
                            mean_abs_pct=np.mean([r["mean_abs_pct"] for r in rows])))
        print(f"{size:2} species | {len(rows):3} sets | mean MSE {mse.mean():.5e}", flush=True)
    save_table("all_subsets.csv", scores)
    save_table("species_count.csv", summary)


def noise_ranking(model, test, scale):
    _, _, vx, vy = split()
    summary = []
    for size in (3, 4):
        rows = []
        for sigma in (0, .005, .01, .02, .05, .1):
            ranked = rank_species(model, test, (vx, vy), scale, size, sigma)
            rows.extend(ranked)
            choice = min(ranked, key=lambda row: row["validation_rank"])
            mse = np.mean([r["test_mse"] for r in ranked])
            summary.append(dict(
                n_species=size, noise_pct=sigma * 100, mean_mse=mse,
                mean_abs_pct=np.mean([r["mean_abs_pct"] for r in ranked]),
                selected_species=choice["species"], selected_test_mse=choice["test_mse"],
                selected_mean_abs_pct=choice["mean_abs_pct"], test_rank=choice["test_rank"],
            ))
            print(f"{size} species | {sigma:5.1%} noise | mean MSE {mse:.5e} | "
                  f"validation choice {choice['species']}", flush=True)
        save_table(f"ranking_{size}_species.csv", rows)
    save_table("noise_summary.csv", summary)


def generalization(model, test, scale):
    """Compare the original fit with five refits and a related simulator export."""
    x, y = data()
    rows = []

    def score(name, fitted, inputs, truth, ids):
        loss = np.array([case_errors(fitted.predict(inputs[:, features(m)], m), truth, scale)
                         for m in QUARTETS])
        mse = loss.mean(axis=1)
        per_case = loss.mean(axis=0)
        worst = per_case.argmax()
        rows.append(dict(split=name, n_train=int(fitted.state["n_train"]), cases=len(truth),
                         mean_mse=mse.mean(), below_1e_5=(mse < 1e-5).sum(),
                         worst_case=ids[worst] + 1, worst_share=per_case[worst] / per_case.sum()))
        print(f"{name:10} | mean MSE {mse.mean():.5e} | "
              f"{rows[-1]['below_1e_5']}/330 below 1e-5", flush=True)

    score("original", model, *test, np.arange(len(test[1])))
    folds = np.split(np.random.default_rng(5151).permutation(len(y)), 5)
    for i, held in enumerate(folds, 1):
        train = np.setdiff1d(np.arange(len(y)), held)
        fitted = Shared.fit(x[train], y[train])
        score(f"fold_{i}", fitted, x[held], y[held], held)
    sx, sy = secondary()
    score("secondary", model, sx, sy, np.arange(300, 300 + len(sy)))
    save_table("generalization.csv", rows)


def specialists(model, test, scale):
    """Use the same training cases, log scaling, hidden width and seed for each specialist."""
    x, y, _, _ = split()
    tx, ty = test
    state = model.state
    z = (np.log(x) - state["mu"]) / state["sd"]
    tz = (np.log(tx) - state["mu"]) / state["sd"]
    rows = []
    for mask in QUARTETS:
        cols = features(mask)
        shared = model.predict(tx[:, cols], mask)
        w, bias, output = fit_head(z[:, cols], y, int(state["seed"]))
        rates = np.clip(hidden(tz[:, cols], w, bias) @ output, 0.5, 2.0) * REF
        rows.append(dict(species=label(mask), shared_mse=case_errors(shared, ty, scale).mean(),
                         specialist_mse=case_errors(rates, ty, scale).mean()))
    save_table("specialists.csv", rows)
    for key in ("shared_mse", "specialist_mse"):
        print(f"{key} = {np.mean([r[key] for r in rows]):.6e}")
    wins = sum(r["specialist_mse"] < r["shared_mse"] for r in rows)
    print(f"Lower MSE with a specialist on {wins}/{len(rows)} sets")


def main():
    experiments = {"sizes": species_count, "noise": noise_ranking,
                   "folds": generalization, "specialists": specialists}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["all", *experiments], default="all")
    args = parser.parse_args()
    model = Shared.from_pic1()
    test = data(test=True)
    # Use the original PIC 1 MaxAbs scale for reporting only
    scale = data()[1].max(axis=0)
    for name, run in experiments.items():
        if args.mode in ("all", name):
            run(model, test, scale)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
