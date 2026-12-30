"""Compare input species for one LoKI case from the PIC 1 test set."""

import argparse
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from src.pic1 import SPECIES, data
from src.shared import Shared


EXAMPLES = {
    "A": (0, 1, 2, 3),
    "B": (0, 1, 2, 5),
    "C": (5, 6, 9, 10),
    "D": (4, 6, 7, 8),
    "E": tuple(range(11)),
}


def run(args):
    if args.list:
        for index, name in enumerate(SPECIES, 1):
            print(f"{index:2}  {name}")
        return
    x, y = data(test=True)
    case = args.case - 1
    noise = args.noise_pct
    if not 0 <= noise <= 10:
        raise ValueError("Expected 0 to 10 percent noise")
    values = x[case].reshape(2, len(SPECIES))
    if noise:
        rng = np.random.default_rng(args.seed)
        values = values*rng.normal(1, noise/100, values.shape)
    masks = EXAMPLES
    if args.species:
        if len(args.species) < 2 or len(set(args.species)) != len(args.species):
            raise ValueError("Select at least two distinct species")
        masks = {"*": tuple(j-1 for j in args.species)}
    model = Shared.from_pic1()
    print(f"PIC 1 case {case+1}  |  {noise:g}% simulated noise  |  one shared checkpoint")
    print("K1 and K3 in m^3/s, K2 in m^6/s")
    print(f"{'':4} {'K1':>14} {'K2':>14} {'K3':>14}   Species")

    def line(label, rates, name):
        print(f"{label:4} " + " ".join(f"{r:14.7e}" for r in rates) + "   " + name)

    line("True", y[case], "Reference")
    for label, mask in masks.items():
        obs = {SPECIES[j]: values[:, j].tolist() for j in mask}
        estimates = model.estimate(obs, noise)
        line(label, estimates.values(), ", ".join(obs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(1, 101), default=1, metavar="N",
                        help="LoKI test case from 1 to 100 (default 1)")
    parser.add_argument("--species", type=int, nargs="+", choices=range(1, len(SPECIES)+1), metavar="ID",
                        help="Choose 2 to 11 distinct species or omit to compare five sets")
    parser.add_argument("--list", action="store_true", help="Print species numbers")
    parser.add_argument("--noise-pct", type=float, default=0,
                        help="Relative standard deviation of simulated noise, 0 to 10 percent (default 0)")
    parser.add_argument("--seed", type=int, default=7901, help="Noise seed for simulated cases")
    try:
        with threadpool_limits(limits=1):
            run(parser.parse_args())
    except (ValueError, OSError) as exc:
        print(f"Input error - {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
