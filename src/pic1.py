"""LoKI density pairs and reaction-rate coefficients for the O2_novib scheme."""

from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "Results_NN"
CHECKPOINT = ROOT / "saved_weights" / "shared.npz"

SPECIES = ("O2(X)", "O2(a)", "O2(b)", "O2(Hz)", "O2+(X)", "O(3P)",
           "O(1D)", "O+(gnd)", "O-(gnd)", "O3(X)", "O3(exc)")
ORIGINAL = ("O2(X)", "O2(a1Dg)", "O2(b1Sg+)", "O2(A3Su+_C3Du_c1Su-)",
            "O2(+,X)", "O(3P)", "O(1D)", "O(+,gnd)", "O(-,gnd)", "O3(X)", "O3(exc)")

# Reference values of K1, K2 and K3 in m^3/s, m^6/s and m^3/s
REF = np.array([7.6e-22, 3e-44, 4e-20])
QUARTETS = tuple(combinations(range(len(SPECIES)), 4))

# The original exports store one block of rows per pressure
DIGESTS = {
    "2surrog": "1b596850d048a74227d96317a9fc94c7d024bda26b0ec807f915ecd272c9edd5",
    "2surrog_test": "3200efa0c9c205744bf3da593eed409c716d8a38562edfbecac46763ccc71b2f",
    "3surrog": "e872c078b0c490b4ac2bbddc93156b0742c9df76df3d0a0e6f320438b203eab7",
}


def features(mask):
    """Selected columns, with the 1 Torr block first."""
    return [j + offset for offset in (0, len(SPECIES)) for j in mask]


def label(mask):
    return " + ".join(SPECIES[j] for j in mask)


def _read(name):
    path = DATA / f"datapoints_O2_novib_mainNet_{name}.txt"
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != DIGESTS[name]:
        raise ValueError(f"{path.name} differs from the original PIC 1 file")

    rows = np.loadtxt(path)
    if not np.isfinite(rows).all() or np.any(rows <= 0):
        raise ValueError(f"Invalid rates or densities in {path.name}")

    # The development export omits the pressure column
    if name == "2surrog":
        blocks = rows.reshape(2, 2000, 14)
    else:
        pressures = [133.33, 1333.3] if name == "2surrog_test" else [133.33, 266.66, 1333.3]
        blocks = rows.reshape(len(pressures), -1, 15)
        if not np.all(blocks[:, :, 3] == np.array(pressures)[:, None]):
            raise ValueError(f"Unexpected pressure order in {path.name}")

    rates = blocks[0, :, :3].copy()
    if not np.all(blocks[:, :, :3] == rates) or len(np.unique(rates, axis=0)) != len(rates):
        raise ValueError(f"Unpaired or duplicate rates in {path.name}")

    densities = np.column_stack((blocks[0, :, -11:], blocks[-1, :, -11:]))
    return densities, rates


def data(test=False):
    return _read("2surrog_test" if test else "2surrog")


def split():
    """Split whole pairs so both pressures always belong to the same set."""
    x, y = data()
    order = np.random.default_rng(43).permutation(len(x))
    train, val = order[:1800], order[1800:]
    return x[train], y[train], x[val], y[val]


def secondary():
    """Keep 1 and 10 Torr from the three-pressure file."""
    x, y = _read("3surrog")
    # The first 300 cases share sampled rate components with the original test set
    return x[300:], y[300:]
