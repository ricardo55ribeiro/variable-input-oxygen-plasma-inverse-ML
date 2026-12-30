"""One fitted density distribution and one neural readout for arbitrary species sets."""

import itertools
import warnings
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .pic1 import CHECKPOINT, ORIGINAL, REF, SPECIES, features, split


def terms(degree):
    # Index 22 is a constant one so lower orders use the same representation
    return np.array([c + (22,)*(3-d) for d in range(1, degree+1)
                     for c in itertools.combinations_with_replacement(range(22), d)])


def products(x, indices):
    z = np.column_stack((x, np.ones(len(x))))
    i, j, k = indices.T
    return z[:, i] * z[:, j] * z[:, k]


def hidden(z, w, bias):
    return np.column_stack((np.ones(len(z)), z, np.tanh(z @ w + bias)))


def fit_head(z, y, seed, width=384):
    # A single hidden layer with frozen random weights and a fitted linear readout
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(z.shape[1], width))*0.04
    bias = rng.uniform(-1, 1, width)
    h = hidden(z, w, bias)
    output = np.linalg.lstsq(h, y / REF, rcond=1e-8)[0]
    return w, bias, output


class Shared:
    """Reconstruct log densities for the current inputs and use one fixed rate estimator."""

    def __init__(self, state):
        self.state = state
        if tuple(state["species"]) != SPECIES or not np.array_equal(state["reference"], REF):
            raise ValueError("Incompatible checkpoint")
        self.degree = int(state["degree"])
        self.indices = terms(self.degree)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            return cls(dict(checkpoint))

    @classmethod
    def from_pic1(cls, retrain=False):
        """Fit on the development split the first time a model is needed."""
        if CHECKPOINT.is_file() and not retrain:
            return cls.load(CHECKPOINT)
        x, y, _, _ = split()
        model = cls.fit(x, y)
        model.save(CHECKPOINT)
        return model

    def save(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(path, **self.state)

    @classmethod
    def fit(cls, x, y, seed=42, degree=3, ridge=1e-11):
        """Fit the density covariance and the network output from complete cases."""
        if degree not in (1, 2, 3) or ridge <= 0:
            raise ValueError("Use degree 1, 2 or 3 and positive regularization")
        log_x = np.log(x)
        mu, sd = log_x.mean(0), log_x.std(0)
        z = (log_x-mu)/sd
        design = products(z, terms(degree))
        center = design.mean(0)
        design -= center
        # A compact square root of the joint covariance, independent of all masks and labels
        _, singular, vh = np.linalg.svd(design/np.sqrt(len(x)), full_matrices=False)
        use = singular > 1e-8
        factor = vh[use]*singular[use, None]
        w, bias, output = fit_head(z, y, seed)
        state = dict(mu=mu, sd=sd, center=center, factor=factor, w=w, bias=bias,
                     output=output, degree=degree, seed=seed, ridge=ridge,
                     species=np.array(SPECIES), reference=REF, n_train=len(x))
        return cls(state)

    @lru_cache(maxsize=128)
    def projection(self, mask, noise=0.0, degree=None, ridge=None):
        """Condition the fixed joint distribution on observable products only."""
        s = self.state
        degree = self.degree if degree is None else degree
        if not 1 <= degree <= self.degree:
            raise ValueError("Unsupported degree for this checkpoint")
        obs = features(mask)
        available = np.zeros(23, dtype=bool)
        available[obs + [22]] = True
        limit = min(2, degree) if noise else degree
        idx = np.flatnonzero(available[self.indices].all(1) &
                             ((self.indices != 22).sum(1) <= limit))
        f = s["factor"][:, idx]
        gram = f.T @ f
        gram.flat[::len(idx)+1] += float(s["ridge"] if ridge is None else ridge)
        shift = s["center"][idx].copy()
        if noise:
            # Approximate centered log errors as independent Gaussians
            var = (noise / s["sd"][obs])**2
            n = len(obs)
            extra = np.diag(var)
            gram[:n, :n] += extra
            if limit == 2:
                # Covariance increase for all products of two noisy coordinates
                base = f[:, :n].T @ f[:, :n]
                i, j = np.triu_indices(n)
                shift[n:] += extra[i, j]
                def pairs(cov):
                    return (cov[np.ix_(i, i)]*cov[np.ix_(j, j)]
                            + cov[np.ix_(i, j)]*cov[np.ix_(j, i)])
                gram[n:, n:] += pairs(base+extra)-pairs(base)
        cross = f.T @ s["factor"][:, :22]
        weights = cho_solve(cho_factor(gram, check_finite=False), cross, check_finite=False)
        return idx, shift, weights

    def complete(self, obs, mask, noise=0.0, **options):
        """Return full standardized log densities from only the supplied columns."""
        if not 2 <= len(mask) <= 11 or tuple(sorted(set(mask))) != mask or min(mask) < 0 or max(mask) > 10:
            raise ValueError("Expected 2 to 11 distinct, ordered species indices")
        if not np.isfinite(noise) or not 0 <= noise <= 0.1:
            raise ValueError("Expected fractional noise from 0 to 0.1")
        obs = np.asarray(obs, dtype=np.float64)
        if obs.ndim != 2 or obs.shape[1] != 2*len(mask):
            raise ValueError("Input must contain only selected columns at both pressures")
        if not np.isfinite(obs).all() or np.any(obs <= 0):
            raise ValueError("Densities must be finite and positive")
        s = self.state
        cols = features(mask)
        measured = (np.log(obs) + 0.5*noise**2 - s["mu"][cols])/s["sd"][cols]
        if len(mask) == 11 and noise == 0:
            return measured
        idx, shift, weights = self.projection(mask, noise, **options)
        filled = np.zeros((len(obs), 22))
        filled[:, cols] = measured
        estimate = (products(filled, self.indices[idx]) - shift) @ weights
        if noise == 0:
            estimate[:, cols] = measured
        return estimate

    def rates(self, z):
        s = self.state
        normalized = hidden(z, s["w"], s["bias"]) @ s["output"]
        return np.clip(normalized, 0.5, 2.0) * REF

    def predict(self, obs, mask, noise=0.0, **options):
        """Predict a batch. Noise is a fraction and species indices start at zero."""
        return self.rates(self.complete(obs, mask, noise, **options))

    def leverage(self, obs, mask):
        """Check support in the observed clean product space without using the true rates"""
        s = self.state
        cols = features(mask)
        idx, shift, _ = self.projection(mask)
        z = np.zeros((len(obs), 22))
        z[:, cols] = (np.log(obs)-s["mu"][cols])/s["sd"][cols]
        centered = products(z, self.indices[idx]) - shift
        f = s["factor"][:, idx]
        c = f.T @ f
        c.flat[::len(c)+1] += float(s["ridge"])
        whitened = solve_triangular(np.linalg.cholesky(c), centered.T, lower=True)
        return (whitened**2).sum(0)/int(s["n_train"])

    def estimate(self, densities, noise_pct=0.0):
        """Predict SI rates from named [1 Torr, 10 Torr] pairs and a noise level in percent."""
        aliases = {name: j for names in (ORIGINAL, SPECIES) for j, name in enumerate(names)}
        by_id = {}
        for name, pair in densities.items():
            if name not in aliases or aliases[name] in by_id:
                raise ValueError(f"Unknown or repeated species {name}")
            if np.shape(pair) != (2,) or np.asarray(pair).dtype.kind not in "iuf":
                raise ValueError(f"Supply [1 Torr, 10 Torr] for {name}")
            by_id[aliases[name]] = pair
        mask = tuple(sorted(by_id))
        obs = np.array([by_id[j] for j in mask], dtype=np.float64).T.reshape(1, -1)
        p = self.predict(obs, mask, noise_pct/100)[0]
        cols = features(mask)
        spread = np.hypot(self.state["sd"][cols], noise_pct/100)
        if np.any(np.abs(np.log(obs) - self.state["mu"][cols]) > 8*spread):
            raise ValueError("Far outside the fitted range. Check units, pressure order and noise")
        if noise_pct == 0 and len(mask) in (3, 4) and self.leverage(obs, mask)[0] > 1:
            warnings.warn("High leverage for this clean input. Check support and precision before use")
        if np.any((p == 0.5*REF) | (p == 2*REF)):
            warnings.warn("A rate reached a simulation bound. Check measurement precision and noise")
        return {f"K{i+1}": float(rate) for i, rate in enumerate(p)}
