"""Path simulation for exotics: local volatility, Heston, Bates and GBM.

Every simulator returns spot paths of shape ``(n_paths, n_steps + 1)`` on an
equally spaced grid, column 0 being today. They share one contract so the
same payoff code prices an exotic under any model.

- :func:`local_vol_paths` — Dupire local vol read off a fitted (e)SSVI
  surface, log-Euler stepping. Smile-consistent by construction: vanillas
  repriced on these paths recover the surface's implied vols.
- :func:`heston_paths` — Andersen (2008) quadratic-exponential scheme for the
  variance and his central discretisation of the log-price, with optional
  Merton jumps (Bates).
- :func:`gbm_paths` — re-exported from :mod:`argentum.engines.lsm`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from argentum.engines.lsm import gbm_paths
from argentum.errors import InputError
from argentum.models.charfn import BatesCF, BlackScholesCF, HestonCF

MAX_CELLS = 20_000_000  # n_paths × (n_steps + 1) per simulation (≈160 MB of float64)

__all__ = ["MAX_CELLS", "gbm_paths", "heston_paths", "local_vol_paths", "model_paths"]


def _check_grid(n_paths: int, n_steps: int, texp: float) -> None:
    if n_paths < 2 or n_steps < 1:
        raise InputError("need n_paths >= 2 and n_steps >= 1")
    if n_paths * (n_steps + 1) > MAX_CELLS:
        raise InputError(f"n_paths × (n_steps + 1) exceeds {MAX_CELLS:,}; use fewer paths or steps")
    if not (texp > 0.0 and math.isfinite(texp)):
        raise InputError("texp must be positive and finite")


def _local_vol_table(surface: Any, ks: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """σ_loc on a (t, k) grid; where a slice is not locally valid, use implied vol."""
    kg, tg = np.meshgrid(ks, ts)
    try:
        sig = surface.local_vol(kg, tg)
    except InputError:
        # Evaluate row by row and patch the few invalid points with implied vol.
        rows = []
        for t in ts:
            g = surface.density_factor(ks, t)
            iv = surface.implied_vol(ks, t)
            safe = g > 1e-10
            row = iv.copy()
            if np.any(safe):
                row[safe] = surface.local_vol(ks[safe], t)
            rows.append(row)
        sig = np.vstack(rows)
    return np.clip(np.nan_to_num(sig, nan=0.2), 1e-3, 5.0)


def local_vol_paths(
    surface: Any,
    spot: float,
    rate: float,
    div: float,
    texp: float,
    *,
    n_paths: int = 20_000,
    n_steps: int = 100,
    seed: int = 7,
    antithetic: bool = True,
    n_k: int = 301,
) -> np.ndarray:
    """Spot paths under the Dupire local vol of an SSVI / eSSVI surface.

    The surface is in log-moneyness against the forward, so the state is
    ``k_t = ln(S_t / F_t)``. Local vol is tabulated once on a (t, k) grid and
    interpolated linearly in ``k`` (flat beyond the grid) at each step.
    """
    _check_grid(n_paths, n_steps, texp)
    dt = texp / n_steps
    t_mid = (np.arange(n_steps) + 0.5) * dt
    width = 6.0 * math.sqrt(float(surface.total_variance(0.0, texp)))
    ks = np.linspace(-max(width, 0.5), max(width, 0.5), n_k)
    table = _local_vol_table(surface, ks, t_mid)
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal((half, n_steps))
    if antithetic:
        z = np.vstack([z, -z])
    out = np.empty((z.shape[0], n_steps + 1))
    out[:, 0] = spot
    k = np.zeros(z.shape[0])  # ln(S/F) starts at 0
    sqdt = math.sqrt(dt)
    for i in range(n_steps):
        sig = np.interp(k, ks, table[i])
        k = k - 0.5 * sig * sig * dt + sig * sqdt * z[:, i]
        out[:, i + 1] = spot * math.exp((rate - div) * (i + 1) * dt) * np.exp(k)
    return out


def heston_paths(
    model: HestonCF | BatesCF,
    spot: float,
    rate: float,
    div: float,
    texp: float,
    *,
    n_paths: int = 20_000,
    n_steps: int = 100,
    seed: int = 7,
) -> np.ndarray:
    """Heston (or Bates) spot paths: Andersen QE variance, central log-price step."""
    _check_grid(n_paths, n_steps, texp)
    jumps = None
    if isinstance(model, BatesCF):
        jumps = (model.lam, model.mu_j, model.delta_j)
        model = model.heston
    kappa, theta, sigma, rho, v0 = model.kappa, model.theta, model.sigma, model.rho, model.v0
    dt = texp / n_steps
    e = math.exp(-kappa * dt)
    g1 = g2 = 0.5
    k0 = -rho * kappa * theta * dt / sigma
    k1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    k2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    k3 = g1 * dt * (1.0 - rho * rho)
    k4 = g2 * dt * (1.0 - rho * rho)
    if jumps is not None:
        lam, mu_j, delta_j = jumps
        comp = lam * (math.exp(mu_j + 0.5 * delta_j * delta_j) - 1.0) * dt
    rng = np.random.default_rng(seed)
    x = np.full(n_paths, math.log(spot))
    v = np.full(n_paths, v0)
    out = np.empty((n_paths, n_steps + 1))
    out[:, 0] = spot
    psi_c = 1.5
    for i in range(n_steps):
        m = theta + (v - theta) * e
        s2 = v * sigma * sigma * e * (1.0 - e) / kappa + theta * sigma * sigma * (1.0 - e) ** 2 / (2.0 * kappa)
        psi = np.divide(s2, m * m, out=np.full_like(m, 2.0), where=m > 1e-300)
        v_next = np.empty_like(v)
        quad = psi <= psi_c
        if np.any(quad):
            inv = 2.0 / psi[quad]
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1.0, 0.0))
            a = m[quad] / (1.0 + b2)
            v_next[quad] = a * (np.sqrt(b2) + rng.standard_normal(np.count_nonzero(quad))) ** 2
        expo = ~quad
        if np.any(expo):
            p = (psi[expo] - 1.0) / (psi[expo] + 1.0)
            beta = (1.0 - p) / np.maximum(m[expo], 1e-300)
            u = rng.random(np.count_nonzero(expo))
            v_next[expo] = np.where(u <= p, 0.0, np.log((1.0 - p) / np.maximum(1.0 - u, 1e-300)) / beta)
        zx = rng.standard_normal(n_paths)
        x = x + (rate - div) * dt + k0 + k1 * v + k2 * v_next + np.sqrt(np.maximum(k3 * v + k4 * v_next, 0.0)) * zx
        if jumps is not None:
            n_j = rng.poisson(lam * dt, n_paths)
            x = x + n_j * mu_j + np.sqrt(n_j) * delta_j * rng.standard_normal(n_paths) - comp
        v = v_next
        out[:, i + 1] = np.exp(x)
    return out


def model_paths(
    model: Any,
    spot: float,
    rate: float,
    div: float,
    texp: float,
    *,
    n_paths: int = 20_000,
    n_steps: int = 100,
    seed: int = 7,
) -> np.ndarray:
    """Dispatch: Black–Scholes → GBM, Heston/Bates → QE, a surface → local vol."""
    if isinstance(model, BlackScholesCF):
        _check_grid(n_paths, n_steps, texp)
        return gbm_paths(spot, rate, div, model.vol, texp, n_paths, n_steps, np.random.default_rng(seed))
    if isinstance(model, (HestonCF, BatesCF)):
        return heston_paths(model, spot, rate, div, texp, n_paths=n_paths, n_steps=n_steps, seed=seed)
    if hasattr(model, "total_variance") and hasattr(model, "local_vol"):
        return local_vol_paths(model, spot, rate, div, texp, n_paths=n_paths, n_steps=n_steps, seed=seed)
    raise InputError(f"no path simulator for {type(model).__name__}")
