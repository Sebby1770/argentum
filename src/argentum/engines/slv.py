"""Stochastic local volatility: Heston dynamics, leverage-calibrated to a surface.

    dS/S = (r − q) dt + L(S, t) √V dW₁
    dV   = κ (θ − V) dt + η σ √V dW₂,       d⟨W₁, W₂⟩ = ρ dt

``η`` (the *mixing fraction*) scales the vol of variance: ``η = 0`` freezes V
on its deterministic path and SLV collapses to Dupire local vol; ``η = 1`` is
the full stochastic-vol dynamics. Whatever η, Gyöngy's theorem fixes the
leverage so the model reprices every vanilla on the surface:

    L(S, t)² = σ_LV(S, t)² / E[V_t | S_t = S]

:func:`calibrate_slv` estimates the conditional expectation with the
particle method (Guyon & Henry-Labordère 2012): simulate particles forward,
and at each step regress V on log-moneyness by quantile binning, tabulating L
on a (t, k) grid. :func:`slv_paths` then prices on fresh, independent paths
using that table, so calibration noise and pricing noise are not the same
draws. The variance uses full-truncation Euler, the log-price log-Euler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from argentum.errors import InputError
from argentum.models.charfn import HestonCF


@dataclass(frozen=True)
class SLVModel:
    """A calibrated SLV model: Heston parameters, mixing η and a leverage table."""

    heston: HestonCF
    mixing: float
    texp: float
    ks: np.ndarray = field(repr=False)  # log-moneyness grid
    leverage: np.ndarray = field(repr=False)  # shape (n_steps, n_k), at step-start times
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def n_steps(self) -> int:
        return int(self.leverage.shape[0])

    def leverage_at(self, step: int, k: np.ndarray) -> np.ndarray:
        return np.interp(k, self.ks, self.leverage[min(step, self.n_steps - 1)])


def _local_vol_table(surface: Any, ks: np.ndarray, ts: np.ndarray) -> np.ndarray:
    from argentum.engines.paths import _local_vol_table as table

    return table(surface, ks, ts)


def _step_variance(v: np.ndarray, kappa: float, theta: float, vol_of_var: float, dt: float, z: np.ndarray) -> np.ndarray:
    vp = np.maximum(v, 0.0)
    return v + kappa * (theta - vp) * dt + vol_of_var * np.sqrt(vp * dt) * z


def _conditional_variance(k: np.ndarray, v: np.ndarray, ks: np.ndarray, n_bins: int) -> np.ndarray:
    """E[V | k] on the grid ``ks`` by quantile binning (flat beyond the outer bins)."""
    order = np.argsort(k)
    k_sorted, v_sorted = k[order], np.maximum(v[order], 0.0)
    edges = np.linspace(0, k.size, n_bins + 1).astype(int)
    centres = np.array([k_sorted[a:b].mean() for a, b in zip(edges[:-1], edges[1:]) if b > a])
    means = np.array([v_sorted[a:b].mean() for a, b in zip(edges[:-1], edges[1:]) if b > a])
    return np.interp(ks, centres, means)


def calibrate_slv(
    surface: Any,
    heston: HestonCF,
    spot: float,
    rate: float,
    div: float,
    texp: float,
    *,
    mixing: float = 0.5,
    n_particles: int = 30_000,
    n_steps: int | None = None,
    n_bins: int = 40,
    n_k: int = 201,
    seed: int = 101,
) -> SLVModel:
    """Particle-method leverage calibration of SLV to an (e)SSVI surface."""
    from argentum.engines.paths import _check_grid

    if not 0.0 <= mixing <= 1.0:
        raise InputError("mixing must be in [0, 1]")
    steps = n_steps if n_steps is not None else max(20, int(round(100 * texp)))
    _check_grid(n_particles, steps, texp)
    if not 5 <= n_bins <= n_particles // 50:
        raise InputError("n_bins must be at least 5 and leave 50 particles per bin")
    dt = texp / steps
    width = 6.0 * math.sqrt(float(surface.total_variance(0.0, texp)))
    ks = np.linspace(-max(width, 0.5), max(width, 0.5), n_k)
    t_mid = (np.arange(steps) + 0.5) * dt
    lv = _local_vol_table(surface, ks, t_mid)
    kappa, theta, sigma, rho, v0 = heston.kappa, heston.theta, heston.sigma, heston.rho, heston.v0
    eta_sigma = mixing * sigma
    rng = np.random.default_rng(seed)
    k = np.zeros(n_particles)
    v = np.full(n_particles, v0)
    table = np.empty((steps, n_k))
    rho_c = math.sqrt(1.0 - rho * rho)
    for i in range(steps):
        cond = _conditional_variance(k, v, ks, n_bins) if i else np.full(n_k, v0)
        lev = lv[i] / np.sqrt(np.maximum(cond, 1e-8))
        table[i] = np.clip(lev, 0.0, 50.0)
        z1 = rng.standard_normal(n_particles)
        z2 = rho * z1 + rho_c * rng.standard_normal(n_particles)
        vp = np.maximum(v, 0.0)
        lk = np.interp(k, ks, table[i])
        k = k - 0.5 * lk * lk * vp * dt + lk * np.sqrt(vp * dt) * z2
        v = _step_variance(v, kappa, theta, eta_sigma, dt, z1)
    return SLVModel(
        heston,
        mixing,
        texp,
        ks,
        table,
        meta={"n_particles": n_particles, "n_steps": steps, "n_bins": n_bins, "seed": seed},
    )


def slv_paths(
    model: SLVModel,
    spot: float,
    rate: float,
    div: float,
    *,
    n_paths: int = 20_000,
    n_steps: int | None = None,
    seed: int = 7,
) -> np.ndarray:
    """Spot paths under a calibrated SLV model, on fresh random numbers.

    ``n_steps`` may differ from the calibration grid; the leverage is read
    from the calibration step whose interval contains each time.
    """
    from argentum.engines.paths import _check_grid

    steps = n_steps if n_steps is not None else model.n_steps
    _check_grid(n_paths, steps, model.texp)
    dt = model.texp / steps
    h = model.heston
    eta_sigma = model.mixing * h.sigma
    rho_c = math.sqrt(1.0 - h.rho * h.rho)
    rng = np.random.default_rng(seed)
    k = np.zeros(n_paths)
    v = np.full(n_paths, h.v0)
    out = np.empty((n_paths, steps + 1))
    out[:, 0] = spot
    cal_dt = model.texp / model.n_steps
    for i in range(steps):
        z1 = rng.standard_normal(n_paths)
        z2 = h.rho * z1 + rho_c * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        lk = model.leverage_at(int((i * dt + 1e-12) // cal_dt), k)
        k = k - 0.5 * lk * lk * vp * dt + lk * np.sqrt(vp * dt) * z2
        v = _step_variance(v, h.kappa, h.theta, eta_sigma, dt, z1)
        out[:, i + 1] = spot * math.exp((rate - div) * (i + 1) * dt) * np.exp(k)
    return out
