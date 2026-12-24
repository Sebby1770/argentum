"""Rough volatility: the rough Bergomi model, simulated exactly on a grid.

Bayer, Friz & Gatheral (2016)::

    dS/S = (r − q) dt + √v_t dZ_t,     Z = ρ W + √(1 − ρ²) W⊥
    v_t  = ξ₀(t) · exp(η Ŵ_t − ½ η² t^{2H})
    Ŵ_t  = √(2H) ∫₀ᵗ (t − s)^{H − ½} dW_s          (Var Ŵ_t = t^{2H})

With ``H < ½`` volatility is *rough*: the at-the-money skew explodes like
``T^{H − ½}`` as expiry shrinks, which is the short-dated put wing that no
diffusive model in this library (Heston, SSVI, local vol away from the
surface) reproduces from a single parameter set.

Simulation uses the hybrid scheme of Bennedsen, Lunde & Pakkanen (2017)
with κ = 1: the singular near-field of the Volterra kernel is drawn exactly
(jointly Gaussian with the Brownian increment), the far field is a Riemann sum
at the optimal points ``b*_k``, done for all paths at once by FFT convolution —
O(n log n) per path and accurate for any H in (0, ½]. The spot is advanced by
log-Euler with left-point variance.

:func:`atm_skew_term_structure` measures the market's roughness directly: it
fits ``|∂σ/∂k|₀ ∝ T^{H − ½}`` to a fitted surface, an estimate of H from the
quotes alone. :func:`calibrate_rbergomi` fits (H, η, ρ) to a chain's short
end with common random numbers, taking ξ₀(t) from the surface's ATM total
variance so the term structure of ATM vol is honoured by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from argentum.errors import InputError


def _volterra_increments(
    hurst: float, dt: float, n_steps: int, n_paths: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Hybrid-scheme draws: (Ŵ at t_1..t_n, Brownian increments dW), each (n_paths, n_steps)."""
    a = hurst - 0.5
    # Near field: (dW_i, ∫_{t_{i-1}}^{t_i} (t_i − s)^a dW_s) are jointly Gaussian.
    c11 = dt
    c12 = dt ** (a + 1.0) / (a + 1.0)
    c22 = dt ** (2.0 * a + 1.0) / (2.0 * a + 1.0)
    # 2×2 Cholesky written out: robust at H = ½, where the pair is perfectly correlated.
    z1 = rng.standard_normal((n_paths, n_steps))
    z2 = rng.standard_normal((n_paths, n_steps))
    dw = math.sqrt(c11) * z1
    near = (c12 / c11) * dw + math.sqrt(max(c22 - c12 * c12 / c11, 0.0)) * z2
    # Far field: Σ_{k≥2} (b*_k dt)^a dW_{i−k+1}, b*_k = ((k^{a+1} − (k−1)^{a+1})/(a+1))^{1/a}.
    k = np.arange(2, n_steps + 1, dtype=float)
    if a == 0.0:
        gamma = np.ones_like(k)
    else:
        b_star = ((k ** (a + 1.0) - (k - 1.0) ** (a + 1.0)) / (a + 1.0)) ** (1.0 / a)
        gamma = (b_star * dt) ** a
    kernel = np.concatenate([[0.0], gamma])  # kernel[j] multiplies dW_{i−j}, j ≥ 1
    size = 1 << int(math.ceil(math.log2(2 * n_steps)))
    far = np.fft.irfft(np.fft.rfft(dw, size, axis=1) * np.fft.rfft(kernel, size), size, axis=1)[:, :n_steps]
    w_hat = math.sqrt(2.0 * hurst) * (near + far)
    return w_hat, dw


@dataclass(frozen=True)
class RoughBergomi:
    """rBergomi parameters; ``xi0(t)`` is the forward variance curve (callable or flat)."""

    hurst: float
    eta: float
    rho: float
    xi0: float | Callable[[np.ndarray], np.ndarray] = 0.04
    meta: dict[str, Any] = field(default_factory=dict, compare=False)
    name: str = "rough_bergomi"

    def __post_init__(self) -> None:
        if not 0.0 < self.hurst <= 0.5:
            raise InputError("Hurst exponent must be in (0, 0.5]")
        if not (math.isfinite(self.eta) and self.eta >= 0.0):
            raise InputError("eta must be >= 0")
        if not -1.0 < self.rho < 1.0:
            raise InputError("rho must be in (-1, 1)")
        if not callable(self.xi0) and not (math.isfinite(self.xi0) and self.xi0 > 0.0):
            raise InputError("xi0 must be positive")

    def forward_variance(self, t: np.ndarray) -> np.ndarray:
        if callable(self.xi0):
            return np.maximum(np.asarray(self.xi0(np.asarray(t, dtype=float)), dtype=float), 1e-10)
        return np.full(np.shape(t), float(self.xi0))


def rbergomi_paths(
    model: RoughBergomi,
    spot: float,
    rate: float,
    div: float,
    texp: float,
    *,
    n_paths: int = 20_000,
    n_steps: int = 100,
    seed: int = 7,
    antithetic: bool = True,
    return_variance: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Spot paths ``(n_paths, n_steps + 1)`` under rough Bergomi (hybrid-scheme Volterra draws)."""
    from argentum.engines.paths import _check_grid

    _check_grid(n_paths, n_steps, texp)
    dt = texp / n_steps
    grid = dt * np.arange(1, n_steps + 1)
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    w_hat, dw = _volterra_increments(model.hurst, dt, n_steps, half, rng)
    perp = rng.standard_normal((half, n_steps))
    if antithetic:
        w_hat, dw, perp = np.vstack([w_hat, -w_hat]), np.vstack([dw, -dw]), np.vstack([perp, -perp])
    dz = model.rho * dw + math.sqrt(1.0 - model.rho**2) * math.sqrt(dt) * perp
    # Variance at the left end of each step: v_0 = ξ₀(0), then v at t_1..t_{n-1}.
    xi = model.forward_variance(np.concatenate([[0.0], grid[:-1]]))
    t_left = np.concatenate([[0.0], grid[:-1]])
    w_left = np.hstack([np.zeros((w_hat.shape[0], 1)), w_hat[:, :-1]])
    v = xi * np.exp(model.eta * w_left - 0.5 * model.eta**2 * t_left ** (2.0 * model.hurst))
    log_s = np.cumsum((rate - div - 0.5 * v) * dt + np.sqrt(v) * dz, axis=1)
    paths = spot * np.exp(np.hstack([np.zeros((log_s.shape[0], 1)), log_s]))
    if return_variance:
        return paths, v
    return paths


def rbergomi_smile(
    model: RoughBergomi,
    spot: float,
    rate: float,
    div: float,
    expiries: np.ndarray,
    strikes_by_expiry: list[np.ndarray],
    *,
    n_paths: int = 20_000,
    steps_per_year: int = 200,
    seed: int = 7,
) -> list[dict[str, np.ndarray]]:
    """OTM prices and implied vols for several expiries from ONE simulation.

    The grid runs to the last expiry with ``steps_per_year`` resolution and
    every expiry is read off the nearest grid point at or after it (expiries
    are snapped onto the grid; the snapped time is reported). Strikes the
    simulation cannot resolve get a NaN vol rather than a fictitious one.
    """
    from argentum.models.vectorized import implied_vol_array

    exps = np.asarray(expiries, dtype=float)
    if exps.size == 0 or np.any(exps <= 0.0):
        raise InputError("expiries must be positive")
    t_max = float(exps.max())
    n_steps = max(8, int(math.ceil(steps_per_year * t_max)))
    paths = rbergomi_paths(model, spot, rate, div, t_max, n_paths=n_paths, n_steps=n_steps, seed=seed)
    assert isinstance(paths, np.ndarray)
    dt = t_max / n_steps
    out = []
    for te, ks in zip(exps, strikes_by_expiry):
        idx = min(n_steps, max(1, int(math.ceil(te / dt - 1e-9))))
        t_grid = idx * dt
        s_t = paths[:, idx]
        k = np.asarray(ks, dtype=float)
        fwd = spot * math.exp((rate - div) * t_grid)
        is_call = k >= fwd
        w = np.where(is_call, 1.0, -1.0)
        pay = np.maximum(w * (s_t[:, None] - k), 0.0) * math.exp(-rate * t_grid)
        price = pay.mean(axis=0)
        se = pay.std(axis=0) / math.sqrt(pay.shape[0])
        iv = implied_vol_array(price, spot, k, rate, div, t_grid, np.where(is_call, "call", "put"), errors="nan")
        # A price within a few standard errors of zero has no usable vol: inverting
        # it (or an exact 0 when no path reached the strike) would draw a false smile.
        iv = np.where(price > 4.0 * se, iv, np.nan)
        out.append({"texp": t_grid, "strike": k, "price": price, "std_error": se, "implied_vol": iv})
    return out


def atm_skew_term_structure(surface: Any, expiries: np.ndarray, *, dk: float = 1e-3) -> dict[str, Any]:
    """ATM skew |∂σ/∂k| at each expiry and its power-law fit ``c · T^{H − ½}``.

    Returns the implied Hurst exponent ``H = ½ + slope`` of log|skew| on
    log T: the market's roughness read straight off a fitted surface.
    """
    t = np.asarray(expiries, dtype=float)
    if t.size < 2 or np.any(t <= 0.0):
        raise InputError("need at least two positive expiries")
    skew = (surface.implied_vol(dk, t) - surface.implied_vol(-dk, t)) / (2.0 * dk)
    mag = np.abs(skew)
    if np.any(mag <= 0.0):
        raise InputError("flat ATM skew at some expiry: no power law to fit")
    slope, intercept = np.polyfit(np.log(t), np.log(mag), 1)
    return {
        "texp": t.tolist(),
        "atm_skew": skew.tolist(),
        "power_law_exponent": float(slope),
        "implied_hurst": float(slope + 0.5),
        "prefactor": float(math.exp(intercept)),
    }


def forward_variance_from_surface(
    surface: Any, t_max: float, *, spot: float = 100.0, rate: float = 0.0, div: float = 0.0, n: int = 24
) -> Callable[[np.ndarray], np.ndarray]:
    """ξ₀(t) = d/dt [σ²_var(t)·t] from the surface's variance-swap curve.

    In rough Bergomi ``E[∫₀ᵀ v_t dt] = ∫₀ᵀ ξ₀``, the *variance-swap* total
    variance — not the ATM implied one, which sits below it by the skew's
    convexity premium. Using ATM variance starves the model of variance and
    forces the shape parameters to compensate.
    """
    from argentum.varswap import variance_swap_strike

    ts = np.linspace(t_max / n, t_max, n)
    total = np.array([variance_swap_strike(surface, float(t), spot=spot, rate=rate, div=div)["variance"] * t for t in ts])
    total = np.maximum.accumulate(np.concatenate([[0.0], total]))  # integrated variance never falls
    knots = np.concatenate([[0.0], ts])
    slopes = np.maximum(np.diff(total) / np.diff(knots), 1e-8)

    def xi(t: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(knots, np.asarray(t, dtype=float), side="right") - 1, 0, slopes.size - 1)
        return slopes[idx]

    return xi


def calibrate_rbergomi(
    chain: Any,
    surface: Any,
    *,
    max_texp: float = 0.6,
    max_sd: float = 2.5,
    n_paths: int = 20_000,
    steps_per_year: int = 120,
    seed: int = 11,
    x0: tuple[float, float, float] = (0.1, 1.5, -0.8),
    maxiter: int = 30,
) -> RoughBergomi:
    """Fit (H, η, ρ) to the chain's out-of-the-money quotes up to ``max_texp``.

    Quotes beyond ``max_sd`` ATM standard deviations are skipped (and counted):
    Monte Carlo cannot price far wings precisely enough to invert them.
    Forward variance comes from the surface, so only the smile *shape* is
    fitted. A fixed seed (common random numbers) makes the Monte Carlo
    objective smooth in the parameters; the reported RMSE is re-measured on
    a larger, independent simulation.
    """
    from argentum.calibration import levenberg_marquardt
    from argentum.models.vectorized import greeks_array

    # Monte Carlo cannot resolve far wings (a handful of paths finish there), so
    # quotes beyond ``max_sd`` ATM standard deviations are left out and counted.
    atm_sd = np.sqrt(np.maximum(surface.total_variance(0.0, chain.texp), 1e-12))
    in_range = np.abs(chain.log_moneyness) <= max_sd * atm_sd
    window = (chain.texp <= max_texp + 1e-12) & chain.otm()
    sel = window & in_range
    if np.count_nonzero(sel) < 6:
        raise InputError("need at least six OTM quotes inside max_texp")
    exps = np.unique(chain.texp[sel])
    strikes = [chain.strike[sel & (chain.texp == te)] for te in exps]
    market = [chain.iv[sel & (chain.texp == te)] for te in exps]
    xi = forward_variance_from_surface(surface, float(exps.max()) * 1.05, spot=chain.spot, rate=chain.rate, div=chain.div)

    def model_of(x: np.ndarray) -> RoughBergomi:
        return RoughBergomi(float(x[0]), float(x[1]), float(x[2]), xi)

    def residual(x: np.ndarray) -> np.ndarray:
        try:
            smiles = rbergomi_smile(model_of(x), chain.spot, chain.rate, chain.div, exps, strikes,
                                    n_paths=n_paths, steps_per_year=steps_per_year, seed=seed)
        except InputError:
            return np.full(sum(m.size for m in market), 1.0)
        errs = []
        for sm, mk in zip(smiles, market):
            e = sm["implied_vol"] - mk
            errs.append(np.where(np.isfinite(e), e, 0.5))
        return np.concatenate(errs)

    x = levenberg_marquardt(
        residual, np.array(x0, dtype=float),
        bounds=[(0.02, 0.5), (0.05, 5.0), (-0.99, 0.0)], maxiter=maxiter, strict=False,
    )
    model = model_of(x)
    check = rbergomi_smile(model, chain.spot, chain.rate, chain.div, exps, strikes,
                           n_paths=4 * n_paths, steps_per_year=steps_per_year, seed=seed + 1000)
    errs = np.concatenate([c["implied_vol"] - m for c, m in zip(check, market)])
    finite = np.isfinite(errs)
    vega = np.concatenate([
        greeks_array(chain.spot, c["strike"], chain.rate, chain.div, m, c["texp"], np.where(c["strike"] >= chain.spot, 1.0, -1.0))["vega"]
        for c, m in zip(check, market)
    ])
    vol_se = np.concatenate([c["std_error"] for c in check]) / np.maximum(vega, 1e-12)
    return RoughBergomi(
        model.hurst, model.eta, model.rho, xi,
        meta={
            "rmse_vol": float(np.sqrt(np.mean(errs[finite] ** 2))) if np.any(finite) else float("inf"),
            "max_abs_vol_error": float(np.max(np.abs(errs[finite]))) if np.any(finite) else float("inf"),
            "mc_vol_se": float(np.median(vol_se[finite])) if np.any(finite) else float("nan"),
            "n_quotes": int(errs.size),
            "n_skipped_far_wing": int(np.count_nonzero(window & ~in_range)),
            "expiries": exps.tolist(),
            "max_texp": max_texp,
        },
    )
