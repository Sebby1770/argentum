"""Rough volatility: the rough Bergomi model, by the hybrid scheme.

Bayer, Friz & Gatheral (2016)::

    dS/S = (r − q) dt + √v_t dZ_t,     Z = ρ W + √(1 − ρ²) W⊥
    v_t  = ξ₀(t) · exp(η Ŵ_t − ½ η² t^{2H})
    Ŵ_t  = √(2H) ∫₀ᵗ (t − s)^{H − ½} dW_s          (Var Ŵ_t = t^{2H})

With ``H < ½`` volatility is *rough*: the at-the-money skew grows like
``T^{H − ½}`` as expiry shrinks. In Heston and Bates it levels off instead.
SSVI's power-law form can match such a skew, but it is a surface, not a model of
how volatility moves.

Simulation uses the hybrid scheme of Bennedsen, Lunde & Pakkanen (2017)
with κ = 1: the singular near-field of the Volterra kernel is drawn exactly
(jointly Gaussian with the Brownian increment), the far field is a Riemann sum
at the optimal points ``b*_k``, done for all paths at once by FFT convolution —
O(n log n) per path and accurate for any H in (0, ½]. The spot is advanced by
log-Euler with left-point variance.

Smiles are priced by *conditional* Monte Carlo (Romano & Touzi 1997). Given the
Brownian path W that drives volatility, ln S_T is normal, so each path
contributes an exact Black–Scholes price instead of one noisy payoff.

:func:`atm_skew_term_structure` fits ``|∂σ/∂k|₀ ∝ T^{H − ½}`` to a surface and
reports the H a rough model would need to match it. :func:`calibrate_rbergomi` fits (H, η, ρ) to a chain's short
end with common random numbers, taking ξ₀(t) from the surface's variance-swap
curve, so the level of variance is given and only the smile's shape is fitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from argentum.errors import InputError
from argentum.math.special import norm_cdf


def _volterra(hurst: float, dt: float, dw: np.ndarray, extra: np.ndarray, dw_fft: np.ndarray, size: int) -> np.ndarray:
    """Hybrid-scheme Ŵ at t_1..t_n from Brownian increments ``dw`` and independent normals ``extra``."""
    n_steps = dw.shape[1]
    a = hurst - 0.5
    # Near field: (dW_i, ∫_{t_{i-1}}^{t_i} (t_i − s)^a dW_s) are jointly Gaussian. The 2×2
    # Cholesky is written out: robust at H = ½, where the pair is perfectly correlated.
    c12 = dt ** (a + 1.0) / (a + 1.0)
    c22 = dt ** (2.0 * a + 1.0) / (2.0 * a + 1.0)
    near = (c12 / dt) * dw + math.sqrt(max(c22 - c12 * c12 / dt, 0.0)) * extra
    # Far field: Σ_{k≥2} (b*_k dt)^a dW_{i−k+1}, b*_k = ((k^{a+1} − (k−1)^{a+1})/(a+1))^{1/a}.
    k = np.arange(2, n_steps + 1, dtype=float)
    if a == 0.0:
        gamma = np.ones_like(k)
    else:
        gamma = dt**a * (k ** (a + 1.0) - (k - 1.0) ** (a + 1.0)) / (a + 1.0)
    kernel = np.concatenate([[0.0], gamma])  # kernel[j] multiplies dW_{i−j}
    far = np.fft.irfft(dw_fft * np.fft.rfft(kernel, size), size, axis=1)[:, :n_steps]
    return math.sqrt(2.0 * hurst) * (near + far)


def _fft_size(n_steps: int) -> int:
    return 1 << max(1, math.ceil(math.log2(2 * n_steps)))


def _volterra_increments(
    hurst: float, dt: float, n_steps: int, n_paths: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Fresh hybrid-scheme draws: (Ŵ at t_1..t_n, Brownian increments), each (n_paths, n_steps)."""
    dw = math.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    extra = rng.standard_normal((n_paths, n_steps))
    size = _fft_size(n_steps)
    return _volterra(hurst, dt, dw, extra, np.fft.rfft(dw, size, axis=1), size), dw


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
    # Left-point variance keeps the discounted spot an exact martingale.
    t_left = np.concatenate([[0.0], grid[:-1]])
    xi = model.forward_variance(t_left + 0.5 * dt)
    w_left = np.hstack([np.zeros((w_hat.shape[0], 1)), w_hat[:, :-1]])
    v = xi * np.exp(model.eta * w_left - 0.5 * model.eta**2 * t_left ** (2.0 * model.hurst))
    log_s = np.cumsum((rate - div - 0.5 * v) * dt + np.sqrt(v) * dz, axis=1)
    paths = spot * np.exp(np.hstack([np.zeros((log_s.shape[0], 1)), log_s]))
    if return_variance:
        return paths, v
    return paths


class _VolDraws:
    """Brownian inputs for one expiry, kept so that every parameter set sees the same noise."""

    def __init__(self, texp: float, n_steps: int, n_pairs: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.texp, self.n_steps, self.dt = texp, n_steps, texp / n_steps
        self.dw = math.sqrt(self.dt) * rng.standard_normal((n_pairs, n_steps))
        self.extra = rng.standard_normal((n_pairs, n_steps))
        self.size = _fft_size(n_steps)
        self.dw_fft = np.fft.rfft(self.dw, self.size, axis=1)

    def integrals(self, model: RoughBergomi) -> tuple[np.ndarray, np.ndarray]:
        """``(∫√v dW, ∫v dt)`` for each path and its antithetic twin: two (2, n_pairs) arrays."""
        w_hat = _volterra(model.hurst, self.dt, self.dw, self.extra, self.dw_fft, self.size)
        t = self.dt * np.arange(self.n_steps)
        w_left = np.hstack([np.zeros((w_hat.shape[0], 1)), w_hat[:, :-1]])
        level = np.sqrt(model.forward_variance(t + 0.5 * self.dt)) * np.exp(
            -0.25 * model.eta**2 * t ** (2.0 * model.hurst)
        )
        up = np.exp(0.5 * model.eta * w_left)
        mart, var = [], []
        for sign, factor in ((1.0, up), (-1.0, 1.0 / up)):
            root_v = level * factor
            mart.append(sign * np.einsum("ij,ij->i", root_v, self.dw))
            var.append(self.dt * np.einsum("ij,ij->i", root_v, root_v))
        return np.array(mart), np.array(var)


def _conditional_prices(
    model: RoughBergomi, draws: _VolDraws, spot: float, rate: float, div: float, strikes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-the-money prices (calls at or above the forward) and their standard errors."""
    mart, var = draws.integrals(model)
    t, rho2 = draws.texp, model.rho**2
    fwd = spot * math.exp((rate - div) * t)
    # Given W, ln S_T is normal: mean shift ρ∫√v dW − ½ρ²∫v, variance (1 − ρ²)∫v.
    f = fwd * np.exp(model.rho * mart - 0.5 * rho2 * var)
    sd = np.sqrt((1.0 - rho2) * var)
    w = np.where(strikes >= fwd, 1.0, -1.0)
    kk, ww = strikes[:, None, None], w[:, None, None]
    d1 = np.log(f / kk) / sd + 0.5 * sd
    values = ww * (f * norm_cdf(ww * d1) - kk * norm_cdf(ww * (d1 - sd)))
    pairs = values.mean(axis=1)  # antithetic twins are averaged before measuring noise
    # E[f] is the forward exactly, so the simulated forward is a free control variate.
    gap = f.mean(axis=0) - fwd
    centred = gap - gap.mean()
    spread = float(centred @ centred)
    beta = (pairs - pairs.mean(axis=1, keepdims=True)) @ centred / spread if spread > 1e-24 else np.zeros(strikes.size)
    adjusted = math.exp(-rate * t) * (pairs - beta[:, None] * gap)
    return adjusted.mean(axis=1), adjusted.std(axis=1, ddof=1) / math.sqrt(adjusted.shape[1])


def _conditional_smile(
    model: RoughBergomi, draws: _VolDraws, spot: float, rate: float, div: float, strikes: np.ndarray
) -> dict[str, Any]:
    from argentum.models.vectorized import greeks_array, implied_vol_array

    k, t = np.asarray(strikes, dtype=float), draws.texp
    price, se = _conditional_prices(model, draws, spot, rate, div, k)
    kind = np.where(k >= spot * math.exp((rate - div) * t), "call", "put")
    # A price within a few standard errors of zero has no usable vol: report NaN, not a false 0.
    ok = price > 4.0 * se
    iv = implied_vol_array(np.where(ok, price, 0.0), spot, k, rate, div, t, kind, errors="nan")
    iv = np.where(ok, iv, np.nan)
    ok = np.isfinite(iv)
    vega = greeks_array(spot, k, rate, div, np.where(ok, iv, 0.2), t, kind)["vega"]
    vol_se = np.where(ok, se / np.maximum(vega, 1e-300), np.nan)
    return {"texp": t, "strike": k, "price": price, "std_error": se, "implied_vol": iv, "vol_std_error": vol_se}


def rbergomi_smile(
    model: RoughBergomi,
    spot: float,
    rate: float,
    div: float,
    expiries: Any,
    strikes_by_expiry: list[np.ndarray],
    *,
    n_paths: int = 20_000,
    n_steps: int = 256,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Out-of-the-money prices and implied vols by conditional Monte Carlo.

    Given the volatility's Brownian path the spot is lognormal, so each path
    contributes an exact Black–Scholes price (Romano & Touzi 1997); antithetic
    twins and the simulated forward as a control variate cut the noise further.

    Every expiry gets its own grid of ``n_steps``. That matters: rough paths
    converge slowly in the step (weak order about 3H + ½), and sharing one coarse
    calendar grid left a one-month smile almost a vol point out.
    """
    exps = np.asarray(expiries, dtype=float)
    if exps.size == 0 or np.any(exps <= 0.0) or exps.size != len(strikes_by_expiry):
        raise InputError("need positive expiries, each with its own strikes")
    if n_paths < 200 or n_steps < 8 or n_paths * n_steps > 20_000_000:
        raise InputError("need n_paths >= 200, n_steps >= 8 and at most 20 million path-steps")
    return [
        _conditional_smile(model, _VolDraws(float(t), n_steps, n_paths // 2, seed + 7919 * i), spot, rate, div, k)
        for i, (t, k) in enumerate(zip(exps, strikes_by_expiry))
    ]


def atm_skew_term_structure(surface: Any, expiries: np.ndarray, *, dk: float = 1e-3) -> dict[str, Any]:
    """ATM skew |∂σ/∂k| at each expiry and its power-law fit ``c · T^{H − ½}``.

    ``implied_hurst`` is ½ plus the slope of log|skew| on log T, the H a rough
    model would need. It describes the skew and does not show that volatility is
    rough: mean reversion also makes the skew fade over quoted expiries. The
    bundled Bates chain has no rough volatility and still reads H ≈ 0.06.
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
    max_sd: float | None = 3.0,
    n_paths: int = 8_000,
    n_steps: int = 128,
    seed: int = 11,
    x0: tuple[float, float, float] = (0.1, 1.5, -0.8),
    maxiter: int = 25,
) -> RoughBergomi:
    """Fit (H, η, ρ) to the chain's out-of-the-money quotes up to ``max_texp``.

    Forward variance comes from the surface's variance-swap curve, so only the
    smile *shape* is fitted. Every trial reuses the same random numbers and is
    scored on log prices scaled to vol units, which keeps the objective smooth
    even where a far-wing price is too small to invert.

    Quotes more than ``max_sd`` ATM standard deviations from the forward are
    skipped and counted. Few simulated paths reach them, so fitting them makes
    the parameters depend on the seed; pass ``None`` to keep them anyway.

    The errors in ``meta`` are in implied vol and come from an independent
    simulation with four times the paths and twice the steps. ``meta["used"]``
    lists the fitted quotes, so another model can be scored on the same ones.
    """
    from argentum.calibration import levenberg_marquardt
    from argentum.models.vectorized import greeks_array, price_array

    window = (chain.texp <= max_texp + 1e-12) & chain.otm()
    keep = window
    if max_sd is not None:
        atm_sd = np.sqrt(np.maximum(surface.total_variance(0.0, chain.texp), 1e-12))
        keep = window & (np.abs(chain.log_moneyness) <= max_sd * atm_sd)
    if np.count_nonzero(keep) < 6:
        raise InputError("need at least six OTM quotes inside max_texp")
    spot, rate, div = chain.spot, chain.rate, chain.div
    exps = np.unique(chain.texp[keep])
    xi = forward_variance_from_surface(surface, float(exps.max()) * 1.05, spot=spot, rate=rate, div=div)
    quotes = []
    for te in exps:
        pick = keep & (chain.texp == te)
        k, iv = chain.strike[pick], chain.iv[pick]
        kind = np.where(k >= spot * math.exp((rate - div) * te), "call", "put")
        target = price_array(spot, k, rate, div, iv, te, kind)
        # d(ln price) / d(vol) = vega / price, so ln-price errors times this read as vol errors.
        to_vol = target / np.maximum(greeks_array(spot, k, rate, div, iv, te, kind)["vega"], 1e-300)
        quotes.append((k, iv, target, to_vol))

    def noise(steps: int, pairs: int, first_seed: int) -> list[_VolDraws]:
        return [_VolDraws(float(te), steps, pairs, first_seed + 7919 * i) for i, te in enumerate(exps)]

    draws = noise(n_steps, n_paths // 2, seed)

    def residual(x: np.ndarray) -> np.ndarray:
        model = RoughBergomi(float(x[0]), float(x[1]), float(x[2]), xi)
        out = []
        for drawn, (k, _, target, to_vol) in zip(draws, quotes):
            px, _se = _conditional_prices(model, drawn, spot, rate, div, k)
            out.append(to_vol * np.log(np.maximum(px / target, 1e-4)))
        return np.concatenate(out)

    # Parameter moves below 1e-4 are far inside the Monte Carlo noise.
    x = levenberg_marquardt(
        residual,
        np.array(x0, dtype=float),
        bounds=[(0.02, 0.5), (0.05, 6.0), (-0.99, 0.5)],
        maxiter=maxiter,
        ftol=1e-9,
        xtol=1e-4,
        strict=False,
    )
    fitted = RoughBergomi(float(x[0]), float(x[1]), float(x[2]), xi)
    smiles = [
        _conditional_smile(fitted, drawn, spot, rate, div, k)
        for drawn, (k, *_) in zip(noise(2 * n_steps, 2 * n_paths, seed + 104_729), quotes)
    ]
    err = np.concatenate([sm["implied_vol"] - iv for sm, (_, iv, *_) in zip(smiles, quotes)])
    noise_se = np.concatenate([sm["vol_std_error"] for sm in smiles])
    ok = np.isfinite(err)
    if not np.any(ok):
        raise InputError("the calibrated model could not be resolved at any quote; use more paths")
    return RoughBergomi(
        fitted.hurst,
        fitted.eta,
        fitted.rho,
        xi,
        meta={
            "rmse_vol": float(np.sqrt(np.mean(err[ok] ** 2))),
            "max_abs_vol_error": float(np.max(np.abs(err[ok]))),
            "mc_vol_se": float(np.median(noise_se[ok])),
            "n_quotes": int(np.count_nonzero(ok)),
            "n_unresolved": int(np.count_nonzero(~ok)),
            "n_skipped_far_wing": int(np.count_nonzero(window & ~keep)),
            "expiries": exps.tolist(),
            "max_texp": max_texp,
            "max_sd": max_sd,
            "used": np.flatnonzero(keep).tolist(),
        },
    )
