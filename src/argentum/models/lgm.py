"""Bermudan swaptions in the one-factor Hull–White model, in Hagan's LGM form.

The linear Gauss–Markov (LGM) parametrisation is Hull–White after a change of
numeraire. The state ``z`` is a driftless Gaussian with variance ``ζ(t)``, and
the numeraire-deflated discount bond is::

    P̃(t, T; z) = P(0, T) · exp(−H(T) z − ½ H(T)² ζ(t)),   H(t) = (1 − e^{−at}) / a

With constant Hull–White volatility ``ζ(t) = σ² (e^{2at} − 1) / (2a)``.

Because deflated prices are martingales in ``z`` and the transition density is
an exact Gaussian, rolling a Bermudan back from one exercise date to the next
is a single integral: there is no time-stepping error, only the resolution of
the state grid. Europeans have Jamshidian's closed form.

Two calibrations are provided. :func:`calibrate_hull_white` fits (a, σ) to a
swaption grid. :func:`calibrate_coterminal` keeps ``a`` and solves ``ζ`` at each
exercise date so that *every* co-terminal European reprices exactly — the usual
practice for Bermudans, since those Europeans are their natural hedges.

Swaps here are single-curve with regular periods measured in year fractions.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from argentum.errors import ConvergenceError, InputError
from argentum.math.solvers import brent
from argentum.math.special import norm_cdf
from argentum.models.black import bachelier_implied_vol, bachelier_price

Discount = Callable[[float], float]


@dataclass(frozen=True)
class LGM:
    """Mean reversion plus either a constant Hull–White ``sigma`` or a ``ζ`` term structure."""

    mean_reversion: float
    sigma: float | None = None
    times: tuple[float, ...] = ()
    zetas: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.mean_reversion) or abs(self.mean_reversion) > 2.0:
            raise InputError("mean reversion must be finite and within [-2, 2]")
        if self.sigma is not None:
            if not (math.isfinite(self.sigma) and self.sigma > 0.0):
                raise InputError("sigma must be positive")
            return
        t, z = np.asarray(self.times, dtype=float), np.asarray(self.zetas, dtype=float)
        if t.size == 0 or t.size != z.size:
            raise InputError("LGM needs sigma, or matching times and zetas")
        if np.any(t <= 0.0) or np.any(np.diff(t) <= 0.0) or np.any(z <= 0.0) or np.any(np.diff(z) < 0.0):
            raise InputError("LGM times must increase and zetas must be positive and non-decreasing")

    def h(self, t: Any) -> Any:
        a = self.mean_reversion
        tt = np.asarray(t, dtype=float)
        return tt if abs(a) < 1e-9 else -np.expm1(-a * tt) / a

    def zeta(self, t: float) -> float:
        if self.sigma is not None:
            a = self.mean_reversion
            grow = t if abs(a) < 1e-9 else math.expm1(2.0 * a * t) / (2.0 * a)
            return self.sigma**2 * grow
        xs, ys = (0.0, *self.times), (0.0, *self.zetas)
        if t > xs[-1]:
            return ys[-1] + (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) * (t - xs[-1])
        return float(np.interp(t, xs, ys))


def _legs(start: float, end: float, freq: int) -> tuple[np.ndarray, float]:
    n = round((end - start) * freq)
    if start < 0.0 or n < 1 or abs((end - start) * freq - n) > 1e-6:
        raise InputError("swap length must be a whole number of periods after a start >= 0")
    return start + np.arange(1, n + 1) / freq, 1.0 / freq


def forward_swap(df: Discount, start: float, end: float, *, freq: int = 2) -> tuple[float, float]:
    """``(par rate, annuity)`` of the forward swap from ``start`` to ``end`` (years)."""
    pay, tau = _legs(start, end, freq)
    annuity = tau * sum(df(float(t)) for t in pay)
    return (df(start) - df(float(pay[-1]))) / annuity, annuity


def _swap_terms(df: Discount, start: float, end: float, strike: float, freq: int) -> tuple[np.ndarray, np.ndarray]:
    """Payer swap as Σ cᵢ P(0, Tᵢ) bonds: returns (Tᵢ, cᵢ P(0, Tᵢ)), start bond first."""
    pay, tau = _legs(start, end, freq)
    coef = np.full(pay.size, -strike * tau)
    coef[-1] -= 1.0
    times = np.concatenate([[start], pay])
    return times, np.concatenate([[1.0], coef]) * np.array([df(float(t)) for t in times])


def _swap_value(model: LGM, times: np.ndarray, weights: np.ndarray, zeta: float, z: Any) -> np.ndarray:
    h = model.h(times)
    return np.exp(-np.multiply.outer(np.asarray(z, dtype=float), h) - 0.5 * h * h * zeta) @ weights


def _critical_state(model: LGM, times: np.ndarray, weights: np.ndarray, zeta: float) -> float:
    """The z at which the payer swap is worth zero (it increases through that point)."""

    def value(z: float) -> float:
        return float(_swap_value(model, times, weights, zeta, z))

    step = max(math.sqrt(zeta), 1e-6)
    lo, hi = -step, step
    for _ in range(80):
        if value(lo) < 0.0 < value(hi):
            return float(brent(value, lo, hi, tol=1e-15))
        lo, hi = (lo * 1.6 if value(lo) >= 0.0 else lo), (hi * 1.6 if value(hi) <= 0.0 else hi)
    raise ConvergenceError("no exercise boundary found for this strike")


def european_swaption(
    model: LGM, df: Discount, expiry: float, end: float, strike: float, *, payer: bool = True, freq: int = 2
) -> float:
    """European swaption by Jamshidian's decomposition (unit notional)."""
    if expiry <= 0.0:
        raise InputError("expiry must be positive")
    times, weights = _swap_terms(df, expiry, end, strike, freq)
    zeta = model.zeta(expiry)
    root = math.sqrt(zeta)
    if strike <= 0.0 and np.all(weights[1:-1] >= 0.0) and _always_positive(model, times, weights, zeta):
        return float(weights.sum()) if payer else 0.0
    d = (_critical_state(model, times, weights, zeta) + model.h(times) * zeta) / root
    omega = 1.0 if payer else -1.0
    return float(omega * np.sum(weights * norm_cdf(-omega * d)))


def _always_positive(model: LGM, times: np.ndarray, weights: np.ndarray, zeta: float) -> bool:
    z = np.linspace(-12.0, 12.0, 49) * math.sqrt(zeta)
    return bool(np.all(_swap_value(model, times, weights, zeta, z) > 0.0))


def european_normal_vol(model: LGM, df: Discount, expiry: float, end: float, strike: float, *, freq: int = 2) -> float:
    """Bachelier (normal) volatility implied by the model's European price."""
    fwd, annuity = forward_swap(df, expiry, end, freq=freq)
    payer = strike >= fwd
    px = european_swaption(model, df, expiry, end, strike, payer=payer, freq=freq)
    return float(bachelier_implied_vol(px, fwd, strike, expiry, annuity, "call" if payer else "put"))


def bermudan_swaption(
    model: LGM,
    df: Discount,
    exercise: Sequence[float],
    end: float,
    strike: float,
    *,
    payer: bool = True,
    freq: int = 2,
    n_grid: int = 801,
    width: float = 7.0,
) -> dict[str, Any]:
    """Bermudan option to enter the swap ending at ``end`` on any of the ``exercise`` dates.

    Returns the price, each co-terminal European, the switch value (Bermudan
    minus the best European) and the critical swap rate at every date.
    """
    dates = sorted(float(t) for t in exercise)
    if not dates or dates[0] <= 0.0 or dates[-1] >= end or len(set(dates)) != len(dates):
        raise InputError("exercise dates must be distinct, positive and before the swap's end")
    if n_grid < 101:
        raise InputError("n_grid must be at least 101")
    omega = 1.0 if payer else -1.0
    zetas = [model.zeta(t) for t in dates]
    unit = np.linspace(-width, width, n_grid)
    option: np.ndarray | None = None
    prev_z: np.ndarray | None = None
    boundary: list[dict[str, float | None]] = []
    for j in range(len(dates) - 1, -1, -1):
        z = unit * math.sqrt(zetas[j])
        times, weights = _swap_terms(df, dates[j], end, strike, freq)
        swap = omega * _swap_value(model, times, weights, zetas[j], z)
        hold = np.zeros(n_grid)
        if option is not None and prev_z is not None:
            hold = _roll_back(option, prev_z, z, zetas[j + 1] - zetas[j])
        gap = swap - hold
        crossing = np.flatnonzero((gap[:-1] <= 0.0) != (gap[1:] <= 0.0))
        rate: float | None = None
        if crossing.size:
            i = int(crossing[0])
            z_star = float(z[i] - gap[i] * (z[i + 1] - z[i]) / (gap[i + 1] - gap[i]))
            rate = _swap_rate_at(model, df, dates[j], end, zetas[j], z_star, freq)
        boundary.append({"exercise": dates[j], "critical_rate": rate})
        option, prev_z = np.maximum(swap, hold), z
    assert option is not None and prev_z is not None
    price = float(_roll_back(option, prev_z, np.zeros(1), zetas[0])[0])
    euros = [
        {"exercise": t, "price": european_swaption(model, df, t, end, strike, payer=payer, freq=freq)} for t in dates
    ]
    best = max(e["price"] for e in euros)
    return {
        "price": price,
        "europeans": euros,
        "best_european": best,
        "switch_value": price - best,
        "boundary": boundary[::-1],
    }


def _roll_back(values: np.ndarray, z_next: np.ndarray, z: np.ndarray, dzeta: float) -> np.ndarray:
    """E[values(z + N(0, Δζ))] by trapezoidal convolution with the exact transition density."""
    if dzeta <= 1e-16:
        return np.interp(z, z_next, values)
    step = z_next[1] - z_next[0]
    if math.sqrt(dzeta) < 1.5 * step:
        # Density narrower than the grid can resolve: integrate on Gauss–Hermite nodes instead.
        x, w = np.polynomial.hermite_e.hermegauss(32)
        nodes = z[:, None] + math.sqrt(dzeta) * x
        return np.interp(nodes, z_next, values) @ (w / w.sum())
    kernel = np.exp(-0.5 * (z_next[None, :] - z[:, None]) ** 2 / dzeta) * (step / math.sqrt(2.0 * math.pi * dzeta))
    kernel[:, 0] *= 0.5
    kernel[:, -1] *= 0.5
    return kernel @ values


def _swap_rate_at(model: LGM, df: Discount, t: float, end: float, zeta: float, z: float, freq: int) -> float:
    pay, tau = _legs(t, end, freq)
    ts = np.concatenate([[t], pay])
    h = model.h(ts)
    p = np.array([df(float(s)) for s in ts]) * np.exp(-h * z - 0.5 * h * h * zeta)
    return float((p[0] - p[-1]) / (tau * p[1:].sum()))


def calibrate_hull_white(
    df: Discount, quotes: Sequence[tuple[float, float, float]], *, freq: int = 2, x0: tuple[float, float] = (0.03, 0.008)
) -> dict[str, Any]:
    """Fit constant (a, σ) to ATM swaptions ``(expiry, tenor, normal vol)`` in vol space."""
    from argentum.calibration import levenberg_marquardt

    if len(quotes) < 2:
        raise InputError("need at least two swaption quotes")
    rows = [(float(e), float(e + n), float(v), forward_swap(df, e, e + n, freq=freq)[0]) for e, n, v in quotes]
    if any(v <= 0.0 for _, _, v, _ in rows):
        raise InputError("normal vols must be positive")

    def errors(x: np.ndarray) -> np.ndarray:  # in basis points of normal vol
        m = LGM(float(x[0]), float(x[1]) / 100.0)
        return np.array([1e4 * (european_normal_vol(m, df, e, end, k, freq=freq) - v) for e, end, v, k in rows])

    # σ is scaled by 100 so both parameters are O(1)-ish for the solver.
    x = levenberg_marquardt(
        errors, np.array([x0[0], 100.0 * x0[1]]), bounds=[(-0.1, 0.6), (0.01, 10.0)], maxiter=60, strict=False
    )
    err = errors(x)
    return {
        "model": LGM(float(x[0]), float(x[1]) / 100.0),
        "mean_reversion": float(x[0]),
        "sigma": float(x[1]) / 100.0,
        "rmse_bp": float(np.sqrt(np.mean(err**2))),
        "errors_bp": err.tolist(),
    }


def calibrate_coterminal(
    df: Discount,
    exercise: Sequence[float],
    end: float,
    strike: float,
    normal_vols: Sequence[float],
    *,
    mean_reversion: float = 0.03,
    freq: int = 2,
) -> LGM:
    """Solve ζ at each exercise date so every co-terminal European reprices exactly."""
    dates = [float(t) for t in exercise]
    if len(dates) != len(normal_vols) or not dates or any(b <= a for a, b in zip(dates, dates[1:])):
        raise InputError("need one normal vol per strictly increasing exercise date")
    zetas: list[float] = []
    for t, vol in zip(dates, normal_vols):
        if not (math.isfinite(vol) and vol > 0.0):
            raise InputError("normal vols must be positive")
        fwd, annuity = forward_swap(df, t, end, freq=freq)
        payer = strike >= fwd
        target = float(bachelier_price(fwd, strike, vol, t, annuity, "call" if payer else "put"))

        def miss(log_zeta: float, t: float = t, payer: bool = payer, target: float = target) -> float:
            m = LGM(mean_reversion, times=(t,), zetas=(math.exp(log_zeta),))
            return european_swaption(m, df, t, end, strike, payer=payer, freq=freq) - target

        # Seed from the Gaussian approximation: normal vol of S ≈ |dS/dz| √(ζ/t).
        unit = LGM(mean_reversion, times=(t,), zetas=(1e-12,))
        dz = 1e-4
        slope = (
            _swap_rate_at(unit, df, t, end, 0.0, dz, freq) - _swap_rate_at(unit, df, t, end, 0.0, -dz, freq)
        ) / (2.0 * dz)
        guess = math.log(vol * vol * t / (slope * slope))
        lo, hi = guess - 0.5, guess + 0.5
        for _ in range(8):  # widen only if the approximation was poor
            if miss(lo) < 0.0 < miss(hi):
                break
            lo, hi = lo - 0.5, hi + 0.5
        else:
            raise ConvergenceError(f"no variance reprices the {t:g}y co-terminal swaption")
        zeta = math.exp(brent(miss, lo, hi, tol=1e-13))
        if zetas and zeta < zetas[-1]:
            raise InputError(f"co-terminal vols imply falling variance at {t:g}y: not attainable in one factor")
        zetas.append(zeta)
    return LGM(mean_reversion, times=tuple(dates), zetas=tuple(zetas))
