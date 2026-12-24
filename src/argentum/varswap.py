"""Model-free variance-swap strikes from a smile.

The fair strike of a variance swap is the price of a log contract, which a
static strip of out-of-the-money options replicates (Demeterfi, Derman,
Kamal & Zou 1999; Carr & Madan 1998)::

    σ²_var · T = 2 e^{rT} ( ∫₀^F P(K) / K² dK + ∫_F^∞ C(K) / K² dK )

:func:`variance_swap_strike` integrates that strip over a fitted surface on a
fine strike grid. :func:`vix_style_variance` applies the CBOE VIX formula to
the discrete quotes of one expiry — the same integral as a sum over listed
strikes, with the usual ``(F/K₀ − 1)²`` correction — so you can see how much
of the variance lives beyond the quoted strikes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from argentum.errors import InputError
from argentum.models.vectorized import price_array


def variance_swap_strike(
    surface: Any,
    texp: float,
    *,
    spot: float = 100.0,
    rate: float = 0.0,
    div: float = 0.0,
    n: int = 4001,
    width: float = 10.0,
) -> dict[str, float]:
    """Fair variance (annualised) of the surface at ``texp`` by the replication integral.

    The strike grid spans ``±width`` ATM total-vol units in log-moneyness, so
    the truncated tails are negligible for any reasonable smile. The result is
    independent of the spot level (the strip is homogeneous in S).
    """
    if not (math.isfinite(texp) and texp > 0.0):
        raise InputError("texp must be positive")
    if n < 101:
        raise InputError("n must be at least 101")
    fwd = spot * math.exp((rate - div) * texp)
    atm_sd = math.sqrt(float(surface.total_variance(0.0, texp)))
    k = np.linspace(-width * atm_sd, width * atm_sd, n)
    strikes = fwd * np.exp(k)
    vols = surface.implied_vol(k, texp)
    otm = price_array(spot, strikes, rate, div, vols, texp, np.where(k >= 0.0, "call", "put"))
    density = otm / strikes**2
    integral = float(0.5 * np.sum((density[1:] + density[:-1]) * np.diff(strikes)))  # np.trapezoid needs NumPy 2
    variance = 2.0 * math.exp(rate * texp) * integral / texp
    atm_vol = float(surface.implied_vol(0.0, texp))
    return {
        "texp": texp,
        "variance": variance,
        "vol": math.sqrt(variance),
        "atm_vol": atm_vol,
        "convexity": math.sqrt(variance) - atm_vol,  # skew/convexity premium over ATM
    }


def vix_style_variance(chain: Any, texp: float) -> dict[str, Any]:
    """CBOE-style discrete variance from the listed out-of-the-money quotes of one expiry.

    It converges to :func:`variance_swap_strike` as strikes get dense. On a
    coarse grid it reads *high*: the integrand ``Q(K)/K²`` peaks sharply at the
    forward, and a few wide strike intervals over-weight that peak (15 strikes
    4% apart at one month overstate the vol by about a point; 60 are within
    0.05). Missing wings pull the other way.
    """
    sel = np.isclose(chain.texp, texp)
    if np.count_nonzero(sel) < 3:
        raise InputError("need at least three quotes at this expiry")
    df = math.exp(-chain.rate * texp)
    fwd = float(chain.forward(texp))
    calls_eq = chain.call_equivalent()[sel]
    strikes = chain.strike[sel]
    uk, inv = np.unique(strikes, return_inverse=True)
    call = np.bincount(inv, weights=calls_eq) / np.bincount(inv)
    put = call - df * (fwd - uk)  # parity
    below = uk[uk <= fwd]
    if below.size == 0:
        raise InputError("no quoted strike at or below the forward")
    k0 = float(below.max())
    q = np.where(uk < k0, put, np.where(uk > k0, call, 0.5 * (put + call)))
    dk = np.empty_like(uk)
    if uk.size > 1:
        dk[1:-1] = 0.5 * (uk[2:] - uk[:-2])
        dk[0] = uk[1] - uk[0]
        dk[-1] = uk[-1] - uk[-2]
    variance = (2.0 / texp) * float(np.sum(dk / uk**2 * q)) / df - (fwd / k0 - 1.0) ** 2 / texp
    return {
        "texp": float(texp),
        "variance": variance,
        "vol": math.sqrt(max(variance, 0.0)),
        "n_strikes": int(uk.size),
        "strike_range": [float(uk[0]), float(uk[-1])],
        "k0": k0,
    }
