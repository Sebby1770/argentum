"""Path-dependent exotics and the model risk of pricing them.

Payoffs are evaluated on simulated spot paths ``(n_paths, n_steps + 1)`` with
discrete monitoring at every step after today. :func:`model_risk` prices one
exotic under several models that are *all calibrated to the same option
chain* — flat Black–Scholes at the strike's implied vol, Dupire local vol from
the fitted eSSVI surface, Heston and Bates — so they agree on vanillas but
not on the exotic. The spread between them is the model risk a desk carries.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from argentum.errors import InputError

KINDS = (
    "up_and_out_call",
    "down_and_in_put",
    "asian_call",
    "lookback_call",
    "cliquet",
    "digital_call",
)


@dataclass(frozen=True)
class ExoticSpec:
    """An exotic on one underlying. Prices are per unit; the cliquet pays ``spot × coupon``.

    - ``up_and_out_call``: (S_T − K)+ unless any monitored S ≥ ``barrier``; then ``rebate`` at expiry.
    - ``down_and_in_put``: (K − S_T)+ only if some monitored S ≤ ``barrier``.
    - ``asian_call``: (mean of monitored S − K)+, arithmetic.
    - ``lookback_call``: S_T − min S (floating strike, today included).
    - ``cliquet``: Σ clip(period return, ``local_floor``, ``local_cap``) over ``periods``,
      floored at ``global_floor`` — locally capped, globally floored.
    - ``digital_call``: pays ``cash`` if S_T > K.
    """

    kind: str
    texp: float
    strike: float = 100.0
    barrier: float | None = None
    rebate: float = 0.0
    periods: int = 12
    local_cap: float = 0.03
    local_floor: float = -0.03
    global_floor: float = 0.0
    cash: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise InputError(f"unknown exotic {self.kind!r}; choose from {', '.join(KINDS)}")
        if not (math.isfinite(self.texp) and 0.0 < self.texp <= 10.0):
            raise InputError("texp must be in (0, 10] years")
        if not (math.isfinite(self.strike) and self.strike > 0.0):
            raise InputError("strike must be positive")
        if self.kind in {"up_and_out_call", "down_and_in_put"}:
            if self.barrier is None or not (math.isfinite(self.barrier) and self.barrier > 0.0):
                raise InputError(f"{self.kind} needs a positive barrier")
        if self.kind == "cliquet":
            if not 1 <= self.periods <= 260:
                raise InputError("cliquet periods must be between 1 and 260")
            if not self.local_floor < self.local_cap:
                raise InputError("cliquet local_floor must be below local_cap")
        if self.rebate < 0.0 or self.cash < 0.0:
            raise InputError("rebate and cash must be non-negative")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExoticSpec:
        def num(key: str, default: float | None) -> float | None:
            raw = values.get(key, default)
            if raw is None or raw == "":
                return default
            try:
                return float(raw)
            except (TypeError, ValueError) as exc:
                raise InputError(f"{key} must be a number") from exc

        def req(key: str, default: float) -> float:
            value = num(key, default)
            return default if value is None else value

        periods = req("periods", 12)
        if periods != int(periods):
            raise InputError("periods must be a whole number")
        # No `value or default`: an explicit 0 must reach validation, not become the default.
        return cls(
            kind=str(values.get("kind", "up_and_out_call")),
            texp=req("texp", 1.0),
            strike=req("strike", 100.0),
            barrier=num("barrier", None),
            rebate=req("rebate", 0.0),
            periods=int(periods),
            local_cap=req("local_cap", 0.03),
            local_floor=req("local_floor", -0.03),
            global_floor=req("global_floor", 0.0),
            cash=req("cash", 1.0),
        )

    def steps_needed(self, per_year: int = 252) -> int:
        """Daily monitoring by default; a cliquet needs a whole number of steps per period."""
        n = max(10, int(round(per_year * self.texp)))
        if self.kind == "cliquet":
            n = max(self.periods, n - n % self.periods)
        return n


def payoff(spec: ExoticSpec, paths: np.ndarray) -> np.ndarray:
    """Undiscounted payoff per path at expiry."""
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise InputError("paths must be (n_paths, n_steps + 1) with at least one step")
    s_t = paths[:, -1]
    monitored = paths[:, 1:]
    k = spec.strike
    if spec.kind == "up_and_out_call":
        assert spec.barrier is not None
        alive = monitored.max(axis=1) < spec.barrier
        return np.where(alive, np.maximum(s_t - k, 0.0), spec.rebate)
    if spec.kind == "down_and_in_put":
        assert spec.barrier is not None
        hit = monitored.min(axis=1) <= spec.barrier
        return np.where(hit, np.maximum(k - s_t, 0.0), 0.0)
    if spec.kind == "asian_call":
        return np.maximum(monitored.mean(axis=1) - k, 0.0)
    if spec.kind == "lookback_call":
        return s_t - paths.min(axis=1)
    if spec.kind == "digital_call":
        return np.where(s_t > k, spec.cash, 0.0)
    # cliquet
    n_steps = paths.shape[1] - 1
    if n_steps % spec.periods:
        raise InputError("cliquet needs n_steps divisible by periods")
    fixings = paths[:, :: n_steps // spec.periods]
    rets = fixings[:, 1:] / fixings[:, :-1] - 1.0
    coupon = np.clip(rets, spec.local_floor, spec.local_cap).sum(axis=1)
    return paths[:, 0] * np.maximum(coupon, spec.global_floor)


def price_on_paths(
    spec: ExoticSpec, paths: np.ndarray, rate: float, *, antithetic: bool = False
) -> tuple[float, float]:
    """Discounted Monte Carlo price and its standard error.

    Set ``antithetic`` when the second half of ``paths`` mirrors the first, as
    :func:`~argentum.engines.paths.gbm_paths` and
    :func:`~argentum.engines.paths.local_vol_paths` do by default.
    """
    from argentum.engines.montecarlo import mean_and_error

    return mean_and_error(math.exp(-rate * spec.texp) * payoff(spec, paths), antithetic=antithetic)


MODEL_LABELS = {
    "black_scholes": "Black–Scholes (strike vol)",
    "local_vol": "Local vol (eSSVI)",
    "heston": "Heston",
    "bates": "Bates",
    "slv": "SLV",
}


def model_risk(
    chain: Any,
    spec: ExoticSpec,
    *,
    models: tuple[str, ...] = ("black_scholes", "local_vol", "slv", "heston", "bates"),
    n_paths: int = 20_000,
    n_steps: int | None = None,
    seed: int = 7,
    mixing: float = 0.5,
) -> dict[str, Any]:
    """Price ``spec`` under each model, every model calibrated to ``chain``.

    ``slv`` is stochastic local vol on the calibrated Heston dynamics with vol
    of variance scaled by ``mixing`` and leverage fitted to the eSSVI surface
    (0 = local vol, 1 = full stochastic vol), so it too reprices the smile.

    Each row also reprices the European vanilla with the exotic's strike and
    expiry on the same paths, beside the market (surface) value — the models
    agree there by construction, which is what makes their disagreement on
    the exotic informative.
    """
    from argentum.calibration.cos import calibrate_model
    from argentum.engines.montecarlo import mean_and_error
    from argentum.engines.paths import model_paths
    from argentum.engines.slv import calibrate_slv, slv_paths
    from argentum.models.charfn import BlackScholesCF, HestonCF
    from argentum.models.ssvi import fit_essvi
    from argentum.models.vectorized import price_array

    unknown = [m for m in models if m not in MODEL_LABELS]
    if unknown or not models:
        raise InputError(f"models must be drawn from {sorted(MODEL_LABELS)}")
    steps = n_steps if n_steps is not None else spec.steps_needed()
    surface = fit_essvi(chain.log_moneyness, chain.texp, chain.iv)
    fwd = chain.spot * math.exp((chain.rate - chain.div) * spec.texp)
    k_log = math.log(spec.strike / fwd)
    strike_vol = float(surface.implied_vol(k_log, spec.texp))
    vanilla_kind = "put" if spec.kind == "down_and_in_put" else "call"
    omega = -1.0 if vanilla_kind == "put" else 1.0
    market_vanilla = float(price_array(chain.spot, spec.strike, chain.rate, chain.div, strike_vol, spec.texp, vanilla_kind))
    if not 0.0 <= mixing <= 1.0:
        raise InputError("mixing must be in [0, 1]")
    heston_fit = calibrate_model(chain, "heston") if {"heston", "slv"} & set(models) else None
    rows = []
    for name in models:
        calib: dict[str, Any] = {}
        label = MODEL_LABELS[name]
        if name == "black_scholes":
            model: Any = BlackScholesCF(strike_vol)
            calib = {"vol": strike_vol}
        elif name == "local_vol":
            model = surface
            calib = {"rmse_vol": surface.meta["rmse_vol"]}
        elif name == "slv":
            assert heston_fit is not None and isinstance(heston_fit.model, HestonCF)
            slv = calibrate_slv(
                surface, heston_fit.model, chain.spot, chain.rate, chain.div, spec.texp,
                mixing=mixing, n_particles=max(n_paths, 10_000), n_steps=steps, seed=seed + 1,
            )
            model = slv
            label = f"SLV (η = {mixing:.2f})"
            calib = {"mixing": mixing, "rmse_vol": surface.meta["rmse_vol"]}
        else:
            fit = heston_fit if name == "heston" and heston_fit is not None else calibrate_model(chain, name)
            model = fit.model
            calib = {"rmse_vol": fit.rmse_vol, **fit.params}
        if name == "slv":
            paths = slv_paths(model, chain.spot, chain.rate, chain.div, n_paths=n_paths, n_steps=steps, seed=seed)
        else:
            paths = model_paths(model, chain.spot, chain.rate, chain.div, spec.texp, n_paths=n_paths, n_steps=steps, seed=seed)
        # GBM and local-vol paths come in mirrored halves; the variance schemes draw independently.
        paired = name in ("black_scholes", "local_vol")
        px, se = price_on_paths(spec, paths, chain.rate, antithetic=paired)
        van = math.exp(-chain.rate * spec.texp) * np.maximum(omega * (paths[:, -1] - spec.strike), 0.0)
        van_px, van_se = mean_and_error(van, antithetic=paired)
        rows.append(
            {
                "model": name,
                "label": label,
                "price": px,
                "std_error": se,
                "vanilla": van_px,
                "vanilla_std_error": van_se,
                "calibration": calib,
            }
        )
    prices = np.array([r["price"] for r in rows])
    return {
        "spec": asdict(spec),
        "n_paths": n_paths,
        "n_steps": steps,
        "seed": seed,
        "mixing": mixing,
        "strike_vol": strike_vol,
        "market_vanilla": market_vanilla,
        "vanilla_kind": vanilla_kind,
        "rows": rows,
        "spread": float(prices.max() - prices.min()),
        "relative_spread": float((prices.max() - prices.min()) / max(abs(float(np.median(prices))), 1e-12)),
    }
