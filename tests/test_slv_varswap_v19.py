import math

import numpy as np
import pytest

from argentum import InputError
from argentum.calibration.cos import calibrate_model
from argentum.chain import chain_from_rows, demo_chain
from argentum.engines.paths import local_vol_paths
from argentum.engines.slv import calibrate_slv, slv_paths
from argentum.exotics import ExoticSpec, model_risk, price_on_paths
from argentum.models.ssvi import fit_essvi
from argentum.models.vectorized import greeks_array, implied_vol_array
from argentum.varswap import variance_swap_strike, vix_style_variance

CHAIN = demo_chain()
SURFACE = fit_essvi(CHAIN.log_moneyness, CHAIN.texp, CHAIN.iv)
HESTON = calibrate_model(CHAIN, "heston").model
CLIQUET = ExoticSpec("cliquet", 1.0, periods=12)


class Flat:
    def __init__(self, vol):
        self.vol = vol

    def total_variance(self, k, t):
        return np.full(np.shape(k), self.vol**2 * t) if np.ndim(k) else self.vol**2 * t

    def implied_vol(self, k, t):
        return np.full(np.shape(k), self.vol) if np.ndim(k) else self.vol


# ---------------------------------------------------------------- SLV
@pytest.mark.parametrize("mixing", [0.0, 0.5, 1.0])
def test_slv_reprices_the_surface_at_every_mixing(mixing):
    texp = 1.0
    model = calibrate_slv(SURFACE, HESTON, CHAIN.spot, CHAIN.rate, CHAIN.div, texp, mixing=mixing, n_particles=30_000, n_steps=120)
    paths = slv_paths(model, CHAIN.spot, CHAIN.rate, CHAIN.div, n_paths=30_000, seed=7)
    fwd = CHAIN.spot * math.exp((CHAIN.rate - CHAIN.div) * texp)
    ks = np.array([-0.3, -0.1, 0.0, 0.15])
    strikes = fwd * np.exp(ks)
    w = np.where(ks >= 0, 1.0, -1.0)
    pay = np.maximum(w * (paths[:, -1][:, None] - strikes), 0.0) * math.exp(-CHAIN.rate * texp)
    iv_mc = implied_vol_array(pay.mean(0), CHAIN.spot, strikes, CHAIN.rate, CHAIN.div, texp, w)
    iv_s = SURFACE.implied_vol(ks, texp)
    vol_se = pay.std(0) / math.sqrt(len(paths)) / greeks_array(CHAIN.spot, strikes, CHAIN.rate, CHAIN.div, iv_s, texp, w)["vega"]
    assert np.all(np.abs(iv_mc - iv_s) < 4.0 * vol_se + 0.002)


def test_slv_interpolates_between_local_and_stochastic_vol():
    lv = price_on_paths(CLIQUET, local_vol_paths(SURFACE, CHAIN.spot, CHAIN.rate, CHAIN.div, 1.0, n_paths=30_000, n_steps=120, seed=7), CHAIN.rate)
    prices = []
    for mixing in (0.0, 0.5, 1.0):
        model = calibrate_slv(SURFACE, HESTON, CHAIN.spot, CHAIN.rate, CHAIN.div, 1.0, mixing=mixing, n_particles=30_000, n_steps=120)
        prices.append(price_on_paths(CLIQUET, slv_paths(model, CHAIN.spot, CHAIN.rate, CHAIN.div, n_paths=30_000, seed=7), CHAIN.rate))
    # mixing 0 is local vol; the cliquet's forward-skew value rises with vol of variance.
    assert abs(prices[0][0] - lv[0]) < 4.0 * math.hypot(prices[0][1], lv[1]) + 0.02
    assert prices[0][0] < prices[1][0] < prices[2][0]


def test_slv_validation_and_step_regridding():
    with pytest.raises(InputError):
        calibrate_slv(SURFACE, HESTON, 100.0, 0.0, 0.0, 1.0, mixing=1.5)
    with pytest.raises(InputError):
        calibrate_slv(SURFACE, HESTON, 100.0, 0.0, 0.0, 1.0, n_particles=1000, n_bins=40)
    model = calibrate_slv(SURFACE, HESTON, CHAIN.spot, CHAIN.rate, CHAIN.div, 0.5, n_particles=5_000, n_steps=50)
    coarse = slv_paths(model, CHAIN.spot, CHAIN.rate, CHAIN.div, n_paths=1_000, n_steps=10)
    assert coarse.shape == (1_000, 11) and np.all(coarse > 0.0)


def test_model_risk_includes_slv_between_local_and_stochastic_vol():
    out = model_risk(CHAIN, CLIQUET, n_paths=20_000, mixing=0.5)
    rows = {r["model"]: r for r in out["rows"]}
    assert rows["slv"]["label"] == "SLV (η = 0.50)" and out["mixing"] == 0.5
    assert rows["local_vol"]["price"] < rows["slv"]["price"] < rows["heston"]["price"]
    assert abs(rows["slv"]["vanilla"] - out["market_vanilla"]) < 4.0 * rows["slv"]["vanilla_std_error"] + 0.02 * out["market_vanilla"]
    with pytest.raises(InputError):
        model_risk(CHAIN, CLIQUET, models=("slv",), mixing=-0.1)


# ---------------------------------------------------------------- variance swaps
def test_variance_swap_strike_of_a_flat_smile_is_the_vol_squared():
    out = variance_swap_strike(Flat(0.25), 1.0)
    assert out["vol"] == pytest.approx(0.25, abs=1e-5) and abs(out["convexity"]) < 1e-5


def test_variance_swap_strike_matches_the_log_contract_on_local_vol_paths():
    texp = 1.0
    out = variance_swap_strike(SURFACE, texp, spot=CHAIN.spot, rate=CHAIN.rate, div=CHAIN.div)
    paths = local_vol_paths(SURFACE, CHAIN.spot, CHAIN.rate, CHAIN.div, texp, n_paths=60_000, n_steps=120, seed=4)
    fwd = CHAIN.spot * math.exp((CHAIN.rate - CHAIN.div) * texp)
    log_contract = -2.0 * np.log(paths[:, -1] / fwd) / texp
    se = log_contract.std() / math.sqrt(log_contract.size)
    assert abs(out["variance"] - log_contract.mean()) < 4.0 * se
    assert out["convexity"] > 0.0  # negative skew: variance strike above ATM vol


def test_vix_style_formula_converges_to_the_integral_as_strikes_densify():
    texp = 0.25
    exact = variance_swap_strike(SURFACE, texp, spot=CHAIN.spot, rate=CHAIN.rate, div=CHAIN.div)["vol"]
    fwd = float(CHAIN.forward(texp))
    errors = []
    for n in (15, 60, 400):
        ks = np.linspace(-0.6, 0.4, n)
        rows = [{"texp": texp, "strike": float(fwd * math.exp(k)), "type": "call" if k >= 0 else "put", "iv": float(SURFACE.implied_vol(k, texp))} for k in ks]
        chain = chain_from_rows(rows, spot=CHAIN.spot, rate=CHAIN.rate, div=CHAIN.div)
        errors.append(abs(vix_style_variance(chain, texp)["vol"] - exact))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 5e-4


def test_variance_validation():
    with pytest.raises(InputError):
        variance_swap_strike(SURFACE, 0.0)
    with pytest.raises(InputError):
        vix_style_variance(CHAIN, 3.0)
