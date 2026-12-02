import math

import numpy as np
import pytest

from argentum import InputError
from argentum.chain import demo_chain
from argentum.engines.lsm import gbm_paths
from argentum.engines.paths import heston_paths, local_vol_paths, model_paths
from argentum.exotics import ExoticSpec, model_risk, payoff, price_on_paths
from argentum.models.barriers import barrier_price
from argentum.models.charfn import BatesCF, BlackScholesCF, HestonCF, cos_price
from argentum.models.ssvi import ESSVISurface, fit_essvi, fit_ssvi
from argentum.models.vectorized import greeks_array, implied_vol_array

CHAIN = demo_chain()
SSVI = fit_ssvi(CHAIN.log_moneyness, CHAIN.texp, CHAIN.iv)
ESSVI = fit_essvi(CHAIN.log_moneyness, CHAIN.texp, CHAIN.iv, start=SSVI)


# ---------------------------------------------------------------- eSSVI
def test_essvi_improves_on_ssvi_and_stays_arbitrage_free():
    assert ESSVI.meta["rmse_vol"] < 0.7 * SSVI.meta["rmse_vol"]
    cert = ESSVI.no_arbitrage()
    assert cert["calendar_condition"] and cert["butterfly_condition"] and cert["arbitrage_free"]
    psis, prs = np.asarray(ESSVI.psis), np.asarray(ESSVI.rhos) * np.asarray(ESSVI.psis)
    assert np.all(np.abs(np.diff(prs)) <= np.diff(psis) + 1e-12)  # Hendriks–Martini


def test_ssvi_written_as_essvi_has_the_same_slices():
    # Same smile at every expiry; between expiries the two interpolate differently
    # (SSVI through its power-law phi(theta), eSSVI linearly in psi), by design.
    th = np.asarray(SSVI.thetas)
    same = ESSVISurface(SSVI.expiries, SSVI.thetas, (SSVI.rho,) * th.size, tuple((th * SSVI.phi(th)).tolist()))
    ks = np.linspace(-0.6, 0.4, 9)
    for t in SSVI.expiries:
        np.testing.assert_allclose(same.total_variance(ks, t), SSVI.total_variance(ks, t), atol=1e-14)
    assert same.no_arbitrage()["arbitrage_free"]


def test_essvi_validation():
    with pytest.raises(InputError):
        ESSVISurface((0.5, 1.0), (0.02, 0.04), (-0.5,), (0.1, 0.2))
    with pytest.raises(InputError):
        ESSVISurface((0.5, 1.0), (0.02, 0.04), (-1.0, -0.5), (0.1, 0.2))
    with pytest.raises(InputError):
        ESSVI.implied_vol(0.0, 0.0)


# ---------------------------------------------------------------- paths
@pytest.mark.parametrize("surface", [SSVI, ESSVI], ids=["ssvi", "essvi"])
def test_local_vol_paths_reprice_the_surface(surface):
    texp = 1.0
    fwd = CHAIN.spot * math.exp((CHAIN.rate - CHAIN.div) * texp)
    ks = np.array([-0.3, -0.1, 0.0, 0.15])
    strikes = fwd * np.exp(ks)
    paths = local_vol_paths(surface, CHAIN.spot, CHAIN.rate, CHAIN.div, texp, n_paths=60_000, n_steps=120, seed=3)
    w = np.where(ks >= 0, 1.0, -1.0)
    pay = np.maximum(w * (paths[:, -1][:, None] - strikes), 0.0) * math.exp(-CHAIN.rate * texp)
    se = pay.std(0) / math.sqrt(len(paths))
    iv_mc = implied_vol_array(pay.mean(0), CHAIN.spot, strikes, CHAIN.rate, CHAIN.div, texp, w)
    iv_s = surface.implied_vol(ks, texp)
    vol_se = se / greeks_array(CHAIN.spot, strikes, CHAIN.rate, CHAIN.div, iv_s, texp, w)["vega"]
    assert np.all(np.abs(iv_mc - iv_s) < 4.0 * vol_se + 0.0015)


@pytest.mark.parametrize(
    "model",
    [HestonCF(1.5768, 0.0398, 0.5751, -0.5711, 0.0175), BatesCF(HestonCF(2.0, 0.04, 0.4, -0.6, 0.04), 0.3, -0.1, 0.15)],
    ids=["heston-feller-violated", "bates"],
)
def test_heston_and_bates_paths_match_cos(model):
    strikes = np.array([80.0, 100.0, 120.0])
    paths = heston_paths(model, 100.0, 0.02, 0.0, 1.0, n_paths=80_000, n_steps=100, seed=11)
    pay = np.maximum(paths[:, -1][:, None] - strikes, 0.0) * math.exp(-0.02)
    se = pay.std(0) / math.sqrt(len(paths))
    ref = cos_price(model, 100.0, strikes, 0.02, 0.0, 1.0, "call")
    assert np.all(np.abs(pay.mean(0) - ref) < 4.0 * se + 0.003 * ref)
    assert paths[:, -1].mean() == pytest.approx(100.0 * math.exp(0.02), rel=3e-3)


def test_model_paths_dispatch_and_grid_cap():
    for model in (BlackScholesCF(0.2), HestonCF(1.5, 0.04, 0.3, -0.5, 0.04), ESSVI):
        p = model_paths(model, 100.0, 0.01, 0.0, 0.5, n_paths=200, n_steps=10)
        assert p.shape == (200, 11) and np.all(p[:, 0] == 100.0) and np.all(p > 0.0)
    with pytest.raises(InputError):
        model_paths(object(), 100.0, 0.0, 0.0, 1.0)
    with pytest.raises(InputError):
        model_paths(BlackScholesCF(0.2), 100.0, 0.0, 0.0, 1.0, n_paths=10_000_000, n_steps=10)


# ---------------------------------------------------------------- payoffs
def test_discrete_barrier_matches_the_corrected_analytic_price():
    spec = ExoticSpec("up_and_out_call", texp=1.0, strike=100.0, barrier=130.0)
    paths = gbm_paths(100.0, 0.03, 0.01, 0.2, 1.0, 120_000, 252, np.random.default_rng(5))
    px, se = price_on_paths(spec, paths, 0.03)
    ref = barrier_price(100, 100, 130, 0.03, 0.01, 0.2, 1.0, "call", knock="out", barrier_type="up", discrete_steps=252)
    assert abs(px - ref) < 4.0 * se + 0.005 * ref


def test_uncapped_cliquet_is_model_independent():
    # E[S_i/S_{i-1} - 1] = e^{(r-q)Δ} - 1 under ANY model: a martingale check on every simulator.
    spec = ExoticSpec("cliquet", texp=1.0, periods=4, local_cap=50.0, local_floor=-50.0, global_floor=-50.0)
    exact = 100.0 * math.exp(-CHAIN.rate) * 4 * (math.exp((CHAIN.rate - CHAIN.div) / 4) - 1.0)
    for model in (BlackScholesCF(0.2), ESSVI, HestonCF(2.0, 0.04, 0.5, -0.7, 0.04)):
        paths = model_paths(model, CHAIN.spot, CHAIN.rate, CHAIN.div, 1.0, n_paths=60_000, n_steps=100, seed=9)
        px, se = price_on_paths(spec, paths, CHAIN.rate)
        assert abs(px - exact) < 4.0 * se + 0.01


def test_payoff_shapes_and_simple_identities():
    paths = np.array([[100.0, 110.0, 120.0], [100.0, 90.0, 80.0], [100.0, 140.0, 105.0]])
    assert payoff(ExoticSpec("up_and_out_call", 1.0, 100.0, barrier=130.0, rebate=1.0), paths).tolist() == [20.0, 0.0, 1.0]
    assert payoff(ExoticSpec("down_and_in_put", 1.0, 100.0, barrier=85.0), paths).tolist() == [0.0, 20.0, 0.0]
    assert payoff(ExoticSpec("asian_call", 1.0, 100.0), paths).tolist() == [15.0, 0.0, 22.5]
    assert payoff(ExoticSpec("lookback_call", 1.0), paths).tolist() == [20.0, 0.0, 5.0]
    assert payoff(ExoticSpec("digital_call", 1.0, 100.0, cash=2.0), paths).tolist() == [2.0, 0.0, 2.0]
    cliq = payoff(ExoticSpec("cliquet", 1.0, periods=2, local_cap=0.05, local_floor=-0.05, global_floor=0.0), paths)
    assert cliq.tolist() == pytest.approx([10.0, 0.0, 0.0])  # 5%+5%; floored; +5% then −5%
    with pytest.raises(InputError):
        payoff(ExoticSpec("cliquet", 1.0, periods=4), paths)


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "rainbow"},
        {"kind": "up_and_out_call"},
        {"kind": "asian_call", "texp": 0},
        {"kind": "cliquet", "periods": 0},
        {"kind": "cliquet", "local_cap": -0.1, "local_floor": 0.1},
        {"kind": "digital_call", "cash": -1},
        {"kind": "asian_call", "strike": "x"},
        {"kind": "cliquet", "periods": 2.5},
    ],
)
def test_spec_validation(bad):
    with pytest.raises(InputError):
        ExoticSpec.from_dict(bad)


# ---------------------------------------------------------------- model risk
def test_model_risk_models_agree_on_vanillas_and_split_on_the_barrier():
    out = model_risk(CHAIN, ExoticSpec("up_and_out_call", texp=1.0, strike=100.0, barrier=125.0), n_paths=20_000)
    rows = {r["model"]: r for r in out["rows"]}
    for r in rows.values():
        assert abs(r["vanilla"] - out["market_vanilla"]) < 4.0 * r["vanilla_std_error"] + 0.03 * out["market_vanilla"]
    # Negative skew: less upside vol than the strike vol, so fewer knock-outs.
    assert rows["black_scholes"]["price"] < rows["local_vol"]["price"] < rows["bates"]["price"] + 4 * rows["bates"]["std_error"]
    assert out["relative_spread"] > 0.2


def test_model_risk_digital_under_local_vol_matches_the_surface_slope():
    # Under local vol a digital call is −∂C/∂K of the fitted surface.
    spec = ExoticSpec("digital_call", texp=1.0, strike=100.0)
    out = model_risk(CHAIN, spec, models=("local_vol",), n_paths=60_000)
    from argentum.models.vectorized import price_array

    fwd = CHAIN.spot * math.exp((CHAIN.rate - CHAIN.div) * 1.0)
    h = 0.05

    def call(k):
        return price_array(CHAIN.spot, k, CHAIN.rate, CHAIN.div, ESSVI.implied_vol(math.log(k / fwd), 1.0), 1.0, "call")

    slope = -(call(100.0 + h) - call(100.0 - h)) / (2 * h)
    row = out["rows"][0]
    assert abs(row["price"] - slope) < 4.0 * row["std_error"] + 0.005


def test_model_risk_rejects_unknown_models():
    with pytest.raises(InputError):
        model_risk(CHAIN, ExoticSpec("asian_call", 1.0), models=("sabr",))
