import math

import numpy as np
import pytest

from argentum import InputError, price
from argentum.chain import chain_from_rows, demo_chain
from argentum.engines.montecarlo import mean_and_error
from argentum.models.charfn import HestonCF, model_smile
from argentum.models.rough import (
    RoughBergomi,
    _volterra_increments,
    atm_skew_term_structure,
    calibrate_rbergomi,
    forward_variance_from_surface,
    rbergomi_paths,
    rbergomi_smile,
)
from argentum.models.ssvi import fit_essvi
from argentum.varswap import variance_swap_strike

TRUE = RoughBergomi(hurst=0.1, eta=1.8, rho=-0.85, xi0=0.04)


@pytest.mark.parametrize("hurst", [0.07, 0.25])
def test_hybrid_scheme_matches_the_volterra_moments(hurst):
    w_hat, dw = _volterra_increments(hurst, 0.01, 100, 60_000, np.random.default_rng(1))
    assert w_hat[:, -1].var() == pytest.approx(1.0, rel=0.03)  # Var Ŵ_1 = 1
    assert w_hat[:, 24].var() == pytest.approx(0.25 ** (2 * hurst), rel=0.03)
    exact_corr = math.sqrt(2 * hurst) / (hurst + 0.5)
    assert np.corrcoef(w_hat[:, -1], dw.sum(1))[0, 1] == pytest.approx(exact_corr, abs=0.015)


def test_half_hurst_is_brownian_and_zero_eta_is_black_scholes():
    w_hat, dw = _volterra_increments(0.5, 0.01, 50, 1_000, np.random.default_rng(2))
    np.testing.assert_allclose(w_hat, np.cumsum(dw, axis=1), atol=1e-12)
    paths = rbergomi_paths(RoughBergomi(0.1, 0.0, -0.9, 0.04), 100, 0.02, 0.0, 1.0, n_paths=80_000, n_steps=50, seed=4)
    pay = np.maximum(paths[:, -1] - 100, 0) * math.exp(-0.02)
    assert abs(pay.mean() - price(100, 100, 0.02, 0.0, 0.2, 1.0)) < 4 * pay.std() / math.sqrt(pay.size)


def test_spot_is_a_martingale_and_variance_matches_xi0():
    paths, var = rbergomi_paths(TRUE, 100, 0.01, 0.0, 1.0, n_paths=60_000, n_steps=100, seed=3, return_variance=True)
    s_t = paths[:, -1]
    assert abs(s_t.mean() - 100 * math.exp(0.01)) < 4 * s_t.std() / math.sqrt(s_t.size)
    assert var[:, -1].mean() == pytest.approx(0.04, rel=0.05)


def test_atm_skew_explodes_like_a_power_law_at_short_expiries():
    exps = np.array([0.02, 0.04, 0.08])
    strikes = [100 * np.exp(np.array([-0.03, 0.0, 0.03]) * math.sqrt(t)) for t in exps]
    sm = rbergomi_smile(TRUE, 100, 0, 0, exps, strikes, n_paths=40_000, n_steps=256, seed=5)
    skew = [abs((s["implied_vol"][2] - s["implied_vol"][0]) / math.log(s["strike"][2] / s["strike"][0])) for s in sm]
    slope = np.polyfit(np.log([s["texp"] for s in sm]), np.log(skew), 1)[0]
    assert slope + 0.5 == pytest.approx(0.1, abs=0.08)  # implied H ≈ true H


def test_calibration_recovers_the_hurst_exponent_of_a_rough_chain():
    rows = []
    for t in (0.05, 0.15, 0.4):
        ks = 100 * np.exp(np.linspace(-1.5, 1.0, 9) * 0.2 * math.sqrt(t))
        sm = rbergomi_smile(TRUE, 100, 0.0, 0.0, [t], [ks], n_paths=20_000, n_steps=512, seed=77)[0]
        for k, v in zip(sm["strike"], sm["implied_vol"]):
            rows.append({"texp": sm["texp"], "strike": float(k), "type": "call" if k >= 100 else "put", "iv": float(v)})
    chain = chain_from_rows(rows, spot=100.0)
    surface = fit_essvi(chain.log_moneyness, chain.texp, chain.iv)
    fit = calibrate_rbergomi(chain, surface, max_texp=0.5)
    assert fit.hurst == pytest.approx(0.1, abs=0.04)
    assert fit.rho == pytest.approx(-0.85, abs=0.08)
    assert fit.meta["rmse_vol"] < 0.004


def test_demo_chain_fit_and_surface_roughness():
    chain = demo_chain()
    surface = fit_essvi(chain.log_moneyness, chain.texp, chain.iv)
    fit = calibrate_rbergomi(chain, surface, max_texp=0.6)
    assert 0.02 < fit.hurst < 0.3 and fit.meta["rmse_vol"] < 0.01
    assert fit.meta["n_skipped_far_wing"] > 0 and fit.meta["n_unresolved"] == 0
    assert len(fit.meta["used"]) == fit.meta["n_quotes"] and np.all(chain.texp[fit.meta["used"]] <= 0.6)
    rough = atm_skew_term_structure(surface, chain.expiries[chain.expiries <= 0.5])
    # A Bates chain has no rough volatility, yet its skew fades like a small-H power law.
    assert rough["power_law_exponent"] < 0.0 and rough["implied_hurst"] == pytest.approx(0.058, abs=0.01)


def test_forward_variance_integrates_to_the_variance_swap_curve():
    surface = fit_essvi(demo_chain().log_moneyness, demo_chain().texp, demo_chain().iv)
    xi = forward_variance_from_surface(surface, 1.0, n=40)
    grid = np.linspace(0.0, 1.0, 4001)
    values = xi(grid)
    integrated = np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(grid))
    assert integrated == pytest.approx(variance_swap_strike(surface, 1.0)["variance"], rel=0.02)


def test_validation():
    for bad in ({"hurst": 0.7}, {"hurst": 0.0}, {"eta": -1.0}, {"rho": 1.0}, {"xi0": -0.1}):
        with pytest.raises(InputError):
            RoughBergomi(**{"hurst": 0.1, "eta": 1.0, "rho": -0.5, "xi0": 0.04, **bad})
    with pytest.raises(InputError):
        rbergomi_smile(TRUE, 100, 0, 0, [0.0], [np.array([100.0])])


def test_unresolved_far_strikes_get_nan_not_a_zero_vol():
    sm = rbergomi_smile(TRUE, 100, 0, 0, [0.08], [np.array([40.0, 100.0, 200.0])], n_paths=4_000, seed=1)[0]
    assert np.isnan(sm["implied_vol"][[0, 2]]).all() and sm["implied_vol"][1] > 0.1


def test_smile_without_vol_of_vol_is_flat_black_scholes():
    ks = np.array([70.0, 90.0, 100.0, 115.0, 140.0])
    sm = rbergomi_smile(RoughBergomi(0.1, 0.0, -0.7, 0.04), 100, 0.03, 0.01, [0.5], [ks], n_paths=20_000, seed=2)[0]
    assert np.all(np.abs(sm["implied_vol"] - 0.2) < 4 * sm["vol_std_error"] + 1e-9)
    assert np.all(sm["vol_std_error"] < 2e-3)


def test_conditional_smile_agrees_with_plain_simulation_on_the_same_grid():
    ks, t = np.array([85.0, 95.0, 100.0, 105.0, 112.0]), 0.25
    sm = rbergomi_smile(TRUE, 100, 0.02, 0.0, [t], [ks], n_paths=40_000, n_steps=64, seed=8)[0]
    s_t = rbergomi_paths(TRUE, 100, 0.02, 0.0, t, n_paths=120_000, n_steps=64, seed=9)[:, -1]
    fwd = 100 * math.exp(0.02 * t)
    for i, k in enumerate(ks):
        plain, se = mean_and_error(math.exp(-0.02 * t) * np.maximum((s_t - k) * (1 if k >= fwd else -1), 0), antithetic=True)
        assert abs(plain - sm["price"][i]) < 4 * math.hypot(se, sm["std_error"][i])
        assert sm["std_error"][i] * math.sqrt(40_000) < se * math.sqrt(120_000)  # less noise per path


def test_one_month_smile_is_converged_in_the_time_step():
    # A shared 120-steps-a-year grid gave one month only 10 steps and bent the call wing by a vol point.
    t = 1 / 12
    ks = 100 * np.exp(np.array([-2.0, -1.0, 0.0, 1.0]) * 0.2 * math.sqrt(t))
    fine = rbergomi_smile(TRUE, 100, 0, 0, [t], [ks], n_paths=18_000, n_steps=1_024, seed=21)[0]
    default = rbergomi_smile(TRUE, 100, 0, 0, [t], [ks], n_paths=40_000, seed=22)[0]
    coarse = rbergomi_smile(TRUE, 100, 0, 0, [t], [ks], n_paths=40_000, n_steps=10, seed=23)[0]
    noise = 4 * np.hypot(fine["vol_std_error"], default["vol_std_error"])
    assert np.all(np.abs(default["implied_vol"] - fine["implied_vol"]) < 0.0015 + noise)
    assert np.max(np.abs(coarse["implied_vol"] - fine["implied_vol"])) > 0.005


def test_reported_vol_error_matches_the_scatter_across_seeds():
    ks = np.array([90.0, 100.0, 108.0])
    runs = [rbergomi_smile(TRUE, 100, 0, 0, [0.25], [ks], n_paths=1_000, n_steps=64, seed=s)[0] for s in range(80)]
    scatter = np.std([r["implied_vol"] for r in runs], axis=0, ddof=1)
    reported = np.mean([r["vol_std_error"] for r in runs], axis=0)
    assert np.all((reported / scatter > 0.75) & (reported / scatter < 1.35))


def test_heston_skew_levels_off_where_the_rough_skew_keeps_growing():
    heston, exps, skew = HestonCF(2.0, 0.04, 0.6, -0.7, 0.04), np.array([0.01, 0.02, 0.04]), []
    for t in exps:
        h = 0.01 * math.sqrt(t)
        low, high = model_smile(heston, 100, 100 * np.exp(np.array([-h, h])), 0, 0, float(t), n_terms=2048)["implied_vol"]
        skew.append(abs(high - low) / (2 * h))
    assert np.polyfit(np.log(exps), np.log(skew), 1)[0] == pytest.approx(0.0, abs=0.06)  # rough: H - 1/2 = -0.4
