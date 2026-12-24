import math

import numpy as np
import pytest

from argentum import InputError
from argentum.models.hull_white import HullWhite1F
from argentum.models.lgm import (
    LGM,
    _swap_terms,
    _swap_value,
    bermudan_swaption,
    calibrate_coterminal,
    calibrate_hull_white,
    european_normal_vol,
    european_swaption,
    forward_swap,
)

MODEL = LGM(0.05, 0.01)
DATES = [float(i) for i in range(1, 10)]


def df(t):
    return math.exp(-(0.03 + 0.01 * (1 - math.exp(-t / 5))) * t)


ATM10 = forward_swap(df, 1, 10)[0]
VOLS = [0.0100 - 0.0002 * i for i in range(9)]


@pytest.mark.parametrize("payer", [True, False])
@pytest.mark.parametrize("a", [0.0, 0.05])
def test_one_period_swaption_equals_the_zero_bond_option(payer, a):
    # A payer on one period is (1+K) puts on the bond, priced by a separate module.
    k = 0.035
    bond = HullWhite1F(a, 0.01).bond_option(2.0, 3.0, 1 / (1 + k), df(2.0), df(3.0), "put" if payer else "call")
    got = european_swaption(LGM(a, 0.01), df, 2.0, 3.0, k, payer=payer, freq=1)
    assert got == pytest.approx((1 + k) * bond, abs=1e-14)


@pytest.mark.parametrize("shift", [-0.015, 0.0, 0.015])
def test_jamshidian_matches_brute_force_integration_and_parity(shift):
    fwd, annuity = forward_swap(df, 5, 15)
    k = fwd + shift
    zeta = MODEL.zeta(5)
    z = np.linspace(-10, 10, 40_001) * math.sqrt(zeta)
    density = np.exp(-0.5 * z * z / zeta) / math.sqrt(2 * math.pi * zeta)
    times, weights = _swap_terms(df, 5, 15, k, 2)
    integrand = np.maximum(_swap_value(MODEL, times, weights, zeta, z), 0) * density
    brute = np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(z))
    payer = european_swaption(MODEL, df, 5, 15, k)
    assert payer == pytest.approx(brute, abs=1e-9)
    assert payer - european_swaption(MODEL, df, 5, 15, k, payer=False) == pytest.approx((fwd - k) * annuity, abs=1e-14)


def test_bermudan_with_one_date_is_european_and_the_grid_converges():
    fwd = forward_swap(df, 5, 15)[0]
    one = bermudan_swaption(MODEL, df, [5.0], 15, fwd)
    assert one["price"] == pytest.approx(european_swaption(MODEL, df, 5, 15, fwd), abs=1e-6)
    prices = [bermudan_swaption(MODEL, df, DATES, 10, ATM10, n_grid=n)["price"] for n in (401, 801, 1601)]
    assert max(prices) - min(prices) < 1e-6  # a hundredth of a basis point of notional


@pytest.mark.parametrize("payer", [True, False])
def test_bermudan_dominates_its_europeans_and_more_dates_are_worth_more(payer):
    full = bermudan_swaption(MODEL, df, DATES, 10, ATM10, payer=payer)
    half = bermudan_swaption(MODEL, df, DATES[::2], 10, ATM10, payer=payer)
    assert full["price"] > half["price"] > half["best_european"] > 0.0
    assert full["switch_value"] > 0.0
    rates = [b["critical_rate"] for b in full["boundary"]]
    assert rates[-1] == pytest.approx(ATM10, abs=1e-6)  # at the last date: exercise iff in the money
    drift = np.diff(rates)
    assert np.all(drift < 0) if payer else np.all(drift > 0)  # early exercise needs a deeper swap


def test_bermudan_agrees_with_longstaff_schwartz():
    zetas = [MODEL.zeta(t) for t in DATES]
    rng = np.random.default_rng(11)

    def simulate(n):
        g = rng.standard_normal((n // 2, 9))
        return np.cumsum(np.vstack([g, -g]) * np.sqrt(np.diff([0.0, *zetas])), axis=1)

    def exercise(z, j):
        times, weights = _swap_terms(df, DATES[j], 10, ATM10, 2)
        return np.maximum(_swap_value(MODEL, times, weights, zetas[j], z[:, j]), 0.0)

    fit = simulate(60_000)
    cash, rule = exercise(fit, 8), {}
    for j in range(7, -1, -1):
        now, x = exercise(fit, j), fit[:, j] / math.sqrt(zetas[j])
        rule[j] = np.polyfit(x[now > 0], cash[now > 0], 5)
        cash = np.where((now > 0) & (now > np.polyval(rule[j], x)), now, cash)
    test = simulate(200_000)
    cash = exercise(test, 8)
    for j in range(7, -1, -1):
        now = exercise(test, j)
        cash = np.where((now > 0) & (now > np.polyval(rule[j], test[:, j] / math.sqrt(zetas[j]))), now, cash)
    pairs = 0.5 * (cash[: len(cash) // 2] + cash[len(cash) // 2 :])
    se = pairs.std() / math.sqrt(pairs.size)
    grid = bermudan_swaption(MODEL, df, DATES, 10, ATM10)["price"]
    assert abs(pairs.mean() - grid) < 4 * se + 5e-5 and se < 1e-4


def test_hull_white_calibration_recovers_the_generating_model():
    true = LGM(0.06, 0.0095)
    quotes = [
        (e, n, european_normal_vol(true, df, e, e + n, forward_swap(df, e, e + n)[0])) for e in (1, 5, 10) for n in (2, 10)
    ]
    fit = calibrate_hull_white(df, quotes)
    assert fit["mean_reversion"] == pytest.approx(0.06, abs=1e-5)
    assert fit["sigma"] == pytest.approx(0.0095, rel=1e-5)
    assert fit["rmse_bp"] < 1e-4


def test_coterminal_calibration_is_exact_and_mean_reversion_adds_switch_value():
    switch = []
    for a in (0.0, 0.03, 0.10):
        model = calibrate_coterminal(df, DATES, 10, ATM10, VOLS, mean_reversion=a)
        for t, vol in zip(DATES, VOLS):
            assert european_normal_vol(model, df, t, 10, ATM10) == pytest.approx(vol, abs=1e-9)
        switch.append(bermudan_swaption(model, df, DATES, 10, ATM10)["switch_value"])
    assert switch[0] < switch[1] < switch[2]  # same Europeans, less correlated future rates


def test_validation():
    for bad in ({"sigma": -0.01}, {"sigma": None}, {"times": (1.0, 2.0), "zetas": (0.02, 0.01)}):
        with pytest.raises(InputError):
            LGM(0.03, **bad)
    with pytest.raises(InputError):
        bermudan_swaption(MODEL, df, [1.0, 10.0], 10, 0.03)
    with pytest.raises(InputError):
        forward_swap(df, 1.0, 1.3)
    with pytest.raises(InputError):  # collapsing vols need falling variance
        calibrate_coterminal(df, [1.0, 2.0], 10, ATM10, [0.012, 0.002])
