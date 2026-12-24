"""A Monte Carlo price is only as good as its error bar: check reported errors against real scatter."""

import math

import numpy as np
import pytest

from argentum import InputError
from argentum.chain import demo_chain
from argentum.engines.lsm import gbm_paths, lsm_american
from argentum.engines.montecarlo import gbm_european, mean_and_error
from argentum.engines.paths import local_vol_paths, model_paths
from argentum.exotics import ExoticSpec, model_risk, price_on_paths
from argentum.models.charfn import BlackScholesCF
from argentum.models.ssvi import fit_essvi

CHAIN = demo_chain()
SURFACE = fit_essvi(CHAIN.log_moneyness, CHAIN.texp, CHAIN.iv)


def _european(seed):
    r = gbm_european(100, 100, 0.03, 0.01, 0.2, 1.0, n_paths=1_000, sobol=False, seed=seed)
    return r.npv, r.std_error


def _american(seed):
    r = lsm_american(100, 100, 0.05, 0.0, 0.2, 1.0, n_paths=2_000, n_steps=10, seed=seed)
    return r.npv, r.std_error


def _exotic(spec):
    def run(seed):
        paths = gbm_paths(100, 0.03, 0.01, 0.2, 1.0, 2_000, 12, np.random.default_rng(seed))
        return price_on_paths(spec, paths, 0.03, antithetic=True)

    return run


def _local_vol_asian(seed):
    paths = local_vol_paths(SURFACE, 100, 0.03, 0.01, 1.0, n_paths=2_000, n_steps=12, seed=seed)
    return price_on_paths(ExoticSpec("asian_call", 1.0, 100), paths, 0.03, antithetic=True)


@pytest.mark.parametrize(
    "engine",
    [
        _european,
        _american,
        _exotic(ExoticSpec("asian_call", 1.0, 100)),
        _exotic(ExoticSpec("lookback_call", 1.0)),
        _exotic(ExoticSpec("cliquet", 1.0, periods=12)),
        _exotic(ExoticSpec("up_and_out_call", 1.0, 100, barrier=125)),
        _local_vol_asian,
    ],
    ids=["european", "american", "asian", "lookback", "cliquet", "barrier", "local-vol-asian"],
)
def test_reported_error_matches_the_scatter_across_seeds(engine):
    prices, errors = np.array([engine(seed) for seed in range(100)]).T
    assert 0.75 < errors.mean() / prices.std(ddof=1) < 1.3


def test_pairs_are_averaged_before_measuring_spread():
    z = np.random.default_rng(0).standard_normal(500)
    mean, se = mean_and_error(np.concatenate([z, -z]), antithetic=True)
    assert mean == pytest.approx(0.0, abs=1e-15) and se < 1e-15  # mirrored noise cancels exactly
    assert mean_and_error(z)[1] == pytest.approx(z.std(ddof=1) / math.sqrt(500))
    assert math.isnan(mean_and_error(np.array([1.0]))[1])
    with pytest.raises(InputError):
        mean_and_error(np.ones(3), antithetic=True)


def test_model_risk_pairs_only_the_mirrored_simulators():
    spec = ExoticSpec("asian_call", 1.0, 100)
    out = model_risk(CHAIN, spec, models=("black_scholes", "heston"), n_paths=4_000, n_steps=20, seed=5)
    flat, heston = out["rows"]
    paths = model_paths(BlackScholesCF(out["strike_vol"]), 100, CHAIN.rate, CHAIN.div, 1.0, n_paths=4_000, n_steps=20, seed=5)
    paired = price_on_paths(spec, paths, CHAIN.rate, antithetic=True)
    assert (flat["price"], flat["std_error"]) == pytest.approx(paired)
    assert paired[1] < 0.8 * price_on_paths(spec, paths, CHAIN.rate)[1]
    assert heston["std_error"] > flat["std_error"]
