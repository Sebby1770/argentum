import json

import pytest

from argentum import InputError
from argentum.studio import models_payload, risk_payload, vanilla_payload


def test_models_payload_returns_six_finite_smiles_with_skew():
    out = models_payload({})
    assert [m["name"] for m in out["models"]] == ["black_scholes", "merton", "variance_gamma", "nig", "heston", "bates"]
    json.dumps(out, allow_nan=False)
    bs = out["models"][0]["vols"]
    assert max(bs) - min(bs) < 1e-8  # Black–Scholes is flat
    heston = out["models"][4]["vols"]
    assert heston[0] > heston[10]  # negative rho skews the smile down to the right


def test_models_payload_filters_and_validates():
    out = models_payload({"models": "heston,bates", "texp": "1"})
    assert [m["name"] for m in out["models"]] == ["heston", "bates"]
    for bad in ({"texp": "0"}, {"models": "nope"}, {"heston_rho": "2"}, {"vg_nu": "nan"}):
        with pytest.raises(InputError):
            models_payload(bad)


def test_risk_payload_demo_and_posted_book():
    demo = risk_payload({})
    assert demo["underlyings"] == ["spot=100"] and demo["var"] > 0
    posted = risk_payload(
        {
            "positions": [
                {"spot": 50, "strike": 50, "vol": 0.3, "texp": 0.5, "quantity": -3, "underlying": "XYZ"},
            ],
            "alpha": "0.95",
            "horizon": "5",
            "n": "2000",
        }
    )
    assert posted["underlyings"] == ["XYZ"] and posted["alpha"] == 0.95 and posted["n_scenarios"] == 2000
    json.dumps(posted, allow_nan=False)
    with pytest.raises(InputError):
        risk_payload({"n": "10"})


def test_lab_payload_carries_an_lsm_mark_close_to_the_tree():
    out = vanilla_payload({"type": "put", "style": "american"})
    assert abs(out["lsm"] - out["tree"]) < 4 * out["lsm_error"] + 0.05
    assert out["american"] < out["tree"] + 2e-3  # BS2002 is a lower bound now


def test_risk_payload_caps_scenarios_times_positions():
    rows = [{"spot": 100, "strike": 100 + i % 7, "vol": 0.2, "texp": 1} for i in range(50)]
    with pytest.raises(InputError, match="exceeds the Studio limit"):
        risk_payload({"positions": rows, "n": "100000"})


def test_chain_payload_demo_fits_and_is_valid_json():
    from argentum.studio import chain_payload

    out = chain_payload({"models": ["heston", "bates"]})
    json.dumps(out, allow_nan=False)
    assert out["n_quotes"] == 75 and out["arbitrage"]["arbitrage_free"]
    assert out["ssvi"]["certificate"]["arbitrage_free"]
    assert [f["family"] for f in out["fits"]] == ["bates", "heston"]  # sorted by RMSE
    first = out["slices"][0]
    assert len(first["k"]) == len(first["ssvi_iv"]) == len(first["models"]["bates"])
    # Each slice is drawn over its own quoted range, not the whole chain's.
    assert min(first["k"]) > min(out["slices"][-1]["k"])


def test_chain_payload_validates_uploads():
    from argentum.studio import CHAIN_QUOTE_LIMIT, chain_payload

    with pytest.raises(InputError):
        chain_payload({"models": ["sabr"]})
    with pytest.raises(InputError):
        chain_payload({"rows": [{"texp": 1, "strike": 100, "iv": 0.2}] * (CHAIN_QUOTE_LIMIT + 1)})
    small = chain_payload(
        {
            "rows": [{"texp": 0.5, "strike": k, "type": "call", "iv": 0.2 + 0.0005 * (100 - k)} for k in range(80, 125, 5)],
            "spot": "100",
            "models": "black_scholes",
        }
    )
    assert small["n_quotes"] == 9 and small["fits"][0]["family"] == "black_scholes"


def test_exotics_payload_and_essvi_on_the_chain_page():
    from argentum.studio import EXOTIC_PATH_LIMIT, chain_payload, exotics_payload

    out = exotics_payload({"kind": "up_and_out_call", "texp": "1", "barrier": "125", "n_paths": "5000"})
    json.dumps(out, allow_nan=False)
    assert [r["model"] for r in out["rows"]] == ["black_scholes", "local_vol", "slv", "heston", "bates"]
    assert out["spec"]["barrier"] == 125.0 and out["n_paths"] == 5000
    nested = exotics_payload({"spec": {"kind": "asian_call", "texp": 0.5}, "n_paths": 2000})
    assert nested["spec"]["kind"] == "asian_call"
    for bad in ({"kind": "rainbow"}, {"kind": "asian_call", "n_paths": str(EXOTIC_PATH_LIMIT + 1)}, {"kind": "up_and_out_call"}):
        with pytest.raises(InputError):
            exotics_payload(bad)
    chain = chain_payload({"models": "heston"})
    assert chain["essvi"]["rmse_vol"] < chain["ssvi"]["rmse_vol"]
    assert chain["essvi"]["certificate"]["arbitrage_free"] and "essvi_iv" in chain["slices"][0]


def test_chain_payload_rough_bergomi_and_roughness():
    from argentum.studio import chain_payload

    out = chain_payload({"models": ["rough_bergomi", "heston"]})
    json.dumps(out, allow_nan=False)
    assert [f["family"] for f in out["fits"]] == ["heston", "rough_bergomi"]  # not ranked: other quotes
    drawn = [v for v in out["slices"][0]["models"]["rough_bergomi"] if v is not None]
    assert drawn and min(drawn) > 0.05  # no collapse to zero in the wings
    rough = [f for f in out["fits"] if f["family"] == "rough_bergomi"][0]
    assert 0.0 < rough["params"]["H"] <= 0.5 and rough["rmse_vol"] < 0.01
    heston = out["fits"][0]
    assert rough["note"] and rough["n_quotes"] < heston["n_quotes"]
    same = {f["family"]: f["rmse_vol"] for f in rough["same_quotes"]}
    assert set(same) == {"heston"} and 0.0 < same["heston"] < heston["rmse_vol"]  # scored on the easier quotes too
    assert 0.0 < out["roughness"]["implied_hurst"] < 0.5
    assert "rough_bergomi" in out["slices"][0]["models"] and "rough_bergomi" not in out["slices"][-1]["models"]


def test_bermudan_payload():
    from argentum.studio import bermudan_payload

    out = bermudan_payload({})
    json.dumps(out, allow_nan=False)
    assert out["price"] > out["best_european"] > 0 and out["strike"] == out["atm"]
    assert out["sweep"]["price"] == sorted(out["sweep"]["price"])
    assert len(out["boundary"]) == len(out["europeans"]) == len(out["forwards"]) == 9
    receiver = bermudan_payload({"side": "receiver", "strike": "0.035", "mean_reversion": "0.05"})
    assert receiver["side"] == "receiver" and receiver["strike"] == 0.035
    for bad in ({"end": "60"}, {"end": "4.5"}, {"vol_slope_bp": "-50"}, {"mean_reversion": "2"}, {"first": "nan"}):
        with pytest.raises(InputError):
            bermudan_payload(bad)
