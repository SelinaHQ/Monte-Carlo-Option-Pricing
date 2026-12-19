"""Fast checks for the pricing module. Large experiments stay in the notebook."""

import numpy as np
import pytest

import mc_pricing as mc

PARAMS = (100., 100., 1., .05, .2)
PRICERS = (mc.monte_carlo_price, mc.antithetic_mc_price, mc.control_variate_mc_price)


def test_black_scholes():
    call = mc.black_scholes(*PARAMS)
    put = mc.black_scholes(*PARAMS, option_type="put")
    assert call == pytest.approx(10.45058357, abs=1e-8)
    assert call - put == pytest.approx(100 - 100 * np.exp(-.05), abs=1e-11)
    assert mc.geometric_asian_call(*PARAMS, 1) == pytest.approx(call, abs=1e-11)


@pytest.mark.parametrize("pricer", PRICERS)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_price_and_reproducibility(pricer, kind):
    result = pricer(*PARAMS, 20_000, kind, seed=42)
    expected = mc.black_scholes(*PARAMS, kind)
    assert result["Payoff Evaluations"] == 20_000
    assert 0 < result["Standard Error"] < .2
    assert abs(result["Price"] - expected) <= 4 * result["Standard Error"]
    repeat = pricer(*PARAMS, 20_000, kind, seed=42)
    for key in ("Price", "Standard Error"):
        assert result[key] == repeat[key]


def test_antithetic_pairing():
    # A pair contributes one independent observation to the standard error.
    z = np.random.default_rng(42).standard_normal(500)
    st = 100 * np.exp(.03 + .2 * np.array([z, -z]))
    pairs = np.exp(-.05) * np.maximum(st - 100, 0).mean(axis=0)
    result = mc.antithetic_mc_price(*PARAMS, 1000, seed=42)
    assert result["Price"] == pytest.approx(pairs.mean())
    assert result["Standard Error"] == pytest.approx(pairs.std(ddof=1) / np.sqrt(500))


def test_greeks():
    result = mc.monte_carlo_greeks(*PARAMS, 30_000, h=2, seed=42)
    target = mc.analytical_finite_difference(*PARAMS, h=2)
    for key in ("Delta", "Gamma"):
        assert abs(result[key] - target[key]) <= 4 * result[key + " SE"]


def test_asian():
    paths = mc.simulate_stock_paths(100, 1, .05, .2, 100, 12, np.random.default_rng(42))
    assert paths.shape == (100, 12)
    assert (paths > 0).all()
    result = mc.asian_mc_price(*PARAMS, 1000, 1, use_control=True)
    assert result["Price"] == pytest.approx(mc.black_scholes(*PARAMS), abs=1e-10)
    assert result["Main Sample"] + result["Pilot Sample"] == 1000


@pytest.mark.parametrize("pricer", PRICERS)
@pytest.mark.parametrize("n", [-1, 0, 1, True, 10.5])
def test_invalid_budget(pricer, n):
    with pytest.raises(ValueError):
        pricer(*PARAMS, n)


@pytest.mark.parametrize("pricer", PRICERS)
@pytest.mark.parametrize("index", [0, 1, 2, 4])
def test_negative_inputs(pricer, index):
    params = list(PARAMS)
    params[index] *= -1
    with pytest.raises(ValueError):
        pricer(*params, 1000)


def test_invalid_settings():
    with pytest.raises(ValueError):
        mc.antithetic_mc_price(*PARAMS, 101)
    with pytest.raises(ValueError):
        mc.monte_carlo_greeks(*PARAMS, 1000, h=0)
    with pytest.raises(ValueError):
        mc.asian_mc_price(*PARAMS, 1000, 0)
    with pytest.raises(ValueError):
        mc.control_variate_mc_price(*PARAMS, 1000, pilot_fraction=1)


@pytest.mark.parametrize("pricer", PRICERS)
def test_no_positive_payoffs(pricer):
    # The analytical price is positive even when this sample misses the tail.
    args = (100., 200., 1., .05, .2)
    assert mc.black_scholes(*args) > 0
    with np.errstate(divide="raise", invalid="raise"):
        result = pricer(*args, 1000, seed=42)
    assert result["Price"] == result["Standard Error"] == 0
    assert np.isnan(result["CI Lower"]) and np.isnan(result["CI Upper"])
    for key in ("Payoff Correlation", "Control Correlation"):
        if key in result:
            assert np.isnan(result[key])


@pytest.mark.parametrize("use_control", [False, True])
def test_constant_asian_payoffs(use_control):
    with np.errstate(divide="raise", invalid="raise"):
        result = mc.asian_mc_price(100, 200, 1, .05, .2, 1000, 12, use_control, seed=42)
    assert result["Variance"] == 0
    assert np.isnan(result["CI Lower"]) and np.isnan(result["CI Upper"])
    assert np.isnan(result["Correlation"])


@pytest.mark.parametrize("pricer", PRICERS)
def test_nonconstant_payoffs_keep_normal_interval(pricer):
    result = pricer(*PARAMS, 1000, seed=42)
    half_width = 1.95996398454 * result["Standard Error"]
    assert result["CI Lower"] == pytest.approx(result["Price"] - half_width)
    assert result["CI Upper"] == pytest.approx(result["Price"] + half_width)
