import numpy as np
import pytest

from backtester.costs import CostModel, CRORE

M = CostModel()


def total(f):
    return sum(f.values())


def test_buy_one_lakh_matches_hand_calculation():
    # Rs 1,00,000 delivery buy: STT 100, NSE 3.07, SEBI 0.10, stamp 15, IPFT 0.0001, GST 18% of (3.07+0.10)
    f = M.fees(np.array([1e5]), np.array([0.0]))
    assert f["stt"] == pytest.approx(100.0)
    assert f["exchange"] == pytest.approx(3.07)
    assert f["sebi"] == pytest.approx(0.10)
    assert f["stamp"] == pytest.approx(15.0)
    assert f["ipft"] == pytest.approx(0.0001)
    assert f["gst"] == pytest.approx(0.18 * (3.07 + 0.10))
    assert f["dp"] == 0.0
    assert total(f) == pytest.approx(100 + 3.07 + 0.10 + 15 + 0.0001 + 0.5706)


def test_sell_has_no_stamp_but_pays_dp_per_scrip():
    f = M.fees(np.array([0.0, 0.0]), np.array([1e5, 2e5]))
    assert f["stamp"] == 0.0
    assert f["stt"] == pytest.approx(300.0)
    assert f["dp"] == pytest.approx(2 * 15.34)        # one charge per scrip sold, not per rupee
    assert M.fees(np.zeros(2), np.zeros(2))["dp"] == 0.0


def test_dp_charge_is_per_scrip_not_per_order_size():
    small = M.fees(np.zeros(1), np.array([1.0]))["dp"]
    big = M.fees(np.zeros(1), np.array([1e9]))["dp"]
    assert small == big == pytest.approx(15.34)


def test_gst_is_not_charged_on_stt_or_stamp():
    f = M.fees(np.array([CRORE]), np.array([0.0]))
    assert f["gst"] == pytest.approx(0.18 * (f["exchange"] + f["sebi"] + f["brokerage"]))
    g = CostModel(brokerage=0.0003).fees(np.array([CRORE]), np.array([0.0]))
    assert g["gst"] == pytest.approx(0.18 * (g["exchange"] + g["sebi"] + g["brokerage"]))


def test_round_trip_is_about_21_bp():
    rt = M.round_trip_fraction()
    assert 0.00205 < rt < 0.00225        # 2x0.1% STT + 0.015% stamp + ~0.7bp exchange/GST


def test_scaling_scales_every_component():
    f1 = M.fees(np.array([1e6]), np.array([5e5, 5e5]))
    f2 = M.scaled(2.0).fees(np.array([1e6]), np.array([5e5, 5e5]))
    for k in f1:
        assert f2[k] == pytest.approx(2 * f1[k])
    assert M.scaled(0.0).fees(np.array([1e6]), np.array([1e6]))["stt"] == 0.0


def test_slippage_grows_with_size_and_volatility_and_floors_at_half_spread():
    adv = np.array([1e8, 1e8, 1e8]); sig = np.array([0.02, 0.02, 0.04])
    s = M.slippage_frac(np.array([1e5, 1e7, 1e5]), adv, sig)
    assert s[0] < s[1]                       # bigger order, more impact
    assert s[2] > s[0]                       # more volatile, more impact
    assert M.slippage_frac(np.array([0.0]), np.array([1e8]), np.array([0.02]))[0] == pytest.approx(M.half_spread)
    # square-root law: 4x the size -> 2x the impact part
    a = M.slippage_frac(np.array([1e6]), np.array([1e8]), np.array([0.02]))[0] - M.half_spread
    b = M.slippage_frac(np.array([4e6]), np.array([1e8]), np.array([0.02]))[0] - M.half_spread
    assert b == pytest.approx(2 * a)


def test_zero_adv_does_not_blow_up():
    s = M.slippage_frac(np.array([1e6]), np.array([0.0]), np.array([0.02]))
    assert np.isfinite(s).all()
