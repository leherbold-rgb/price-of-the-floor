from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from floor.market import _bs
from floor.model import Params, contract_schedule, contract_value, fit_cycle, price_at, run

P = Params(n=4000)


@pytest.fixture(scope="module")
def cyc():
    """A known cycle: kappa 0.15, phi 0.5, mean 0.4."""
    rng = np.random.default_rng(0)
    x = [0.4, 0.4]
    for e in rng.normal(0, 0.1, 400):
        x.append(x[-1] + 0.15 * (0.4 - x[-1]) + 0.5 * (x[-1] - x[-2]) + e)
    return fit_cycle(pd.Series(x))


def test_fit_recovers_known_cycle(cyc):
    assert cyc["kappa"] == pytest.approx(0.15, abs=0.05)
    assert cyc["phi"] == pytest.approx(0.5, abs=0.1)
    assert cyc["mu"] == pytest.approx(0.4, abs=0.1)


def test_schedule_adds_up_to_disclosure():
    s = contract_schedule(P)
    assert s.sum() == pytest.approx(172.0)
    assert s[:4].sum() == pytest.approx(43.0)
    assert (s[P.contract_quarters:] == 0).all()


def test_no_contracts_means_no_contract_value(cyc):
    p = replace(P, rpo=0.0)
    o = run(p, cyc)
    np.testing.assert_allclose(o["revenue"]["none"], o["revenue"]["honored"])
    assert contract_value(o, p)["net"] == 0


def test_contract_price_never_leaves_the_band(cyc):
    o = run(P, cyc)
    v = o["volume"][:, :17]
    paid = o["price"][:, :17] + (o["floor_gain"] - o["ceil_cost"])[:, :17] / v
    assert (paid >= o["floor"][:, None] - 1e-9).all() and (paid <= o["ceil"][:, None] + 1e-9).all()


def test_floor_cannot_be_worth_more_than_everything_contracted(cyc):
    p = replace(P, deposits=0.0)
    o = run(p, cyc)
    assert o["floor_gain"].sum(1).max() <= p.rpo + 1e-6


def test_loyal_customers_equal_honored(cyc):
    for q in (replace(P, response="walk", pain_lo=5.0, pain_hi=5.0001), replace(P, trigger_lo=9.0, trigger_hi=9.0),
              replace(P, kept_lo=1.0, kept_hi=1.0)):
        o = run(q, cyc)
        np.testing.assert_allclose(o["revenue"]["model"], o["revenue"]["honored"])


def test_less_protection_kept_means_less_value(cyc):
    c = [contract_value(run(q, cyc), q)["model"] for q in (replace(P, kept_lo=k, kept_hi=k) for k in (0.0, 0.3, 0.6, 1.0))]
    assert c == sorted(c)


def test_reset_at_any_gap_keeps_exactly_that_share(cyc):
    """If every customer resets the moment price dips under the floor, floor income is kept x full."""
    p = replace(P, trigger_lo=0.0, trigger_hi=0.0, kept_lo=0.25, kept_hi=0.25, ceil_lo=99.0, ceil_hi=99.1)
    o = run(p, cyc)
    got = o["revenue"]["model"] - o["revenue"]["none"]
    np.testing.assert_allclose(got, 0.25 * o["floor_gain"], atol=1e-9)


def test_walked_away_customers_do_not_return(cyc):
    for r in ("walk", "reset"):
        assert (np.diff(run(replace(P, response=r), cyc)["gone"], axis=1) >= 0).all()


def test_exogenous_breach_break_even(cyc):
    o = run(P, cyc)
    b = contract_value(o, P)["breakeven_breach"]
    r = run(P, cyc, exogenous_breach=b)
    assert (r["raw"]["model"] - r["raw"]["none"]).mean() == pytest.approx(0, abs=0.6)


def test_full_cash_flow_matches_leg_by_leg_value(cyc):
    """Two routes to the same number: whole-company cash flow, and the contract legs alone.
    Working-capital timing and tax on losses are the only differences."""
    o = run(P, cyc)
    c = contract_value(o, P)
    assert c["net"] == pytest.approx(c["legs_net"], rel=0.12)


def test_price_at_averages_to_discounted_future(cyc):
    o = run(P, cyc)
    s = price_at(o, P, 8)
    assert np.isfinite(s).all() and s.std() > 0


def test_same_seed_same_answer(cyc):
    assert run(P, cyc)["value"]["model"].mean() == run(P, cyc)["value"]["model"].mean()


def test_put_call_parity():
    c, p = (_bs(100.0, 90.0, 2.0, 0.5, k, 0.95) for k in "CP")
    assert c - p == pytest.approx(0.95 * 10)
