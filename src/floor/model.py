"""Memory-cycle Monte Carlo, contract collar, customer breach and valuation.

Everything is driven by one state variable, the log markup x = ln(revenue / cost of
revenue) = -ln(1 - gross margin). It is where memory booms and busts show up, it has
no long-run trend (prices and unit costs fall together), and it is the unit in which
Micron describes its floors. Money is in $ billions, time in fiscal quarters, and
t=0 is the quarter ended 2026-12-03.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Params:
    n: int = 100_000
    quarters: int = 40
    seed: int = 7
    # Starting point: 10-Q for the quarter ended 2026-12-03
    revenue0: float = 63.613
    gross_profit0: float = 55.165
    opex0: float = 2.402
    cash: float = 119.13            # cash 62.49 + short-term 8.91 + long-term securities 47.73
    debt: float = 4.744
    shares: float = 1.146
    ppe0: float = 71.77
    # Next quarter: guidance of $68.0B +/- 1.5B at ~87% gross margin
    guide_rev: float = 68.0
    guide_gm: float = 0.87
    guide_sd: float = 0.02
    # Long-run markup: each path draws one, between the 2009-2025 average and the
    # 60% margin the October pitch assumed
    mu_lo: float = 0.39
    mu_hi: float = 0.92
    # Volume and cost
    cogs_growth: float = 0.105      # a year; fades to terminal growth by the last year
    cogs_growth_sd: float = 0.03
    unit_cost_decline: float = 0.093  # measured: BoK memory price less Micron's markup, 2012-2026
    markup_min: float = -0.285      # worst quarter on record (early 2023); producers cut output below it
    shock_scale: float = 1.2        # set by the calibration test (docs/DECISIONS.md, 9)
    tight_quarters: int = 0         # quarters the boom holds before margins start to revert
    # Contracts
    rpo: float = 172.0
    floor_decline: float = 0.0      # a year; Micron does not say whether floors step down
    rpo_first_year: float = 0.25
    contract_quarters: int = 17     # to about February 2031
    floor_lo: float = 0.35          # floor price as a share of today's uncontracted price
    floor_hi: float = 0.65
    ceil_lo: float = 0.76
    ceil_hi: float = 1.00
    max_share: float = 0.80
    # What customers do when prices crash (docs/EVIDENCE.md)
    response: str = "reset"         # "reset": renegotiate, contract stays; "walk": leave for good
    trigger_lo: float = 0.0         # gap below the floor at which a customer forces a reset
    trigger_hi: float = 0.41
    kept_lo: float = 0.21           # share of the contract's price protection left after a reset
    kept_hi: float = 0.43
    deposits: float = 26.7
    pain_lo: float = 0.0            # extra loss (share of floor price) borne before walking
    pain_hi: float = 0.40
    deposit_kept: float = 0.5
    groups: int = 10
    # Valuation
    wacc: float = 0.09
    terminal_growth: float = 0.03
    tax: float = 0.15
    nwc: float = 0.12
    capex_base: float = 0.45        # capex / cost of revenue at zero markup ...
    capex_slope: float = 0.50       # ... plus this much per unit of trailing markup
    deposit_rate: float = 0.05


def fit_cycle(x: pd.Series) -> dict:
    """dx[t] = a - k x[t-1] + phi dx[t-1] + e, by least squares."""
    v = x.to_numpy()
    d = np.diff(v)
    X = np.column_stack([np.ones(len(d) - 1), v[1:-1], d[:-1]])
    y = d[1:]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - 3)
    return {"kappa": -beta[1], "phi": beta[2], "mu": -beta[0] / beta[1], "resid": resid,
            "cov": s2 * np.linalg.inv(X.T @ X)[1:, 1:], "sd": s2**0.5, "n": len(y)}


def simulate_markup(p: Params, cyc: dict, rng: np.random.Generator):
    """Markup paths (n, T+1). Uncertain dynamics, long-run level and shocks."""
    draws = rng.multivariate_normal([-cyc["kappa"], cyc["phi"]], cyc["cov"], size=p.n * 3)
    ok = (draws[:, 0] < -0.02) & (draws[:, 0] > -0.6) & (draws[:, 1] < 0.9) & (draws[:, 1] > -0.2)
    draws = draws[ok][: p.n]
    if len(draws) < p.n:
        raise ValueError("too few stable cycle draws")
    kappa, phi = -draws[:, 0], draws[:, 1]
    mu = rng.uniform(p.mu_lo, p.mu_hi, p.n)
    shocks = p.shock_scale * rng.choice(cyc["resid"] - cyc["resid"].mean(), size=(p.n, p.quarters))
    x = np.empty((p.n, p.quarters + 1))
    x[:, 0] = np.log(p.revenue0 / (p.revenue0 - p.gross_profit0))
    x[:, 1] = -np.log(1 - p.guide_gm) + rng.normal(0, p.guide_sd, p.n)
    for t in range(2, p.quarters + 1):
        anchor = x[:, 1] if t <= p.tight_quarters else mu
        x[:, t] = np.maximum(x[:, t - 1] + kappa * (anchor - x[:, t - 1])
                             + phi * (x[:, t - 1] - x[:, t - 2]) + shocks[:, t - 1], p.markup_min)
    return x, mu


def contract_schedule(p: Params) -> np.ndarray:
    """Contracted revenue at floor prices, by quarter 1..T. Sums to the disclosed RPO."""
    s = np.zeros(p.quarters)
    s[:4] = p.rpo * p.rpo_first_year / 4
    s[4:p.contract_quarters] = p.rpo * (1 - p.rpo_first_year) / (p.contract_quarters - 4)
    return s


def reset_matrix(price, floor, volume, trigger, p: Params) -> np.ndarray:
    """Share of customer groups that have forced a renegotiation, by path and quarter.
    A reset is permanent and happens once the price is `trigger` below the floor."""
    gap = np.maximum(floor - price, 0) / floor
    worst = np.maximum.accumulate(np.where(volume > 0, gap, 0), axis=1)
    return (worst[:, :, None] > trigger[:, None, :]).mean(2)


def breach_matrix(price, floor, volume, pain, p: Params) -> np.ndarray:
    """Share of customer groups that have walked away, by path and quarter.

    A customer leaves for good once the price is so far below the floor that the loss on
    its remaining commitment exceeds the deposit it forfeits plus its own pain threshold.
    """
    remaining = np.cumsum((volume * floor)[:, ::-1], axis=1)[:, ::-1]  # still owed at floor prices
    gap = np.maximum(floor - price, 0) / floor
    cover = p.deposits * p.deposit_kept / np.maximum(remaining, 1e-9)
    active = volume > 0
    gone = np.zeros((p.n, p.groups), bool)
    out = np.zeros_like(price)
    for t in range(price.shape[1]):
        if not active[:, t].any():
            out[:, t] = gone.mean(1)
            continue
        gone |= (gap[:, t] - cover[:, t])[:, None] > pain
        out[:, t] = gone.mean(1)
    return out


def run(p: Params, cyc: dict, exogenous_breach: float | None = None) -> dict:
    rng = np.random.default_rng(p.seed)
    x, mu = simulate_markup(p, cyc, rng)
    T, n = p.quarters, p.n
    q = np.arange(1, T + 1)
    disc = (1 + p.wacc) ** (-q / 4)

    # Cost of revenue: growth fades from the starting rate to the terminal rate
    g0 = rng.normal(p.cogs_growth, p.cogs_growth_sd, n)[:, None]
    w = np.clip((q - 1) / (T - 1), 0, 1)[None, :]
    growth = (g0 * (1 - w) + p.terminal_growth * w) / 4
    cogs = np.empty((n, T))
    cogs[:, 0] = p.guide_rev * (1 - p.guide_gm)
    cogs[:, 1:] = cogs[:, [0]] * np.exp(np.cumsum(growth[:, 1:], axis=1))
    unit_cost = np.exp(-p.unit_cost_decline * w * (T - 1) / 4)   # relative to next quarter
    bits = cogs / unit_cost                                       # in units of next-quarter unit cost

    floor = rng.uniform(p.floor_lo, p.floor_hi, n)
    ceil = rng.uniform(p.ceil_lo, p.ceil_hi, n)
    pain = rng.uniform(p.pain_lo, p.pain_hi, (n, p.groups))

    # Today's reported margin already includes capped contract prices, so the
    # uncontracted price is a little higher than the average one.
    sched = contract_schedule(p)
    share0 = np.minimum(sched[0] / floor / p.guide_rev, p.max_share)
    uplift = -np.log(1 - share0 * (1 - ceil))
    base = -np.log(1 - p.guide_gm)
    fade = np.exp(-(q - 1) / 8)[None, :]
    spot_x = x[:, 1:] + uplift[:, None] * fade
    price = np.exp(spot_x - (base + uplift)[:, None]) * unit_cost  # 1.0 = uncontracted price now
    p0 = np.exp(base + uplift)                                     # $ per bit unit

    # Contracted volume, valued at today's uncontracted price
    floor_t = floor[:, None] * np.exp(-p.floor_decline * (q - 1) / 4)[None, :]
    volume = np.minimum(sched[None, :] / floor_t, p.max_share * bits * p0[:, None])
    floor_gain = volume * np.maximum(floor_t - price, 0)
    ceil_cost = volume * np.maximum(price - ceil[:, None], 0)

    kept = np.zeros(n)
    if exogenous_breach is None and p.response == "reset":
        trigger = p.trigger_lo + (p.trigger_hi - p.trigger_lo) * rng.uniform(0, 1, (n, p.groups))
        kept = p.kept_lo + (p.kept_hi - p.kept_lo) * rng.uniform(0, 1, n)
        gone = reset_matrix(price, floor_t, volume, trigger, p)
    elif exogenous_breach is None:
        gone = breach_matrix(price, floor_t, volume, pain, p)
    else:  # a fixed share of customers simply never honors the floor
        gone = np.full_like(price, exogenous_breach)
    forfeits = np.diff(np.column_stack([np.zeros(n), gone]), axis=1) * p.deposits * p.deposit_kept
    if exogenous_breach is not None or p.response == "reset":
        forfeits[:] = 0  # after a reset the deposit is still used against purchases or returned

    spot_rev = cogs * np.exp(spot_x)
    opex = p.opex0 * np.exp(np.cumsum(np.broadcast_to((0.08 * (1 - w) + 0.03 * w) / 4, (n, T)), axis=1))
    trail = np.column_stack([np.full((n, 3), base), x[:, 1:]])
    trail = np.lib.stride_tricks.sliding_window_view(trail, 4, axis=1).mean(-1)
    capex = cogs * np.clip(p.capex_base + p.capex_slope * trail, 0.25, 1.6)

    def fcf(revenue, extra=0.0):
        ebit = revenue - cogs - opex + extra
        tax = p.tax * np.maximum(ebit, 0)
        dep = np.empty((n, T))
        k = np.full(n, p.ppe0)
        for t in range(T):
            dep[:, t] = 0.036 * k
            k = k + capex[:, t] - dep[:, t]
        prev = np.column_stack([np.full(n, p.revenue0), revenue[:, :-1]])
        return ebit - tax + dep - capex - p.nwc * (revenue - prev), k

    rev_none = spot_rev
    rev_all = spot_rev + floor_gain - ceil_cost
    rev_model = spot_rev + (floor_gain - ceil_cost) * (1 - gone * (1 - kept[:, None])) if exogenous_breach is None \
        else spot_rev + floor_gain * (1 - gone) - ceil_cost
    cases = {"none": (rev_none, 0.0), "honored": (rev_all, 0.0), "model": (rev_model, forfeits)}

    # Terminal value from a mid-cycle year, not from wherever the cycle ends
    last = cogs[:, -4:].sum(1)
    mid_ebit = last * (np.exp(mu) - 1) - opex[:, -4:].sum(1)
    reinvest = p.terminal_growth * 1.0 * last * (p.capex_base + p.capex_slope * mu) / (0.144 + p.terminal_growth)
    mid_fcf = mid_ebit * (1 - p.tax) - reinvest
    tv = mid_fcf * (1 + p.terminal_growth) / (p.wacc - p.terminal_growth)

    # Customer deposits must be handed back (scheduled 2028-2033, treated as mid-2030)
    dep_pv = p.deposits * (1 + p.deposit_rate) ** -3.5
    net_cash = p.cash - p.debt - dep_pv
    out = {"x": x, "mu": mu, "price": price, "gone": gone, "floor": floor, "ceil": ceil, "volume": volume,
           "bits_value": bits * p0[:, None], "floor_gain": floor_gain, "ceil_cost": ceil_cost, "disc": disc,
           "cogs": cogs, "tv": tv, "net_cash": net_cash, "sched": sched, "revenue": {}, "fcf": {}, "value": {}}
    for name, (rev, extra) in cases.items():
        f, _ = fcf(rev, extra)
        out["revenue"][name], out["fcf"][name] = rev, f
        ev = f @ disc + tv * disc[-1]
        out["value"][name] = np.maximum(ev + net_cash, 0) / p.shares
        out.setdefault("raw", {})[name] = (ev + net_cash) / p.shares
    return out


def contract_value(out: dict, p: Params) -> dict:
    """After-tax present value per share of each leg of the contracts."""
    k = (1 - p.tax) / p.shares
    put = (out["floor_gain"] @ out["disc"]) * k
    call = (out["ceil_cost"] @ out["disc"]) * k
    return {"floor": put.mean(), "ceiling": call.mean(), "legs_net": (put - call).mean(),
            "net": (out["raw"]["honored"] - out["raw"]["none"]).mean(),  # whole-company cash flow, so tax on losses counts
            "model": (out["raw"]["model"] - out["raw"]["none"]).mean(),
            "breakeven_breach": 1 - call.mean() / put.mean() if put.mean() > call.mean() else 0.0}


def price_at(out: dict, p: Params, t: int, case: str = "model", know_mu: bool = False) -> np.ndarray:
    """Share value at quarter t given only what an investor could see then.

    Discounted future cash is regressed on the state at t (Longstaff-Schwartz idea), so
    the result is a price, not a perfect-foresight value.
    """
    f = out["fcf"][case]
    ahead = (1 + p.wacc) ** (-np.arange(1, p.quarters - t + 1) / 4)
    future = f[:, t:] @ ahead + out["tv"] * ahead[-1]
    x, dx = out["x"][:, t], out["x"][:, t] - out["x"][:, t - 1]
    c, g = np.log(out["cogs"][:, t - 1]), out["gone"][:, t - 1]
    X = np.column_stack([np.ones(p.n), x, x**2, x**3, dx, dx**2, x * dx, c, c**2, x * c, g, g * x])
    if know_mu:  # investors have worked out the long-run margin by then
        m = out["mu"]
        X = np.column_stack([X, m, m**2, m * x, m * c])
    beta, *_ = np.linalg.lstsq(X, future, rcond=None)
    banked = p.cash - p.debt - p.deposits * (1 + p.deposit_rate) ** -(3.5 - t / 4) + f[:, :t].sum(1)
    return np.maximum(X @ beta + banked, 0) / p.shares


def implied_mu(p: Params, cyc: dict, target: float, n: int = 20_000) -> float:
    """Long-run markup (same for every path) at which the average value equals the share price."""
    lo, hi = 0.0, 2.2
    for _ in range(18):
        m = (lo + hi) / 2
        v = run(replace(p, n=n, mu_lo=m, mu_hi=m + 1e-9), cyc)["value"]["model"].mean()
        lo, hi = (m, hi) if v < target else (lo, m)
    return (lo + hi) / 2
