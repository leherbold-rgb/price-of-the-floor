"""Would the cycle model have been right in the past? And what moves the answer?"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from floor.model import Params, contract_value, fit_cycle, run


def calibration(x: pd.Series, horizon: int = 4, scale: float = 1.0, min_train: int = 24, n: int = 4000) -> dict:
    """Stand at each past quarter, fit on earlier data only, and forecast the markup
    `horizon` quarters out. A good 80% band should contain the outcome about 80% of the time.
    `scale` multiplies the size of the shocks."""
    rng = np.random.default_rng(1)
    v, rows = x.to_numpy(), []
    for i in range(min_train, len(v) - horizon):
        c = fit_cycle(x.iloc[: i + 1])
        b = rng.multivariate_normal([c["kappa"], c["phi"]], c["cov"] * [[1, -1], [-1, 1]], size=n)
        kappa, phi = np.clip(b[:, 0], 0.02, 0.6), np.clip(b[:, 1], -0.2, 0.9)
        cur, prev = np.full(n, v[i]), np.full(n, v[i - 1])
        for _ in range(horizon):
            nxt = cur + kappa * (c["mu"] - cur) + phi * (cur - prev) + scale * rng.choice(c["resid"], n)
            cur, prev = nxt, cur
        rows.append({"made": x.index[i], "target": x.index[i + horizon], "actual": v[i + horizon],
                     "lo": np.quantile(cur, 0.1), "hi": np.quantile(cur, 0.9), "rank": (cur < v[i + horizon]).mean()})
    d = pd.DataFrame(rows)
    d["inside"] = d["actual"].between(d["lo"], d["hi"])
    old = d["target"] < "2025-12-15"
    return {"table": d, "n_before": int(old.sum()), "inside_before": float(d["inside"][old].mean()),
            "n_2026": int((~old).sum()), "inside_2026": float(d["inside"][~old].mean()),
            "rank_2026_min": float(d["rank"][~old].min())}


def worlds(p: Params, cyc: dict, market_mu: float) -> dict[str, Params]:
    return {
        "Base: long-run margin unknown (32-60%)": p,
        "Old cycle returns (32% margin)": replace(p, mu_lo=0.39, mu_hi=0.3901),
        "Market-implied margin": replace(p, mu_lo=market_mu, mu_hi=market_mu + 1e-4),
        "Boom holds through 2028, then base": replace(p, tight_quarters=8),
    }


def sensitivity(p: Params, cyc: dict, n: int = 30_000) -> pd.DataFrame:
    p = replace(p, n=n)
    grid = {
        "Floor price (share of today's)": ("35%", dict(floor_lo=.35, floor_hi=.3501), "65%", dict(floor_lo=.65, floor_hi=.6501)),
        "Long-run gross margin": ("32%", dict(mu_lo=.39, mu_hi=.3901), "60%", dict(mu_lo=.92, mu_hi=.9201)),
        "Boom holds before reverting": ("0 quarters", {}, "8 quarters", dict(tight_quarters=8)),
        "Price protection kept after a reset": ("10%", dict(kept_lo=.1, kept_hi=.1), "60%", dict(kept_lo=.6, kept_hi=.6)),
        "Gap that triggers a reset": ("0%", dict(trigger_lo=0., trigger_hi=0.), "60%", dict(trigger_lo=.6, trigger_hi=.6)),
        "Floors step down with cost": ("no", {}, "9% a year", dict(floor_decline=.093)),
        "Cost-of-revenue growth": ("7%", dict(cogs_growth=.07), "14%", dict(cogs_growth=.14)),
        "Discount rate": ("8%", dict(wacc=.08), "10%", dict(wacc=.10)),
        "Unit cost decline": ("6%", dict(unit_cost_decline=.06), "12%", dict(unit_cost_decline=.12)),
        "Shock size": ("1.0x", dict(shock_scale=1.), "1.7x", dict(shock_scale=1.7)),
        "Contracted revenue": ("$134B (Sept)", dict(rpo=134.), "$250B", dict(rpo=250.)),
        "Worst possible quarter": ("lower (-75% margin)", dict(markup_min=-.56), "as built (-33%)", {}),
    }
    rows = []
    for name, (la, lo, lb, hi) in grid.items():
        for label, kw in ((la, lo), (lb, hi)):
            q = replace(p, **kw)
            o = run(q, cyc)
            c = contract_value(o, q)
            rows.append({"assumption": name, "setting": label, "share_value": o["value"]["model"].mean(),
                         "contracts_honored": c["net"], "contracts_after_resets": c["model"]})
    return pd.DataFrame(rows)


def kept_curve(p: Params, cyc: dict, levels, n: int = 50_000) -> pd.DataFrame:
    """Contract value against the share of price protection that survives a renegotiation."""
    rows = []
    for k in levels:
        q = replace(p, n=n, kept_lo=k, kept_hi=k)
        rows.append({"kept": k, "value": contract_value(run(q, cyc), q)["model"]})
    return pd.DataFrame(rows)


def behaviors(p: Params) -> dict[str, Params]:
    """The same contracts under what buyers did elsewhere."""
    return {
        "Every contract honored": replace(p, trigger_lo=9.0, trigger_hi=9.0),
        "Seller fights in court, as Hemlock did with Kyocera (43% kept)": replace(p, kept_lo=.43, kept_hi=.43),
        "Base: between the two polysilicon cases": p,
        "Industry-wide reset, as in polysilicon 2011-12 (21% kept)": replace(p, kept_lo=.21, kept_hi=.21),
        "Customers leave for good (first version of this model)": replace(p, response="walk"),
    }
