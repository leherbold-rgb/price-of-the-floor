"""Korea's export data against Micron, with 2026 held out."""
from __future__ import annotations

import numpy as np
import pandas as pd

from floor.data import bok, micron


def by_quarter(monthly: pd.Series, ends: pd.DatetimeIndex, how: str) -> pd.Series:
    out = []
    for e in ends:
        last = (e - pd.Timedelta(days=15)).to_period("M")
        w = monthly.reindex(pd.period_range(last - 2, last, freq="M"))
        out.append(getattr(w, how)() if w.notna().all() else np.nan)
    return pd.Series(out, index=ends)


def yoy(s: pd.Series) -> pd.Series:
    """100 x log growth on the quarter ending a year earlier, matched by date."""
    out = {}
    for e in s.index:
        gap = np.abs((s.index - (e - pd.Timedelta(days=364))).days)
        out[e] = 100 * np.log(s[e] / s.iloc[gap.argmin()]) if gap.min() < 20 else np.nan
    return pd.Series(out)


def markup() -> pd.Series:
    m = micron()
    x = np.log(m["revenue"] / (m["revenue"] - m["gross_profit"]))
    return x[x.index > "2009-06"]  # filings skip most of fiscal 2009


def holdout(split: str = "2025-12-15") -> tuple[pd.DataFrame, dict]:
    m = micron()
    d = pd.DataFrame({"actual": yoy(m["revenue"]),
                      "korea": yoy(by_quarter(bok()["ic_value"], m.index, "sum"))}).dropna()
    tr, te = d[d.index < split], d[d.index >= split].copy()
    slope, icpt = np.polyfit(tr["korea"], tr["actual"], 1)
    te["predicted"] = icpt + slope * te["korea"]
    te["last_quarter_repeats"] = d["actual"].shift(1).reindex(te.index)
    rm = lambda c: float(np.sqrt(((te[c] - te["actual"]) ** 2).mean()))
    return te, {"train_quarters": len(tr), "corr_train": tr.corr().iloc[0, 1], "slope": slope,
                "rmse_korea": rm("predicted"), "rmse_naive": rm("last_quarter_repeats")}


def unit_cost_trend(start: str = "2012") -> float:
    """Yearly change in (log memory price - Micron's log markup): like-for-like unit cost."""
    b, x = bok(), markup()
    lp = 0.76 * np.log(b["dram_price"]) + 0.24 * np.log(b["flash_price"])  # Micron's FY2026 mix
    u = (by_quarter(lp, x.index, "mean") - x).loc[start:]
    return float(np.polyfit((u.index - u.index[0]).days / 365.25, u, 1)[0])


def ceiling_ratio() -> float:
    """Calendar Q2 2026 memory price over November 2026: the largest deals' ceiling."""
    b = bok()
    lp = 0.76 * np.log(b["dram_price"]) + 0.24 * np.log(b["flash_price"])
    return float(np.exp(lp["2026-04":"2026-06"].mean() - lp["2026-11"]))
