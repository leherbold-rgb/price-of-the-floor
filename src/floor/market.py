"""What options and other share prices say: implied distribution and co-movement."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.optimize import brentq
from scipy.stats import norm

from floor.data import RAW

BIG_BUYERS = ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "AAPL", "NVDA", "DELL"]
OTHERS = ["MU", "SNDK", "WDC", "STX", "AMAT", "LRCX", "INTC", "AMD", "AVGO", "JPM", "XOM", "PG", "UNH", "CAT"]


def fetch(expiry: str = "2028-12-15") -> None:
    import yfinance as yf

    t = yf.Ticker("MU")
    ch = t.option_chain(expiry)
    cols = ["strike", "bid", "ask", "openInterest"]
    pd.concat([ch.calls[cols].assign(kind="C"), ch.puts[cols].assign(kind="P")]).to_csv(RAW / "options.csv", index=False)
    px = yf.download(BIG_BUYERS + OTHERS, start="2019-12-01", auto_adjust=True, progress=False)["Close"]
    px.to_csv(RAW / "prices.csv")
    (RAW / "options_meta.json").write_text(json.dumps(
        {"expiry": expiry, "spot": float(px["MU"].dropna().iloc[-1]), "asof": str(px["MU"].dropna().index[-1].date())}))


def _bs(f, k, t, v, kind, df):
    d1 = (np.log(f / k) + v * v * t / 2) / (v * np.sqrt(t))
    c = df * (f * norm.cdf(d1) - k * norm.cdf(d1 - v * np.sqrt(t)))
    return c if kind == "C" else c - df * (f - k)


def implied_distribution(smooth: float = 0.01) -> dict:
    """Risk-neutral distribution from out-of-the-money quotes (Breeden-Litzenberger)."""
    meta = json.loads((RAW / "options_meta.json").read_text())
    o = pd.read_csv(RAW / "options.csv")
    o = o[o["strike"] >= 200]  # quotes below this are pennies wide and distort the tail
    o = o[(o["bid"] > 0) & (o["ask"] > o["bid"]) & ((o["ask"] - o["bid"]) / (o["ask"] + o["bid"]) < 0.25)]
    o["mid"] = (o["bid"] + o["ask"]) / 2
    t = (pd.Timestamp(meta["expiry"]) - pd.Timestamp(meta["asof"])).days / 365.25
    # Forward and discount factor from put-call parity near the money
    w = o.pivot_table(index="strike", columns="kind", values="mid").dropna()
    w = w[(w.index > 0.6 * meta["spot"]) & (w.index < 1.5 * meta["spot"])]
    slope, icpt = np.polyfit(w.index, w["C"] - w["P"], 1)
    df, fwd = -slope, icpt / -slope
    o = o[((o["kind"] == "P") & (o["strike"] < fwd)) | ((o["kind"] == "C") & (o["strike"] >= fwd))].sort_values("strike")
    iv = [brentq(lambda v: _bs(fwd, k, t, v, c, df) - m, 0.05, 4) for k, c, m in zip(o["strike"], o["kind"], o["mid"])]
    lk = np.log(o["strike"].to_numpy() / fwd)
    fit = UnivariateSpline(lk, iv, k=3, s=len(iv) * smooth**2)
    grid = np.linspace(20, 6000, 6000)
    vol = fit(np.clip(np.log(grid / fwd), lk.min(), lk.max()))
    call = np.array([_bs(fwd, k, t, v, "C", df) for k, v in zip(grid, vol)]) / df
    cdf = np.clip(1 + np.gradient(call, grid), 0, 1)
    cdf = np.maximum.accumulate(cdf)
    pdf = np.maximum(np.gradient(cdf, grid), 0)
    return {**meta, "years": t, "forward": fwd, "discount": df, "grid": grid, "cdf": cdf, "pdf": pdf,
            "n_quotes": len(o), "atm_vol": float(fit(0.0)), "mass": float(cdf[-1] - cdf[0]),
            "mean": float(np.trapezoid(grid * pdf, grid)), "strikes": (float(o["strike"].min()), float(o["strike"].max()))}


def comovement() -> dict:
    """Weekly returns: do likely large buyers fall when Micron does?"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    px = pd.read_csv(RAW / "prices.csv", index_col=0, parse_dates=True)
    r = np.log(px.resample("W-FRI").last()).diff().dropna(how="all")
    buyers = r[BIG_BUYERS].mean(axis=1)
    mu = r["MU"].dropna()
    buyers = buyers.reindex(mu.index)
    bad = mu <= mu.quantile(0.10)
    corr = r.drop(columns=["SNDK"]).corr()  # too short a history
    link = linkage(squareform(np.sqrt(0.5 * (1 - corr)).to_numpy(), checks=False), "average")
    groups = pd.Series(fcluster(link, 5, "maxclust"), index=corr.index)
    return {"weeks": len(mu), "corr_all": float(mu.corr(buyers)), "bad_weeks": int(bad.sum()),
            "buyers_in_bad_weeks": float(100 * buyers[bad].mean()), "mu_in_bad_weeks": float(100 * mu[bad].mean()),
            "buyers_usual": float(100 * buyers.mean()), "buyers_down_share": float((buyers[bad] < 0).mean()),
            "groups": {int(g): list(v.index) for g, v in groups.groupby(groups)}}
