"""Download every input. Raw files are cached in data/raw; nothing here needs a paid source.

Bank of Korea (ECOS) publishes export price indices for DRAM and flash. They are
quality-adjusted, so they track the price of a like-for-like bit, not of a chip.
The public "sample" key returns ten rows per call, so history is fetched in
ten-month pieces.
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
ECOS = "https://ecos.bok.or.kr/api/StatisticSearch/sample/json/en/1/10"
SERIES = {  # name: (table, item, basis, first month). D = US dollar basis.
    "dram_price": ("402Y016", "30911201AA", "D", "1995-01"),
    "flash_price": ("402Y016", "30911202AA", "D", "2000-01"),
    "ic_value": ("403Y001", "309112AA", None, "2000-01"),
    "ic_volume": ("403Y002", "309112AA", None, "2000-01"),
}
SEC_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000723125.json"


def _json(url: str, tries: int = 5) -> dict:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(url)


def fetch_ecos(name: str, end: str) -> pd.Series:
    table, item, basis, start = SERIES[name]
    months = pd.period_range(start, end, freq="M")
    urls = []
    for i in range(0, len(months), 10):
        a, b = months[i], months[min(i + 9, len(months) - 1)]
        urls.append(f"{ECOS}/{table}/M/{a:%Y%m}/{b:%Y%m}/{item}" + (f"/{basis}" if basis else ""))
    with ThreadPoolExecutor(4) as ex:
        rows = [r for p in ex.map(_json, urls) for r in p.get("StatisticSearch", {}).get("row", [])]
    s = pd.Series({pd.Period(r["TIME"][:4] + "-" + r["TIME"][4:], "M"): float(r["DATA_VALUE"]) for r in rows})
    if s.empty or len(s) != len(rows):
        raise ValueError(f"{name}: expected one row per month, got {len(rows)} rows for {len(s)} months")
    return s.sort_index().rename(name)


def fetch_all(end: str) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    pd.concat([fetch_ecos(n, end) for n in SERIES], axis=1).to_csv(RAW / "bok.csv", index_label="month")
    (RAW / "sec_facts.json").write_text(json.dumps(_json(SEC_FACTS)))


def bok() -> pd.DataFrame:
    df = pd.read_csv(RAW / "bok.csv", index_col="month")
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df


def quarterly(concepts: list[str]) -> pd.Series:
    """Fiscal-quarter flow, indexed by quarter end. Q4 = annual less the first three quarters."""
    facts = json.loads((RAW / "sec_facts.json").read_text())["facts"]["us-gaap"]
    df = pd.DataFrame([f for c in concepts if c in facts for f in facts[c]["units"]["USD"] if "start" in f])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    df = df.sort_values("filed").drop_duplicates(["start", "end"], keep="last")
    days = (df["end"] - df["start"]).dt.days
    q, fy = df[days.between(80, 100)], df[days.between(350, 380)]
    out = q.sort_values("filed").drop_duplicates("end", keep="last").set_index("end")["val"].astype(float)
    tol = pd.Timedelta(days=3)
    for _, y in fy.iterrows():
        inside = q[(q["start"] >= y["start"] - tol) & (q["end"] <= y["end"] + tol)].drop_duplicates("end", keep="last")
        if len(inside) == 3 and y["end"] not in out.index:
            out[y["end"]] = y["val"] - inside["val"].sum()
    return out.sort_index()


def micron() -> pd.DataFrame:
    rev = quarterly(["SalesRevenueNet", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"])
    return pd.DataFrame({"revenue": rev, "gross_profit": quarterly(["GrossProfit"]),
                         "operating_income": quarterly(["OperatingIncomeLoss"])}).dropna(subset=["revenue"])


def rpo() -> pd.Series:
    facts = json.loads((RAW / "sec_facts.json").read_text())["facts"]["us-gaap"]
    df = pd.DataFrame(facts["RevenueRemainingPerformanceObligation"]["units"]["USD"]).sort_values("filed")
    return df.drop_duplicates("end", keep="last").set_index("end")["val"].astype(float)


if __name__ == "__main__":
    fetch_all("2026-11")
