"""Run everything and write results/: python -m floor.report"""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from floor import market, signal
from floor.checks import behaviors, calibration, kept_curve, sensitivity, worlds
from floor.data import RAW, rpo
from floor.model import Params, contract_value, fit_cycle, implied_mu, price_at, run

OUT = RAW.parents[1] / "results"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 160, "savefig.bbox": "tight", "savefig.pad_inches": 0.2})


def gm(x):
    return 1 - np.exp(-np.asarray(x))


def figure(title, sub, size=(8.4, 4.6)):
    fig, ax = plt.subplots(figsize=size)
    fig.text(0.125, 1.0, title, fontsize=14, fontweight="bold", va="bottom")
    fig.text(0.125, 0.985, sub, fontsize=10.5, color=MUTED, va="top")
    fig.subplots_adjust(top=0.88)
    ax.tick_params(length=0)
    return fig, ax


def usd(v):
    return f"-${-v:.0f}" if v < -0.5 else f"${v:.0f}"


def table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.to_numpy())


def fiscal(rev, first):
    """Fiscal-year revenue FY27..FY31; FY27 includes the quarter already reported."""
    return np.column_stack([first + rev[:, :3].sum(1)] + [rev[:, i:i + 4].sum(1) for i in range(3, 19, 4)])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    x = signal.markup()
    cyc, p = fit_cycle(x), Params()
    d = market.implied_distribution()
    spot = d["spot"]
    mu_star = implied_mu(p, cyc, spot)
    cal4, cal8 = calibration(x, 4, 2.0), calibration(x, 8, 2.0)
    raw4 = calibration(x, 4, 1.0)

    rows, keep = [], {}
    for name, q in worlds(p, cyc, mu_star).items():
        o = run(q, cyc)
        c = contract_value(o, q)
        keep[name] = c
        rev = {k: fiscal(v, q.revenue0) for k, v in o["revenue"].items()}
        drop = {k: 1 - v[:, 1:4].min(1) / v[:, 0] for k, v in rev.items()}
        rows.append({"World": name, "Share value": f"${o['value']['model'].mean():,.0f}",
                     "Floors": f"${c['floor']:.0f}", "Ceilings": f"-${c['ceiling']:.0f}",
                     "Contracts, all honored": usd(c["net"]), "Contracts, after renegotiation": usd(c["model"]),
                     "Customers renegotiating by 2031": f"{o['gone'][:, q.contract_quarters - 1].mean():.0%}",
                     "Median fall from FY27: no contracts / honored / renegotiated":
                     " / ".join(f"{np.median(drop[k]):.0%}" for k in ("none", "honored", "model"))})
        if q is p:
            base, base_c, base_drop = o, c, drop
            two_year = {k: 1 - v[:, 2] / v[:, 0] for k, v in rev.items()}
    seeds = [contract_value(run(Params(seed=s), cyc), p) for s in range(1, 6)]
    ceiling_on_value = (base["sched"] @ base["disc"]) * (1 - p.tax) / p.shares
    s_unsure, s_known = price_at(base, p, 8), price_at(base, p, 8, know_mu=True)
    te, hs = signal.holdout()
    co = market.comovement()
    sens = sensitivity(p, cyc)
    kept = kept_curve(p, cyc, np.linspace(0, 1, 11))
    even = float(np.interp(0, kept["value"], kept["kept"]))
    beh = []
    for name, q in behaviors(p).items():
        o = run(q, cyc)
        beh.append({"What customers do": name, "Contracts, $/share": usd(contract_value(o, q)["model"]),
                    "Median fall in revenue, FY27 to FY29": f"{np.median(1 - fiscal(o['revenue']['model'], q.revenue0)[:, 2] / fiscal(o['revenue']['model'], q.revenue0)[:, 0]):.0%}"})

    # 1. Headline: how much of the floor survives a renegotiation?
    fig, ax = figure("Micron's price floors are worth what customers can't negotiate away",
                     "Contract value per share, by the share of price protection left after customers renegotiate")
    ax.plot(100 * kept["kept"], kept["value"], color=BLUE, lw=2)
    ax.axhline(0, color=MUTED, lw=1)
    for k, lab, dy in ((0.21, "Polysilicon, 2011-12:\ncontracts reset", 34), (0.43, "Kyocera, 2018:\nsettled after a court fight", 34), (1.0, "Every contract honored", 10)):
        v = float(np.interp(k, kept["kept"], kept["value"]))
        ax.plot(100 * k, v, "o", ms=8, color=BLUE, mec="white", mew=2, clip_on=False, zorder=5)
        ax.annotate(f"{lab}: ${v:.0f}", (100 * k, v), xytext=(0 if k < 1 else -4, dy if k < 1 else 16), textcoords="offset points",
                    ha="center" if k < 1 else "right", va="bottom" if k < 1 else "center",
                    arrowprops=dict(arrowstyle="-", color=GRID) if k < 1 else None)
    ax.set(xlim=(0, 100), ylim=(-10, 40), xlabel="Share of the price protection customers still honor after prices crash")
    ax.xaxis.set_major_formatter("{x:.0f}%"); ax.yaxis.set_major_formatter(lambda v, _: usd(v))
    fig.savefig(OUT / "1_after_renegotiation.png"); plt.close(fig)

    # 2. The contracts in different worlds
    names = list(keep)
    fig, ax = figure("Contracts help in a bust and cost money in a long boom", "Contract value per share under four views of the memory cycle")
    pos = np.arange(len(names))
    for off, key, col, lab in ((-0.19, "net", BLUE, "All contracts honored"), (0.19, "model", ORANGE, "Customers renegotiate")):
        v = [keep[n][key] for n in names]
        ax.bar(pos + off, v, 0.34, color=col, label=lab)
        for a, b in zip(pos + off, v):
            ax.annotate(f"-${-b:.0f}" if b < -0.5 else f"${b:.0f}", (a, b), xytext=(0, 4 if b >= 0 else -14), textcoords="offset points", ha="center")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(pos, ["Base: long-run\nmargin 32-60%", "Old cycle returns\n(32% margin)", f"Today's share price\nis right ({gm(mu_star):.0%} margin)", "Boom holds\nthrough 2028"])
    ax.yaxis.set_major_formatter(lambda v, _: f"-${-v:.0f}" if v < 0 else f"${v:.0f}"); ax.margins(y=0.15); ax.legend(loc="upper right")
    fig.savefig(OUT / "2_worlds.png"); plt.close(fig)

    # 3. Model against options
    fig, ax = figure("Options price in far more risk than the model does", "Chance Micron is below each price in December 2028")
    g = np.linspace(250, 2000, 351)
    ax.plot(g, 100 * np.interp(g, d["grid"], d["cdf"], left=0), color=BLUE, lw=2)
    ax.plot(g, [100 * (s_known < k).mean() for k in g], color=ORANGE, lw=2)
    ax.axvline(spot, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(spot + 15, 3, f"Price now: ${spot:.0f}", color=MUTED, fontsize=10)
    ax.text(400, 30, "Options", ha="right"); ax.text(1010, 95, "Model", ha="right")
    ax.set(xlim=(250, 2000), ylim=(0, 100)); ax.xaxis.set_major_formatter("${x:,.0f}"); ax.yaxis.set_major_formatter("{x:.0f}%")
    fig.savefig(OUT / "3_options.png"); plt.close(fig)

    # 4. Margin history and simulated range
    fig, ax = figure("The simulated cycle: gross margin, past and future", "Quarterly. Shading holds 50% and 90% of 100,000 simulated paths")
    t = pd.date_range("2026-12-03", periods=25, freq="91D")
    pct = np.percentile(gm(base["x"][:, :25]), [5, 25, 50, 75, 95], axis=0) * 100
    ax.fill_between(t, pct[0], pct[4], color=BLUE, alpha=0.15, lw=0); ax.fill_between(t, pct[1], pct[3], color=BLUE, alpha=0.3, lw=0)
    ax.plot(t, pct[2], color=BLUE, lw=2); ax.plot(x.index, 100 * gm(x), color=INK, lw=2)
    peak = 100 * gm(x[:"2025-12-01"]).max()
    ax.axhline(peak, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(x.index[0], peak + 2, f"Highest before 2026: {peak:.0f}%. Micron says floors earn more than this", color=MUTED, fontsize=10)
    ax.text(t[9], pct[2][9] - 11, "Median path", ha="center"); ax.yaxis.set_major_formatter("{x:.0f}%"); ax.set_ylim(-45, 100)
    fig.savefig(OUT / "4_margin_paths.png"); plt.close(fig)

    # 5. Korea signal, 2026 held out
    fig, ax = figure("Korea's exports caught the 2026 boom, then overshot", "Micron revenue growth on a year earlier. The model saw no 2026 data")
    pc = lambda v: 100 * (np.exp(np.asarray(v) / 100) - 1)
    lab = ["Dec-Feb", "Mar-May", "Jun-Aug", "Sep-Nov"]
    for off, col, c, name in ((-0.19, "actual", BLUE, "Actual"), (0.19, "predicted", ORANGE, "Predicted from Korean chip exports")):
        ax.bar(np.arange(4) + off, pc(te[col]), 0.34, color=c, label=name)
        for i, v in enumerate(pc(te[col])):
            ax.annotate(f"{v:.0f}%", (i + off, v), xytext=(0, 4), textcoords="offset points", ha="center")
    ax.set_xticks(range(4), lab); ax.yaxis.set_major_formatter("{x:.0f}%"); ax.margins(y=0.15); ax.legend(loc="upper left")
    fig.savefig(OUT / "5_korea_2026.png"); plt.close(fig)

    lv = (300, 400, 600, 1000, 1500)
    opt = pd.DataFrame({"Chance below": [f"${k:,}" for k in lv],
                        "Options": [f"{np.interp(k, d['grid'], d['cdf']):.0%}" for k in lv],
                        "Model, long-run margin still unknown": [f"{(s_unsure < k).mean():.0%}" for k in lv],
                        "Model, long-run margin known": [f"{(s_known < k).mean():.0%}" for k in lv]})
    up = -np.log(1 - p.guide_gm)
    tri = []
    for f in (0.35, 0.5, 0.65):
        sh = base["sched"][0] / f / p.guide_rev
        tri.append({"Floor, share of today's price": f"{f:.0%}", "Implied share of output contracted": f"{sh:.0%}",
                    "Gross margin at the floor today": f"{1 - np.exp(-up + np.log(1 - sh * 0.12)) / f:.0%}"})
    sens_t = sens.assign(share_value=sens.share_value.map("${:,.0f}".format),
                         contracts_honored=sens.contracts_honored.map("{:.0f}".format),
                         contracts_after_resets=sens.contracts_after_resets.map("{:.0f}".format))
    sens_t.columns = ["Assumption", "Setting", "Share value", "Contracts honored, $/share", "After renegotiation, $/share"]
    te_t = te.assign(quarter=te.index.strftime("%Y-%m"))[["quarter", "actual", "predicted", "last_quarter_repeats"]].round(0)
    te_t.columns = ["Quarter ended", "Actual", "Predicted", "Last quarter repeats"]
    md = f"""# Results

Generated by `python -m floor.report`. Prices as of {d['asof']} (MU ${spot:.2f}). {p.n:,} paths.

## Contract value per share

{table(pd.DataFrame(rows))}

- Absolute upper limit on the floors (memory prices go to zero, everyone still pays): **${ceiling_on_value:.0f}** a share.
- Break-even: contracts are worth nothing if **{base_c['breakeven_breach']:.0%}** of floor payments are never made while Micron still honors the ceilings.
- Random-seed noise, five seeds: honored ${min(s['net'] for s in seeds):.1f}-{max(s['net'] for s in seeds):.1f}, renegotiated ${min(s['model'] for s in seeds):.1f}-{max(s['model'] for s in seeds):.1f}.
- Chance revenue falls by more than half from FY27: {(base_drop['none'] > .5).mean():.0%} without contracts, {(base_drop['honored'] > .5).mean():.0%} if honored, {(base_drop['model'] > .5).mean():.0%} if customers renegotiate.

- Contracts stop being worth anything if renegotiation leaves less than about **{even:.0%}** of the price protection.

## What customers do matters most

{table(pd.DataFrame(beh))}

Sources and arithmetic: [EVIDENCE.md](../docs/EVIDENCE.md).

**Against the October pitch.** Fall in revenue from FY2027 to FY2029, base world, median: {np.median(two_year['none']):.0%} with no contracts, {np.median(two_year['honored']):.0%} if honored, {np.median(two_year['model']):.0%} if customers renegotiate.
The pitch used 37% (priced in) and 28% (with contracts). A fall of 28% or less happens in {(two_year['honored'] <= .28).mean():.0%} of paths even when every contract is honored.

![](1_after_renegotiation.png)
![](2_worlds.png)

## What today's price needs

The average simulated value equals ${spot:.0f} when Micron's long-run gross margin is **{gm(mu_star):.0%}**.
It averaged {gm(x[:'2025-12-01'].mean()):.0%} from 2009 to 2025, and its best quarter before 2026 was {peak:.0f}%.

## Where the floor price must sit

{table(pd.DataFrame(tri))}

Contracted revenue by filing ($B): {', '.join(f'{i[:7]} {v / 1e9:.0f}' for i, v in rpo().tail(3).items())}.
The largest deals' ceiling (calendar Q2 2026 prices) is {signal.ceiling_ratio():.0%} of November 2026 prices.

## Model against options, December 2028

{table(opt)}

Options: {d['n_quotes']} quotes, at-the-money volatility {d['atm_vol']:.0%}, forward ${d['forward']:.0f}.
Option odds include a risk premium, so they overstate the real chance of a crash.

![](3_options.png)

## Does the cycle model deserve trust?

Fit: pull to average {cyc['kappa']:.3f} a quarter, momentum {cyc['phi']:.2f}, {cyc['n']} quarters.

| Test, each made with earlier data only | 80% band held the outcome |
|---|---|
| 4 quarters ahead, shocks as fitted | {raw4['inside_before']:.0%} of {raw4['n_before']} |
| 4 quarters ahead, shocks doubled | {cal4['inside_before']:.0%} of {cal4['n_before']} |
| 8 quarters ahead, shocks doubled | {cal8['inside_before']:.0%} of {cal8['n_before']} |
| **2026, either horizon, shocks doubled** | **{cal4['inside_2026']:.0%} of {cal4['n_2026']}** |

The 2026 boom was outside every band.

![](4_margin_paths.png)

## Korea signal, 2026 held out

Growth on a year earlier, 100 x log. Fitted on {hs['train_quarters']} quarters to November 2025 (correlation {hs['corr_train']:.2f}).

{table(te_t)}

Typical error {hs['rmse_korea']:.0f} points against {hs['rmse_naive']:.0f} for "last quarter repeats".

![](5_korea_2026.png)

## Do likely customers weaken with Micron?

{co['weeks']} weeks since 2019. Correlation {co['corr_all']:.2f}. In Micron's worst {co['bad_weeks']} weeks (average {co['mu_in_bad_weeks']:.0f}%),
eight likely large buyers averaged {co['buyers_in_bad_weeks']:.1f}% against {co['buyers_usual']:+.1f}% normally, and fell in {co['buyers_down_share']:.0%} of them.
Micron does not name its contract customers, so the list is a guess, and this is not fed into the model.

## What moves the answer

{table(sens_t)}
"""
    (OUT / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
