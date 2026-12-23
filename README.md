# The Price of the Floor

**What are Micron's customer contracts worth, and what happens if customers break them?**

Micron has signed 29 multi-year contracts, most with a minimum and a maximum price. The minimum works like a put option on memory prices, written by Micron's own customers. They have the most reason to renegotiate exactly when it pays.

This project simulates 100,000 memory cycles, runs each through the contracts and a cash flow model, and compares the result with Micron's options.

![](results/1_after_renegotiation.png)

## What it found (prices as of December 22, 2026)

- **The floors are worth about $34 a share if every customer pays**, roughly 4% of a $774 stock. Even if memory prices went to zero and everyone paid, today's contracts could not be worth more than about $106.
- **They are worth about $7 if customers renegotiate** the way buyers did when polysilicon prices crashed. The range is $3 (contracts reset across the industry) to $12 (the seller fights in court).
- **They cost money in a long boom.** If margins hold through 2028, the price ceilings take back more than the floors give.
- **Today's share price needs a 55% gross margin over the long run.** Micron averaged 32% from 2009 to 2025.

## How far to trust it

- Micron does not publish its floor prices. How customers would behave rests on two cases from another industry, so read the chart, not one number.
- The cycle model would have missed the 2026 boom: it fell outside every forecast band.
- The share value is a by-product with wide error. It swings from about $330 to $940 on the long-run margin alone.

Every choice is explained in [docs/DECISIONS.md](docs/DECISIONS.md), and the past cases are in [docs/EVIDENCE.md](docs/EVIDENCE.md). All numbers and charts are in [results/results.md](results/results.md).

## Run it

```bash
uv sync
uv run python -m floor.data                                    # Bank of Korea and SEC, about 40 seconds
uv run python -c "from floor import market; market.fetch()"    # share prices and options
uv run python -m floor.report                                  # results/
uv run pytest
```

Refetching options gives that day's quotes, so the options results will change.

| File | What it does |
|---|---|
| `src/floor/data.py` | Downloads memory prices and Micron's filings |
| `src/floor/model.py` | Cycle simulation, contracts, renegotiation, valuation |
| `src/floor/checks.py` | Calibration on past quarters, sensitivities |
| `src/floor/market.py` | Option-implied odds, co-movement with likely customers |
| `src/floor/signal.py` | Korean exports against Micron, with 2026 held out |

It builds on [chip-cycle](https://github.com/leherbold-rgb/chip-cycle), which found that Korean exports track Micron's revenue. This is research, not investment advice.
