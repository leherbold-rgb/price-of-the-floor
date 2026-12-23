# Decisions that affect the results

Each entry says what was chosen, why, and how much it matters. Dollar effects are per share and come from [results.md](../results/results.md).

1. **One driver: the log markup, ln(revenue / cost of revenue).** It is gross margin in another form. It has no long-run trend, and Micron describes its floors in margin terms. Memory prices are then markup x unit cost.
2. **Memory prices: Bank of Korea export price indices for DRAM and flash, US dollar basis.** Quality-adjusted, monthly, to November 2026. Weighted 76/24, Micron's FY2026 revenue mix. Used for the unit cost trend and the ceiling, not for the cycle itself.
3. **Unit costs fall 9.3% a year.** Measured as the memory price index less Micron's markup, 2012-2026.
4. **Contracted revenue: $172B, all treated as banded contracts.** Micron says this figure uses committed volumes at minimum prices and leaves out agreements with no set price. It may include some fixed-price annual deals, and it misses unpriced contracts. A quarter is due in the first year. That split was reported for September and in one secondary report for December. The rest is spread evenly to about February 2031.
5. **Floor price: anywhere from 35% to 65% of today's price.** Micron has not published it. The low end comes from its statement that floor margins beat any past peak (61%). The high end comes from the share of output it says is contracted. *Matters a lot: $22 to $44 if honored.*
6. **Ceiling: 76% to 100% of today's price.** The largest deals are reported to be capped at calendar Q2 2026 prices, which is 76% of November 2026. Newer deals are higher.
7. **Long-run margin: each path draws one between 32% and 60%.** 32% is the 2009-2025 average. 60% is what the October pitch assumed. *The biggest driver of share value, and a judgment.*
8. **Cycle: margins pulled toward the long-run level, with momentum.** Fitted on 67 quarters, with uncertainty in both numbers. Shocks are resampled from history. Margins cannot fall below early 2023's -33%.
9. **Shocks are 1.2x the fitted size.** Forecasts made with only past data were overconfident: an 80% band held the outcome about half the time. Doubling the shocks a forecaster would have fitted then fixed it. Today's fit already includes 2023 and 2026, so matching that size takes 1.2x. This was tuned on the same history it is judged on.
10. **Customers renegotiate; they do not vanish.** Each customer forces a permanent reset once the market price is some amount below its floor, drawn from 0% to 41%. After that the contract keeps 21% to 43% of its price protection. Both ranges come from polysilicon, the closest past case found ([EVIDENCE.md](EVIDENCE.md)). *This matters most: $3 at the low end, $12 at the high end, $34 if nobody renegotiates.* The first version had customers leave for good after a guessed level of pain. It is still in the code as `response="walk"`.
11. **A reset weakens the ceiling as much as the floor, and customers keep their deposits.** Both are simplifications. A customer that kept its price cap would leave Micron worse off.
12. **Customer deposits ($26.7B, $23 a share) count as money owed.** They are inside reported cash but must be repaid. Discounted at 5% to mid-2030. The October DCF counted the $12.9B held then as Micron's own cash, about $11 a share.
13. **Valuation: 9% discount rate and 3% terminal growth, from the pitch.** Terminal value uses a mid-cycle year. Cost of revenue grows 10.5% a year, its rate since 2009, fading to 3%. Capex rises with recent margins. Tax is 15%.
14. **First simulated quarter is Micron's guidance:** $68B at 87% gross margin.
15. **Options: December 2028 expiry, Yahoo quotes from 2026-12-22, strikes of $200 and up.** American exercise and dividends are ignored. Results are risk-neutral odds, not forecasts.
16. **Korea test uses all chips, not just memory.** UN Comtrade has no 2026 memory data yet. It is a same-quarter estimate, not a forecast, on four quarters.
17. **"Likely large buyers" is a guess:** MSFT, GOOGL, AMZN, META, ORCL, AAPL, NVDA and DELL. Micron does not name contract customers. Descriptive only, not in the model.

Left out: satellites, share buybacks, delayed purchases, and any link between customers' health and renegotiation.
