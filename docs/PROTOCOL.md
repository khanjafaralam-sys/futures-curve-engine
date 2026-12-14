# Research protocol (written and committed before the first backtest run)

**Question.** Do factor-neutral US Treasury butterflies mean-revert enough to pay realistic trading costs?

**Data.** Official Treasury par yields, 2006-02-09 (30y reissue) onwards. Financing is EFFR before April 2018, SOFR after.

**Instruments.** Flies built from the 2y, 5y, 10y and 30y points only, because those map to liquid futures (ZT, ZF, ZN, ZB):
2-5-10, 2-5-30, 2-10-30, 5-10-30.

**Methods compared**
1. `static`: 50/50 DV01 wings, no filter (baseline)
2. `pca`: wings neutral to rolling PC1 and PC2 (750 days, refit every 21), with an AR(1) half-life filter
3. `kalman`: wings from a Kalman filter regression, same half-life filter

**Grid (fixed).** lookback {60, 120, 250} x entry z {1.5, 2.0, 2.5} x exit z {0.0, 0.5} = 18 per method, 54 trials in total.

**Timing.** Signal uses the close of day t. The trade is done at the close of day t+1. First P&L is day t+2.

**Costs.** Half a tick plus fees per leg per trade, converted to bp of DV01, plus a quarterly roll charge.

**Selection.** Each January, pick the configuration with the best trailing three-year net Sharpe. Report only the following year.

**Headline number.** Walk-forward net Sharpe of `pca`, whatever it turns out to be.

**Significance.** Block bootstrap interval, deflated Sharpe ratio with all 54 trials, probability of backtest overfitting (CSCV, 16 blocks).

Any change made after seeing results must be listed in the README under "Changes after the first run".
