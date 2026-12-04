# token-radar-v3

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/sina22331/token-radar-v3/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/sina22331/token-radar-v3/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Token Radar v3 (radar-5) reads a sealed DefiLlama snapshot (758 protocols, 40 on the watchlist), ranks 226 protocols that record no token by expected implied value — fitted market cap times 12-month launch odds — and gives every one a farm plan costed across three capital tiers ($100 / $1,000 / $10,000) with a FARM / HOLD verdict on net dollars per hour. The value curve is a Huber-robust ridge regression of log market cap on log TVL with category intercepts, fitted on the 94 priced protocols in launch-like categories with its penalty chosen by 5-fold cross-validation; launch odds come from a logistic survival model on age, size, category token rate and growth, also penalty-selected by CV on Brier score. Both halves are checked on held-out folds, a walk-forward split and a placebo run, with 100 bootstrap resamples behind every row's P10–P90 band — and all 758 protocols are accounted for in the dashboard's ledger, none dropped silently.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input snapshot.json
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
