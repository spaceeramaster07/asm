# Stochastic Barrier Trading & Kelly Sizing (Nifty 50)

Out-of-sample evaluation of four stochastic return models — **Biased Random Walk**, **Geometric Brownian Motion (GBM)**, **Merton Jump-Diffusion (exact MLE)**, and **GJR-GARCH(1,1)-t** — on a `+20% / −10%` barrier trade (504-day timeout) and a 100-round Kelly betting tournament on the Nifty 50 (`2007–2025`, test `2017–2025`; S&P 500 supported via `--dataset spx`).

> Originally an Applied Stochastic Models (ASM) course project (archived untouched on the [`course-submission`](../../tree/course-submission) branch). This `v2` refactor fixes key statistical flaws from the initial submission (5-year rolling drift noise, right-censoring bias, risk-free Sharpe omission, frozen jump sizes) and adds a from-scratch asymmetric **GJR-GARCH(1,1)-t** model and **Bayesian Predictive Kelly**.

---

## Key Findings (Nifty 50, Out-of-Sample `2017–2025`)

1. **Decoupling drift from volatility matters (Merton 1980):** Estimating drift on a 5-year rolling window has `±8%/yr` SE, biasing mean win-rate forecasts (`61.2%` vs `57.5%` actual) and swinging Kelly bets from `0×` to `4.2×`. Switching to an expanding-window drift cuts `GBM Half Kelly` `P(MDD > 50%)` from **92% → 56%**, lifts growth by **`+0.32%/yr`**, and cuts Full Kelly's mis-estimation cost by more than half (`3.5% → 1.59%/yr`).
2. **GJR-GARCH(1,1)-t solves volatility clustering and wins every Q2 & Q3 metric:**
   - **Daily returns (Q2):** `+0.291/day` log-likelihood over GBM and `+0.112/day` over Merton MLE (both 95% CIs exclude 0); excess kurtosis drops from `11.54 → 0.03`, `|z| > 4` drops from `0.86% → 0.00%`, lag-1 `ACF(|z|)` drops from `0.35 → 0.03`, and it **passes** both Ljung–Box (`p = 0.11`) and ARCH-LM (`p = 0.052`).
   - **Barrier forecasts (Q3):** Best 3-class log score (`-0.900`), best Brier score (`0.573` vs `0.609` GBM), closest duration (`213` vs `224` days), and closest stop-loss fills (`-10.94%` mean, `-15.20%` 1% tail).
3. **GJR-GARCH Half Kelly is the #1 barrier betting strategy (Q5):** In the 2,000-career stationary block-bootstrap world of real Nifty returns, **`GJR-GARCH Half Kelly`** achieves **`+8.48%/yr`** (`+0.34%/yr` over GBM Half Kelly, `+0.65%/yr` over old 5y-rolling GBM Half Kelly, beating `Fixed 50%` at `+8.16%`) with **48% median MDD** and **45% `P(MDD > 50%)`**.
4. **Intraday vs. close-only stops:** Real intraday execution (`High/Low/Open` gap-fill scanner) yields almost identical win rates (`57.7%` vs `57.5%`), faster exits (`215` vs `224` days), `27.3%` gap exits, and tighter stop fills (`-10.31%` vs `-12.02%` close-only).

### Visual Highlights

![Volatility clustering ACF, Nifty 50](results/plots/q2_clustering_nifty.png)

![Rolling Kelly fraction, Nifty 50](results/plots/q4_fstar_series_nifty.png)

![Bootstrap tournament leaderboard, Nifty 50](results/plots/q5_leaderboard_nifty.png)

---

## Repository Layout

| Path | Description |
|---|---|
| `barrier/models.py` | Random Walk, GBM, Merton Jump-Diffusion (exact MLE + 3σ filter), and from-scratch `GJR-GARCH(1,1)-t` with decoupled expanding drift |
| `barrier/theory.py` | Exact gambler's ruin, continuous & BGK-corrected GBM, exact daily-close Markov-chain grid solver (`1,200` cells), and stateful GARCH exit simulator |
| `barrier/diagnostics.py` | Out-of-sample predictive log-likelihood, PIT residuals, Jarque–Bera, Ljung–Box, ARCH-LM, Berkowitz LR, block-bootstrap CIs |
| `barrier/kelly.py` | Exact per-round log-growth Kelly solver (carry, borrow spread, costs), ruin cliff, and 7-point Gauss–Hermite **Bayesian Predictive Kelly** |
| `barrier/tournament.py` | Vectorized 2,000-career × 100-round sequential tournament with daily mark-to-market drawdown, margin calls, and exact daily excess-return Sharpe |
| `barrier/scanner.py` | Real-data barrier scanner (both daily-close and intraday `Open/High/Low` gap-fill modes) |
| `run_calibrate.py` … `run_tables.py` | Pipeline scripts supporting `--dataset nifty`, `--dataset spx`, or `--dataset all` |
| `tests/` | 26 automated `pytest` checks (closed forms, grid convergence, Merton MLE, causal GARCH filter, Aalen–Johansen censoring, Bayesian Kelly, Sharpe, margin calls) |
| `results/` | Full narrative in [`results/REPORT.md`](results/REPORT.md), tables in [`results/TABLES.md`](results/TABLES.md), JSON outputs, and plots |

---

## Reproduce

Requires Python 3.12+ (tested on Python 3.13):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # macOS/Linux: .venv/bin/python

# Run automated verification suite (26 tests, ~10 s)
.venv/Scripts/python -m pytest -q tests

# Reproduce Nifty 50 pipeline (pass --dataset all to include S&P 500)
.venv/Scripts/python run_calibrate.py     --dataset nifty
.venv/Scripts/python run_q1_theory.py     --dataset nifty
.venv/Scripts/python run_q2_returns.py    --dataset nifty
.venv/Scripts/python run_q3_barriers.py   --dataset nifty
.venv/Scripts/python run_q4_kelly.py      --dataset nifty
.venv/Scripts/python run_q5_tournament.py --dataset nifty
.venv/Scripts/python run_tables.py        --dataset nifty
```

Fixed deterministic seeds (`barrier/rng.py`) make every simulation reproducible. `results/cache/` (cached forecasts and Kelly lookup tables) is generated automatically and can be deleted at any time.
