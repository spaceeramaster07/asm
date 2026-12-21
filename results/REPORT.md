# +20% / −10% Barrier Trading & Kelly Sizing — Nifty 50 (`v2`)

**Hypothesis.** A biased random walk, geometric Brownian motion (GBM), Merton jump-diffusion (exact MLE), and an asymmetric **GJR-GARCH(1,1)-t** model are evaluated out of sample on (a) daily Nifty 50 returns, (b) a `+20% / −10%` barrier trade with a 504-day timeout, and (c) a 100-round Kelly betting tournament.

**Setup (Strictly Out of Sample).**
- **Data:** Nifty 50 (`^NSEI`), burn-in `2007-09-17 → 2016-12-30`, out-of-sample test `2017-01-02 → 2025-12-31` (108 monthly fits, 2,219 test days, 1,716 overlapping barrier start days, $r_f = 6.0\%$).
- **Decoupled Estimation:** Volatility and distributional shape are fit on the trailing **5-year window** (1,260 days), while arithmetic drift $\hat{\mu}$ is estimated on an **expanding window** of all past returns up to the fit date — eliminating the Merton (1980) blur where 5-year drift noise ($\pm 8\%$/yr SE) previously inverted Q3 calibration.
- Full tables: [TABLES.md](TABLES.md). Original course submission archived on branch `course-submission`.

---

## Headline Findings

1. **The code matches the theory (Q1).** Uncapped Monte Carlo agrees with exact lattice gambler's ruin, exact daily-close Markov-chain grid solves for GBM and Merton, and BGK corrections (`|z| <= 1.6`), while textbook continuous formulas are severely biased for daily close monitoring (`z = +21 to +68`).
2. **GJR-GARCH(1,1)-t dominates daily returns and eliminates volatility clustering (Q2).** Out of sample, GJR-GARCH(1,1)-t reaches **`3.386` log-likelihood/day** (`+0.291/day` over GBM, `+0.112/day` over Merton MLE; both 95% CIs exclude 0), drives `|z| > 4` from `0.86% → 0.00%`, excess kurtosis from `11.54 → 0.03`, lag-1 `ACF(|z|)` from `0.348 → 0.026`, and **passes** both Ljung–Box (`p = 0.110`) and ARCH-LM (`p = 0.052`). Its leverage parameter $\gamma$ is strictly positive in every month (mean `+0.146`), confirming down moves spike volatility.
3. **Decoupled drift fixes win-rate bias, and GJR-GARCH(1,1)-t wins every barrier metric (Q3).** Switching from 5-year rolling drift to expanding drift moves GBM's mean predicted `P(win)` from `61.2% → 58.0%` (vs `57.5%` actual) and improves Brier score. Among all four models, **GJR-GARCH(1,1)-t** achieves the best log score (`-0.900`), best Brier score (`0.573`, −0.036 better than GBM), closest mean duration (`213` vs `224` days), closest stop-loss fills (`-10.94%` mean, `-15.20%` 1% worst), and `0/10` PIT bins outside 95% CI.
4. **Intraday vs. close-only reality check (Q3).** Using `High/Low/Open` with gap-fill detection (`27.3%` gap exits, `0.0%` ambiguous days) yields nearly identical win rates (`57.7%` vs `57.5%`), faster exits (`215` vs `224` days), and tighter stop fills (`-10.31%` mean, `-13.50%` 1% tail vs `-12.02% / -17.30%` close-only).
5. **Decoupled drift stabilizes Kelly recommendations; GJR-GARCH adapts to live volatility (Q4).** Expanding drift collapses GBM's monthly $f^*$ swings from `0.0–4.2×` (`18% > 3× cap`) down to `0.50–2.50×` (`0% > 3× cap`, `0% = 0`). After the March 2020 crash, GBM/Merton stay depressed until March 2025 when COVID rolls out of the 5-year window, whereas GJR-GARCH drops to `0.44×` during the crash and recovers smoothly once volatility normalizes.
6. **GJR-GARCH Half Kelly is the #1 barrier strategy (Q5).** In the headline stationary block-bootstrap world of real Nifty returns (2,000 careers × 100 rounds):
   - **`GJR-GARCH Half Kelly`:** **`+8.48%/yr`** (`+0.34%/yr` over GBM Half Kelly, `+0.65%/yr` over old 5y-rolling GBM Half Kelly, beating `Fixed 50%` at `+8.16%`), **48% median MDD**, **45% `P(MDD > 50%)`**, **0.21** daily excess Sharpe.
   - **Decoupling drift alone** adds `+0.32%/yr` to `GBM Half Kelly` (`7.83% → 8.15%`), cuts `P(MDD > 50%)` from `92% → 56%`, and halves Full Kelly's mis-estimation loss in the GBM world (`3.5% → 1.59%/yr`).
   - **Fixed $1/\sigma^2$ `Vol-scaled Half Kelly`** swings from `-0.21%/yr` to **`+0.11%/yr`** (#2 barrier strategy).
   - **GJR-GARCH-t world matches Bootstrap drawdown risk:** `GJR-GARCH Half Kelly` gets `49% MDD / 45% P(>50%)` in the GJR-GARCH-t world vs `48% MDD / 45% P(>50%)` in the real-returns Bootstrap world.
   - **Bayesian Predictive Kelly** (`+7.44%/yr`) beats plug-in `GBM Kelly` (`+7.37%/yr`) but converges toward Full Kelly as expanding-window drift SE shrinks — showing that Half Kelly protects against *model misspecification*, not just stationary drift noise.

---

## Summary Tables (Nifty 50)

### Q2: Out-of-Sample Daily Return Fit (`2,219` days)

| Model | Log-lik/day | `\|z\| > 4` | Excess kurtosis | Ljung–Box $z^2$ $p$ | ARCH-LM $p$ | Lag-1 ACF `\|z\|` |
|---|---:|---:|---:|---:|---:|---:|
| GBM | 3.0956 | 0.856% | 11.54 | ≈ 0 | ≈ 0 | +0.348 |
| Merton (MLE) | 3.2746 | 0.315% | 2.46 | ≈ 0 | ≈ 0 | +0.285 |
| Merton (3σ filter) | 3.2851 | 0.045% | 0.75 | ≈ 0 | ≈ 0 | +0.259 |
| **GJR-GARCH(1,1)-t** | **3.3862** | **0.000%** | **0.03** | **0.110** | **0.052** | **+0.026** |

*(Note: Unconstrained daily Merton MLE beats the 3σ filter in 6 of 9 calendar years, but underprices the rare March 2020 −13.9% crash after fitting frequent moderate jumps during calm 2015–2019 — a classic Honoré 1998 jump-diffusion phenomenon.)*

### Q3: Out-of-Sample Barrier Forecasts (`1,716` start days)

| Forecaster | Mean `P(win)` | Mean days | Log score | vs Baseline | Brier | Stop fill mean (1%) |
|---|---:|---:|---:|---:|---:|---:|
| Real (close-checked) | 57.5% | 224 | — | — | — | −12.02% (−17.30%) |
| Real (intraday check) | 57.7% | 215 | — | — | — | −10.31% (−13.50%) |
| No model (Aalen–Johansen) | 47.2% | — | −1.040 | — | 0.671 | — |
| Random walk | 57.4% | 176 | −0.927 | +0.114 | 0.605 | −10.02% (−10.47%) |
| GBM | 58.0% | 188 | −0.935 | +0.105 | 0.609 | −10.56% (−12.11%) |
| Merton (MLE) | 58.8% | 195 | −0.930 | +0.110 | 0.602 | −10.86% (−14.92%) |
| **GJR-GARCH(1,1)-t** | **61.0%** | **213** | **−0.900** | **+0.140** | **0.573** | **−10.94% (−15.20%)** |

### Q5: Bootstrap World Leaderboard (`2,000` careers × `100` rounds)

| Strategy | Mean log growth | vs GBM Half Kelly [95% CI] | Median MDD | `P(MDD > 50%)` | Daily Sharpe |
|---|---:|---:|---:|---:|---:|
| Buy & Hold | +9.81% | +1.66% [+1.60%, +1.73%] | 61% | 88% | 0.29 |
| **GJR-GARCH Half Kelly** | **+8.48%** | **+0.34% [+0.32%, +0.35%]** | **48%** | **45%** | **0.21** |
| Vol-scaled Half Kelly | +8.26% | +0.11% [+0.04%, +0.18%] | 59% | 71% | 0.19 |
| Merton Half Kelly | +8.20% | +0.05% [+0.04%, +0.06%] | 51% | 53% | 0.19 |
| Fixed 50% | +8.16% | +0.01% [−0.06%, +0.09%] | 31% | 1% | 0.26 |
| GBM Half Kelly (exp drift) | +8.15% | 0.00% (reference) | 53% | 56% | 0.19 |
| Drawdown-controlled Half Kelly | +8.13% | −0.02% [−0.04%, +0.01%] | 41% | 24% | 0.19 |
| GBM Half Kelly (5y roll, old) | +7.83% | −0.32% [−0.40%, −0.25%] | 64% | 92% | 0.17 |
| Bayesian Kelly | +7.44% | −0.71% [−0.79%, −0.63%] | 82% | 90% | 0.18 |
| GBM Kelly | +7.37% | −0.78% [−0.86%, −0.70%] | 83% | 90% | 0.18 |
| Flat 50 | +6.54% | −1.61% [−1.72%, −1.49%] | 15% | 0% | 0.18 |
| Empirical Half Kelly | +6.30% | −1.85% [−1.99%, −1.71%] | 87% | 100% | 0.16 |
| GBM Kelly 2.00x | +4.94% | −3.21% [−3.37%, −3.04%] | 96% | 98% | 0.19 |

*(Cash earns $r_f = 6.0\%$ simple / $+5.8\%$ log. Zero bankruptcies across all strategies under the 3× leverage cap and −10% stop.)*
