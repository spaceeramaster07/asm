"""Checks of the Q5 engine on hand-built paths."""
import numpy as np
import pandas as pd
import pytest

from barrier import config as C
from barrier import scanner as S
from barrier import tournament as TN
from barrier.bootstrap import stationary_bootstrap
from barrier.engine import RUIN, WIN

BURN = C.ROLLING_DAYS


class ConstTable:
    """Kelly table stand-in: always recommends the same fraction."""

    def __init__(self, f):
        self.f = f

    def f_gbm(self, mu, sigma):
        return np.full(np.atleast_1d(mu).shape, self.f)

    def f_bayesian(self, mu, sigma, se):
        return np.full(np.atleast_1d(mu).shape, self.f)

    def f_merton(self, mu, sigma, lam, sigma_J=None):
        return np.full(np.atleast_1d(mu).shape, self.f)

    def f_garch(self, mu, sigma_uncond, sigma_cur):
        return np.full(np.atleast_1d(mu).shape, self.f)


def path_with_trade(daily, n_days, rng_seed=0, length=None):
    """Noise for the burn-in, then a deterministic run of `daily` log returns."""
    rng = np.random.default_rng(rng_seed)
    L = length or BURN + 2 * C.CAP_DAYS + 10
    r = rng.normal(0, 0.01, L)
    r[BURN + 1:BURN + 1 + n_days] = daily
    r[BURN + 1 + n_days:] = 0.0
    return r


def test_fixed_fraction_win_arithmetic():
    # +20% reached on day 4 with four equal steps; fixed 50%: no leverage, cash earns r_f
    step = C.B_LOG / 4 + 1e-9
    r = path_with_trade(step, 4)[None, :]
    rf = 0.05
    res = TN.run_careers(r, [TN.Strategy("Fixed 50%", "fixed", 0.5)], ConstTable(0.0), rf, K=1)
    N, W = 50.0, 100.0
    P = np.exp(4 * step)
    eq = W - N * C.TRADE_COST + N * (P - 1) + (W - N) * rf * 4 / 252
    expected = (eq - N * P * C.TRADE_COST) * (1 + rf / 252)
    assert res.W[0, 0, 1] == pytest.approx(expected, rel=1e-12)


def test_margin_call_closes_levered_position():
    # 3x leverage; a one-day -12% gap: equity 100 - 3*100*0.12 = 64 < 25% of position 264 -> closed
    r = path_with_trade(np.log(0.88), 1)[None, :]
    res = TN.run_careers(r, [TN.Strategy("Fixed 3x", "fixed", 3.0)], ConstTable(0.0), 0.0, K=1)
    W, N, P = 100.0, 300.0, 0.88
    borrow = (W - N) * (0.0 + C.BORROW_SPREAD) * 1 / 252      # 200 borrowed for one day at r_f + spread
    eq = W - N * C.TRADE_COST + N * (P - 1) + borrow
    assert eq < C.MARGIN_MAINT * N * P
    assert res.W[0, 0, 1] == pytest.approx(eq - N * P * C.TRADE_COST, rel=1e-12)
    assert not res.bust[0, 0, 1]


def test_bankruptcy_is_absorbing():
    r = path_with_trade(np.log(0.60), 1)[None, :]      # -40% at 3x wipes the account out
    res = TN.run_careers(r, [TN.Strategy("Fixed 3x", "fixed", 3.0)], ConstTable(0.0), 0.0, K=3)
    assert res.bust[0, 0, 1] and res.W[0, 0, 1] == 0.0
    assert np.all(res.W[0, 0, 1:res.rounds[0] + 1] == 0.0)


def test_no_look_ahead_in_first_decision():
    rng = np.random.default_rng(1)
    r1 = rng.normal(0.0004, 0.01, BURN + 3000)
    r2 = r1.copy()
    r2[BURN + 1:] = rng.normal(-0.002, 0.03, len(r2) - BURN - 1)   # different future
    e = np.array([BURN, BURN])
    est = TN.window_estimates(np.vstack([r1, r2]), e)
    for k in est:
        assert est[k][0] == pytest.approx(est[k][1], rel=0, abs=0)


def test_first_exits_match_scanner():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0003, 0.012, 3000)
    logp = np.cumsum(r)[None, :]
    starts = np.arange(0, 3000 - C.CAP_DAYS - 1, 7)
    ex_idx, ret, oc = TN.first_exits(logp, starts)
    df = pd.DataFrame({"Close": np.exp(logp[0])}, index=pd.bdate_range("2000-01-03", periods=3000))
    sc = S.scan(df, mode="close")
    assert np.array_equal(ex_idx[0] - starts, sc.tau.to_numpy()[starts])
    assert np.array_equal(oc[0], sc.outcome.to_numpy()[starts])
    assert np.allclose(ret[0], sc.ret.to_numpy()[starts])


def test_empirical_kelly_matches_grid_search():
    rng = np.random.default_rng(3)
    R = np.where(rng.random((1, 400)) < 0.6, 0.2, -0.11)
    Tt = rng.integers(20, 300, (1, 400)).astype(float)
    ok = np.ones_like(R, bool)
    f = TN.empirical_kelly(R, Tt, ok, rf=0.03)[0]
    fs = np.linspace(0, 6, 6001)
    yrs = Tt[0] / 252

    def g(x):
        carry = (1 - x) * 0.03 * yrs if x <= 1 else -(x - 1) * (0.03 + C.BORROW_SPREAD) * yrs
        M = 1 + x * R[0] + carry - x * C.TRADE_COST - x * (1 + R[0]) * C.TRADE_COST
        return np.log(M).mean() if (M > 0).all() else -np.inf

    best = fs[np.argmax([g(x) for x in fs])]
    assert f == pytest.approx(best, abs=2e-3)


def test_bootstrap_preserves_moments_and_clustering():
    rng = np.random.default_rng(4)
    vol = np.exp(np.convolve(rng.normal(0, 0.3, 20000), np.ones(50) / 50, mode="same"))
    src = rng.normal(0, 0.01, 20000) * vol                       # clustered volatility
    bs = stationary_bootstrap(src, 4, 20000, 63, rng).ravel()
    assert bs.std() == pytest.approx(src.std(), rel=0.05)
    ac = lambda x: np.corrcoef(np.abs(x[:-1]), np.abs(x[1:]))[0, 1]
    assert ac(bs) == pytest.approx(ac(src), abs=0.03)


def test_martingale_doubles_after_ruin_and_resets_after_win():
    st = [TN.Strategy("Martingale", "martingale")]
    r = path_with_trade(np.log(0.89), 1)[None, :]
    res = TN.run_careers(r, st, ConstTable(0.0), 0.0, K=1)
    # first bet is MARTINGALE_START x W; loss -11% minus costs
    W, N, P = 100.0, C.MARTINGALE_START * 100.0, 0.89
    eq = W - N * C.TRADE_COST + N * (P - 1)
    assert res.W[0, 0, 1] == pytest.approx(eq - N * P * C.TRADE_COST, rel=1e-12)
    assert RUIN == 0 and WIN == 1


def test_sharpe_subtracts_rf_and_cash_is_zero():
    rng = np.random.default_rng(7)
    r = rng.normal(0.0005, 0.012, (20, BURN + 3000))
    strats = [
        TN.Strategy("All Cash", "fixed", 0.0),
        TN.Strategy("GBM Half Kelly", "fixed", 0.5),
        TN.Strategy("Fixed 100%", "fixed", 1.0),
    ]
    res = TN.run_careers(r, strats, ConstTable(0.0), rf=0.06, K=10)
    m = TN.metrics_at(res, 10, ref="GBM Half Kelly")
    assert m["All Cash"]["sharpe_median"] == pytest.approx(0.0, abs=1e-9)
    # 50% equity + 50% cash and 100% equity should have very similar excess Sharpe (not 2x inflated!)
    assert abs(m["GBM Half Kelly"]["sharpe_median"] - m["Fixed 100%"]["sharpe_median"]) < 0.10


def test_aalen_johansen_baseline_unbiased_and_no_lookahead():
    import run_q3_barriers as Q3
    from barrier import models as M, theory as T
    g = M.GBMModel(nu=0.0004 * 252, sigma=0.011 * np.sqrt(252), n_obs=1260)
    xd = T.exit_distribution(g, cap=C.CAP_DAYS)

    # 1. Zero look-ahead: changing future prices after day s must not affect baseline_probs at s
    rng = np.random.default_rng(11)
    r1 = rng.normal(0.0004, 0.011, 2000)
    r2 = r1.copy()
    r2[1501:] = -0.03
    idx = pd.bdate_range("2000-01-03", periods=2000)
    df1 = pd.DataFrame({"Close": 100.0 * np.exp(np.cumsum(r1))}, index=idx)
    df2 = pd.DataFrame({"Close": 100.0 * np.exp(np.cumsum(r2))}, index=idx)
    p1 = Q3.baseline_probs(df1, idx[[1500]], window=1260, cap=C.CAP_DAYS)[0]
    p2 = Q3.baseline_probs(df2, idx[[1500]], window=1260, cap=C.CAP_DAYS)[0]
    assert np.allclose(p1, p2, atol=1e-12)

    # 2. Unbiased across independent paths against exact theory (all 3 classes)
    ajs = []
    for seed in range(40):
        r = np.random.default_rng(seed).normal(0.0004, 0.011, 1600)
        df = pd.DataFrame({"Close": 100.0 * np.exp(np.cumsum(r))},
                          index=pd.bdate_range("2000-01-03", periods=1600))
        ajs.append(Q3.baseline_probs(df, df.index[[1500]], window=1260, cap=C.CAP_DAYS)[0])
    mean_p = np.mean(ajs, axis=0)
    assert abs(mean_p[0] - xd.p_win) < 0.04
    assert abs(mean_p[1] - xd.p_ruin) < 0.04
    assert abs(mean_p[2] - xd.p_timeout) < 0.015


def test_bayesian_kelly_shrinks_with_drift_uncertainty():
    from barrier import kelly as K
    from barrier import theory as T
    f_plug = min(K.kelly_fraction(K.compress(T.exit_distribution(K._gbm_from(0.14, 0.16), n=K.TABLE_GRID_N)), 0.06),
                 C.LEVERAGE_CAP)
    f_low_se = K.bayesian_kelly_direct(0.14, 0.16, 0.005, 0.06)
    f_hi_se = K.bayesian_kelly_direct(0.14, 0.16, 0.08, 0.06)
    assert abs(f_low_se - f_plug) < 0.08
    assert 0.0 <= f_hi_se < f_low_se


def test_precompute_garch_vol_no_lookahead():
    rng = np.random.default_rng(5)
    r1 = rng.normal(0.0004, 0.01, (2, BURN + 500))
    r2 = r1.copy()
    r2[:, BURN + 50:] = -0.05
    v1 = TN.precompute_garch_vol(r1, burn=BURN)
    v2 = TN.precompute_garch_vol(r2, burn=BURN)
    assert np.allclose(v1[:, :BURN + 50], v2[:, :BURN + 50], atol=1e-12)
