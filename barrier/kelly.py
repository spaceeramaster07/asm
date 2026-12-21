"""Kelly sizing for one round of the barrier game.

A round puts notional f*W into the index at entry and leaves (1-f)*W in cash; it is held until the
barrier exit (or the cap). Per round, wealth is multiplied by

    M(f) = 1 + f R + carry(f, T) - f c - f (1 + R) c
    carry = (1 - f) r_f T/252            if f <= 1  (cash earns r_f)
          = -(f - 1)(r_f + s) T/252      if f > 1   (borrowing costs r_f + spread s)

with R the exit return, T the exit day and c the one-way trading cost. Kelly maximises
g(f) = E[ln M(f)]; growth per year is (g + ln(1 + r_f/252)) / ((E[T] + 1)/252), the +1 being the
cash day between an exit and the next entry.

Outcomes with probability below PROB_FLOOR per trade are ignored: under log utility any
positive-probability wipe-out gives g = -inf, and the grid's open-ended overshoot bin would otherwise
decide the answer. The ruin cliff (smallest f that a 1-in-a-million loss would wipe out) is reported
separately.
"""
from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from . import config as C
from . import theory as T
from .models import GBMModel, MertonModel

PROB_FLOOR = 1e-9
CLIFF_PROB = 1e-6
DAY_BIN = 10                     # exit days are grouped in 10-day bins for speed (carry is ~linear)


@dataclass
class Outcomes:
    """Compressed (R, T, prob) sample of one round."""
    R: np.ndarray
    T: np.ndarray
    p: np.ndarray
    outcome: np.ndarray

    @property
    def mean_T(self) -> float:
        return float((self.p * self.T).sum())


def compress(xd, floor: float = PROB_FLOOR) -> Outcomes:
    """Outcomes sample of an ExitDistribution (a predict.Forecast already carries one)."""
    if hasattr(xd, "compressed"):
        return xd.compressed
    keep = xd.prob >= floor
    day, lr, pr = xd.day[keep], xd.log_ret[keep], xd.prob[keep]
    oc = xd.outcome[keep]
    dbin = (day - 1) // DAY_BIN
    key = np.stack([oc.astype(np.int64), dbin, np.round(lr * 1e6).astype(np.int64)], axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    p = np.bincount(inv, weights=pr)
    Tm = np.bincount(inv, weights=pr * day) / p
    R = np.expm1(uniq[:, 2] / 1e6)
    return Outcomes(R=R, T=Tm, p=p / p.sum(), outcome=uniq[:, 0].astype(np.int8))


def multiplier(o: Outcomes, f: float, rf: float, spread: float = C.BORROW_SPREAD,
               cost: float = C.TRADE_COST) -> np.ndarray:
    yrs = o.T / C.TRADING_DAYS
    carry = (1 - f) * rf * yrs if f <= 1 else -(f - 1) * (rf + spread) * yrs
    return 1 + f * o.R + carry - f * cost - f * (1 + o.R) * cost


def growth(o: Outcomes, f: float, rf: float, **kw) -> float:
    """Expected log growth per round, g(f)."""
    m = multiplier(o, f, rf, **kw)
    return float((o.p * np.log(m)).sum()) if (m > 0).all() else -np.inf


def growth_per_year(o: Outcomes, f: float, rf: float, **kw) -> float:
    g = growth(o, f, rf, **kw)
    return (g + np.log1p(rf / C.TRADING_DAYS)) * C.TRADING_DAYS / (o.mean_T + 1)


def growth_curve(o: Outcomes, fs, rf: float, **kw) -> np.ndarray:
    return np.array([growth_per_year(o, f, rf, **kw) for f in fs])


def feasible_fmax(R, T, rf: float, spread: float = C.BORROW_SPREAD, cost: float = C.TRADE_COST,
                  axis=None):
    """Largest f with M(f) > 0 for every outcome (the wipe-out edge).

    For f <= 1, M > 0 whenever R > -1. For f > 1, M(f) = 1 + (r_f+s) y + f k with
    k = R - (r_f+s) y - c (2 + R), so outcomes with k < 0 bound f by (1 + (r_f+s) y) / -k."""
    y = np.asarray(T) / C.TRADING_DAYS
    k = np.asarray(R) - (rf + spread) * y - cost * (2 + np.asarray(R))
    with np.errstate(divide="ignore"):
        lim = np.where(k < 0, (1 + (rf + spread) * y) / -np.where(k < 0, k, -1.0), np.inf)
    return np.maximum(np.min(lim, axis=axis), 1.0)


def kelly_fraction(o: Outcomes, rf: float, fmax: float = C.F_GRID_MAX, tol: float = 1e-3, **kw) -> float:
    """argmax_f g(f) on [0, min(fmax, wipe-out edge)] by golden-section search.

    g is concave and finite below the wipe-out edge, so the search is restricted to that range
    (otherwise it can converge onto the edge and step past it into g = -inf)."""
    gr = (np.sqrt(5) - 1) / 2
    lo, hi = 0.0, float(min(fmax, feasible_fmax(o.R, o.T, rf, **kw) * (1 - 1e-9)))
    g = lambda f: growth(o, f, rf, **kw)
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    g1, g2 = g(x1), g(x2)
    while hi - lo > tol:
        if g1 >= g2:
            hi, x2, g2 = x2, x1, g1
            x1 = hi - gr * (hi - lo)
            g1 = g(x1)
        else:
            lo, x1, g1 = x1, x2, g2
            x2 = lo + gr * (hi - lo)
            g2 = g(x2)
    f = 0.5 * (lo + hi)
    return 0.0 if g(0.0) >= g(f) else float(f)


def cash_breakeven(o: Outcomes, rf: float, f_star: float, fmax: float = 4 * C.F_GRID_MAX,
                   **kw) -> float | None:
    """Smallest f > f* whose growth falls back to the all-cash growth (None if beyond fmax)."""
    g0 = growth(o, 0.0, rf, **kw)
    fs = np.arange(max(f_star, 0.0) + 0.01, fmax, 0.01)
    for f in fs:
        if growth(o, f, rf, **kw) <= g0:
            return float(f)
    return None


def ruin_cliff(xd: T.ExitDistribution, prob: float = CLIFF_PROB) -> float:
    """Leverage at which the worst loss with probability >= `prob` per trade wipes out the account."""
    r, p = xd.ret_ruin()
    pr = p * xd.p_ruin
    o = np.argsort(r)
    tail = np.cumsum(pr[o])
    worst = r[o][np.searchsorted(tail, prob)]
    return float(1 / -worst) if worst < 0 else np.inf


def swap_ruin_fills(xd: T.ExitDistribution, fills: np.ndarray) -> Outcomes:
    """Same exit timing and outcome probabilities, but stopped trades lose according to `fills`
    (an empirical sample of simple returns) instead of the model's overshoot distribution."""
    o = compress(xd)
    ruin = o.outcome == T.RUIN
    vals, cnt = np.unique(np.round(fills, 4), return_counts=True)
    q = cnt / cnt.sum()
    R = np.concatenate([o.R[~ruin], np.repeat(vals[None, :], ruin.sum(), 0).ravel()])
    Tm = np.concatenate([o.T[~ruin], np.repeat(o.T[ruin], len(vals))])
    p = np.concatenate([o.p[~ruin], (o.p[ruin][:, None] * q[None, :]).ravel()])
    oc = np.concatenate([o.outcome[~ruin], np.full(ruin.sum() * len(vals), T.RUIN, np.int8)])
    return Outcomes(R=R, T=Tm, p=p, outcome=oc)


# ------------------------------------------------------------------ lookup tables for Q5 traders
MU_AXIS = np.round(np.arange(-0.15, 0.4001, 0.025), 4)       # 23 pts
SIGMA_AXIS = np.round(np.arange(0.06, 0.4601, 0.02), 4)      # 21 pts
LAM_AXIS = np.array([0.0, 3.0, 8.0, 16.0, 30.0])             # 5 pts (0 = GBM limit)
SIGMA_J_AXIS = np.array([0.015, 0.030, 0.050])               # 3 pts (rolling jump scale, no train freeze)
GARCH_RATIO_AXIS = np.array([0.6, 0.85, 1.0, 1.3, 1.8, 2.5]) # sigma_cur / sigma_uncond
F_CURVE_GRID = np.round(np.arange(0.0, C.LEVERAGE_CAP + 1e-9, 0.05), 4)  # 61 pts for Bayesian Kelly
TABLE_GRID_N = 450

# 7-point Gauss-Hermite nodes/weights for E_mu[g(f | mu, sigma)] with mu ~ N(mu_hat, se^2)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
_GH_Z = np.sqrt(2.0) * _GH_X
_GH_W = _GH_W / np.sqrt(np.pi)


def _gbm_from(mu, sigma):
    return GBMModel(nu=mu - 0.5 * sigma ** 2, sigma=sigma, n_obs=C.ROLLING_DAYS)


def merton_from(mu, sigma, lam, mu_J, sigma_J):
    """Merton model with total annual arithmetic drift `mu` and total daily variance sigma^2 dt
    (moment-matched like MertonModel.calibrate), for given jump intensity and jump sizes."""
    if lam <= 1e-9:
        return _gbm_from(mu, sigma)
    dt = C.DT
    var_d = sigma ** 2 * dt - lam * dt * (mu_J ** 2 + sigma_J ** 2)
    if var_d <= 0:
        return None
    sigma_d = np.sqrt(var_d / dt)
    nu = mu - 0.5 * sigma ** 2
    nu_d = nu - lam * mu_J
    return MertonModel(nu_d=nu_d, sigma_d=sigma_d, lam=lam, mu_J=mu_J, sigma_J=sigma_J)


def _table_solve(model):
    if model is None:
        return None
    return compress(T.exit_distribution(model, n=TABLE_GRID_N))


def _solve_gbm_row(args):
    mu, sigma, rf = args
    o = _table_solve(_gbm_from(mu, sigma))
    f_star = kelly_fraction(o, rf)
    # per-round log growth on F_CURVE_GRID (used for fast exact Bayesian Predictive Kelly)
    curve = np.array([growth(o, float(f), rf) for f in F_CURVE_GRID])
    return f_star, curve


def _solve_merton_pt(args):
    mu, sigma, lam, sigma_J, rf = args
    # Mild negative jump skew (-0.35 * sigma_J) typical of equity crashes; zero training-set freeze
    m = merton_from(mu, sigma, lam, -0.35 * sigma_J, sigma_J)
    if m is None:
        return np.nan
    return kelly_fraction(_table_solve(m), rf)


def _solve_garch_pt(args):
    from .models import GJRGARCHModel
    from .rng import rng_for
    mu, sigma_u, ratio, rf, idx = args
    alpha, gamma, beta, df = 0.03, 0.12, 0.87, 6.5
    pers = alpha + 0.5 * gamma + beta
    h_u = (sigma_u ** 2) * C.DT
    omega = max((1.0 - pers) * h_u, 1e-9)
    h_cur = ((sigma_u * ratio) ** 2) * C.DT
    mean_d = (mu - 0.5 * sigma_u ** 2) * C.DT
    gm = GJRGARCHModel(mean_d=mean_d, omega=omega, alpha=alpha, gamma=gamma, beta=beta,
                       df=df, h_next=h_cur)
    xd = gm.simulate_exit_distribution(cap=C.CAP_DAYS, n_paths=12_000, rng=rng_for("garch_tab", idx))
    return kelly_fraction(compress(xd), rf)


def bayesian_kelly_direct(mu: float, sigma: float, se: float, rf: float,
                          f_grid: np.ndarray = F_CURVE_GRID) -> float:
    """Exact Bayesian / Predictive Kelly via 7-point Gauss-Hermite integration over mu ~ N(mu, se^2).
    Maximizes E_{mu|data}[ E[ln M(f) | mu, sigma] ] without arbitrary Half-Kelly multipliers."""
    g_acc = np.zeros(len(f_grid))
    for z, w in zip(_GH_Z, _GH_W):
        m_j = _gbm_from(mu + z * se, sigma)
        o_j = compress(T.exit_distribution(m_j, n=TABLE_GRID_N))
        g_j = np.array([growth(o_j, float(f), rf) for f in f_grid])
        g_acc += w * np.where(np.isfinite(g_j), g_j, -1e6)
    k = int(np.argmax(g_acc))
    if 0 < k < len(f_grid) - 1:
        y0, y1, y2 = g_acc[k - 1], g_acc[k], g_acc[k + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:
            shift = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
            return float(np.clip(f_grid[k] + shift * (f_grid[1] - f_grid[0]), 0.0, f_grid[-1]))
    return float(f_grid[k])


@dataclass
class KellyTable:
    """Fast Kelly lookup tables for Q5:
      - f_gbm(mu, sigma)                    : GBM plug-in Kelly
      - f_bayesian(mu, sigma, se)           : Gauss-Hermite Bayesian Predictive Kelly
      - f_merton(mu, sigma, lam, sigma_J)   : rolling Merton Kelly (no frozen train jump sizes)
      - f_garch(mu, sigma_uncond, sigma_cur): GJR-GARCH(1,1)-t Kelly"""
    rf: float
    gbm: np.ndarray            # (mu, sigma)
    gbm_curves: np.ndarray     # (mu, sigma, F_CURVE_GRID)
    merton: np.ndarray         # (mu, sigma, lam, sigma_J)
    garch: np.ndarray          # (mu, sigma_u, ratio)

    def __post_init__(self):
        self._g = RegularGridInterpolator((MU_AXIS, SIGMA_AXIS), self.gbm, bounds_error=False,
                                          fill_value=None)
        gc = np.where(np.isfinite(self.gbm_curves), self.gbm_curves, -1e6)
        self._gc = RegularGridInterpolator((MU_AXIS, SIGMA_AXIS), gc, bounds_error=False,
                                           fill_value=None)
        mer = self.merton.copy()
        bad = np.isnan(mer)
        mer[bad] = np.broadcast_to(self.gbm[:, :, None, None], mer.shape)[bad]
        self._m = RegularGridInterpolator((MU_AXIS, SIGMA_AXIS, LAM_AXIS, SIGMA_J_AXIS), mer,
                                          bounds_error=False, fill_value=None)
        self._ga = RegularGridInterpolator((MU_AXIS, SIGMA_AXIS, GARCH_RATIO_AXIS), self.garch,
                                           bounds_error=False, fill_value=None)

    @staticmethod
    def _clip(x, axis):
        return np.clip(x, axis[0], axis[-1])

    def f_gbm(self, mu, sigma) -> np.ndarray:
        pts = np.column_stack([self._clip(np.atleast_1d(mu), MU_AXIS),
                               self._clip(np.atleast_1d(sigma), SIGMA_AXIS)])
        return np.maximum(self._g(pts), 0.0)

    def f_bayesian(self, mu, sigma, se) -> np.ndarray:
        """Vectorized Bayesian Predictive Kelly via 7-point Gauss-Hermite quadrature over mu."""
        mu_a = np.atleast_1d(np.asarray(mu, float))
        sg_a = self._clip(np.atleast_1d(np.asarray(sigma, float)), SIGMA_AXIS)
        se_a = np.atleast_1d(np.asarray(se, float))
        g_acc = np.zeros((len(mu_a), len(F_CURVE_GRID)))
        for z, w in zip(_GH_Z, _GH_W):
            pts = np.column_stack([self._clip(mu_a + z * se_a, MU_AXIS), sg_a])
            g_acc += w * self._gc(pts)
        idx = np.argmax(g_acc, axis=1)
        f = F_CURVE_GRID[idx].copy()
        # Parabolic sub-grid refinement for interior maxima
        inner = (idx > 0) & (idx < len(F_CURVE_GRID) - 1)
        if inner.any():
            r = np.nonzero(inner)[0]
            k = idx[inner]
            y0, y1, y2 = g_acc[r, k - 1], g_acc[r, k], g_acc[r, k + 1]
            denom = y0 - 2.0 * y1 + y2
            ok = denom < -1e-12
            shift = np.where(ok, np.clip(0.5 * (y0 - y2) / np.where(ok, denom, -1.0), -0.5, 0.5), 0.0)
            f[inner] = np.clip(f[inner] + shift * (F_CURVE_GRID[1] - F_CURVE_GRID[0]), 0.0, F_CURVE_GRID[-1])
        return np.maximum(f, 0.0)

    def f_merton(self, mu, sigma, lam, sigma_J=None) -> np.ndarray:
        mu_a = self._clip(np.atleast_1d(mu), MU_AXIS)
        sg_a = self._clip(np.atleast_1d(sigma), SIGMA_AXIS)
        la_a = self._clip(np.atleast_1d(lam), LAM_AXIS)
        sj_a = np.full_like(mu_a, 0.025) if sigma_J is None else self._clip(np.atleast_1d(sigma_J), SIGMA_J_AXIS)
        pts = np.column_stack([mu_a, sg_a, la_a, sj_a])
        return np.maximum(self._m(pts), 0.0)

    def f_garch(self, mu, sigma_uncond, sigma_cur) -> np.ndarray:
        mu_a = self._clip(np.atleast_1d(mu), MU_AXIS)
        su_a = self._clip(np.atleast_1d(sigma_uncond), SIGMA_AXIS)
        rat = self._clip(np.atleast_1d(sigma_cur) / np.maximum(np.atleast_1d(sigma_uncond), 1e-4),
                         GARCH_RATIO_AXIS)
        pts = np.column_stack([mu_a, su_a, rat])
        return np.maximum(self._ga(pts), 0.0)


def build_kelly_table(rf: float, workers: int = 8) -> KellyTable:
    gbm_jobs = [(float(m), float(s), rf) for m in MU_AXIS for s in SIGMA_AXIS]
    mer_jobs = [(float(m), float(s), float(l), float(sj), rf)
                for m in MU_AXIS for s in SIGMA_AXIS for l in LAM_AXIS[1:] for sj in SIGMA_J_AXIS]
    # Coarser mu/sigma grid for GARCH MC table, then interpolated onto (MU_AXIS, SIGMA_AXIS)
    ga_mu = MU_AXIS[::2]      # 12 pts
    ga_sg = SIGMA_AXIS[::2]   # 11 pts
    ga_jobs = [(float(m), float(s), float(r), rf, idx)
               for idx, (m, s, r) in enumerate(
                   (m, s, r) for m in ga_mu for s in ga_sg for r in GARCH_RATIO_AXIS)]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        g_res = list(ex.map(_solve_gbm_row, gbm_jobs, chunksize=8))
        m_res = list(ex.map(_solve_merton_pt, mer_jobs, chunksize=16))
        ga_res = list(ex.map(_solve_garch_pt, ga_jobs, chunksize=8))

    fg = np.array([r[0] for r in g_res]).reshape(len(MU_AXIS), len(SIGMA_AXIS))
    gc = np.array([r[1] for r in g_res]).reshape(len(MU_AXIS), len(SIGMA_AXIS), len(F_CURVE_GRID))
    fm_nz = np.array(m_res).reshape(len(MU_AXIS), len(SIGMA_AXIS), len(LAM_AXIS) - 1, len(SIGMA_J_AXIS))
    fm = np.empty((len(MU_AXIS), len(SIGMA_AXIS), len(LAM_AXIS), len(SIGMA_J_AXIS)))
    fm[:, :, 0, :] = fg[:, :, None]
    fm[:, :, 1:, :] = fm_nz
    ga_coarse = np.array(ga_res).reshape(len(ga_mu), len(ga_sg), len(GARCH_RATIO_AXIS))
    interp_ga = RegularGridInterpolator((ga_mu, ga_sg, GARCH_RATIO_AXIS), ga_coarse,
                                        bounds_error=False, fill_value=None)
    grid_pts = np.stack(np.meshgrid(MU_AXIS, SIGMA_AXIS, GARCH_RATIO_AXIS, indexing="ij"), axis=-1)
    fga = np.maximum(interp_ga(grid_pts), 0.0)
    return KellyTable(rf=rf, gbm=fg, gbm_curves=gc, merton=fm, garch=fga)


def load_or_build_table(ds, refresh: bool = False) -> KellyTable:
    path = C.CACHE_DIR / f"kelly_table_v3_{ds.key}_rf{ds.rf}_s{C.BORROW_SPREAD}_c{C.TRADE_COST}.pkl"
    if path.exists() and not refresh:
        t = pickle.loads(path.read_bytes())
        return KellyTable(rf=t["rf"], gbm=t["gbm"], gbm_curves=t["gbm_curves"],
                          merton=t["merton"], garch=t["garch"])
    t = build_kelly_table(ds.rf)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"rf": t.rf, "gbm": t.gbm, "gbm_curves": t.gbm_curves,
                                   "merton": t.merton, "garch": t.garch}))
    return t
