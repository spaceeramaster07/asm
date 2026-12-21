"""Step 1b: the three stochastic models, calibrated to daily log returns.

Design rule: all three models are calibrated to reproduce the *same* daily mean and variance
of log returns. Any difference between them in later steps then comes from the shape of the
return distribution (lattice vs Gaussian vs jumps), not from mismatched first two moments.

Each model exposes:
    calibrate(r)              -> model, from a Series of daily log returns
    increments(rng, shape)    -> array of simulated daily log-return increments
    moments()                 -> theoretical daily mean / var / skew / excess kurtosis
    theory()                  -> closed-form barrier results where they exist
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from . import config as C
from . import theory as T


def sample_moments(r: pd.Series | np.ndarray) -> dict:
    r = np.asarray(r)
    return {
        "mean": float(r.mean()),
        "var": float(r.var(ddof=1)),
        "skew": float(stats.skew(r, bias=False)),
        "exkurt": float(stats.kurtosis(r, fisher=True, bias=False)),
        "n": int(len(r)),
    }


def _annualise(mean_d: float, var_d: float) -> tuple[float, float]:
    """Daily log mean/var -> (nu, sigma) annualised."""
    return mean_d / C.DT, math.sqrt(var_d / C.DT)


# =============================================================== Model B: GBM
@dataclass
class GBMModel:
    nu: float        # annual log drift  (mu - sigma^2/2)
    sigma: float     # annual volatility
    n_obs: int

    name = "GBM"

    @property
    def mu(self) -> float:
        return self.nu + 0.5 * self.sigma ** 2

    @property
    def nu_se(self) -> float:
        """Standard error of the annual drift estimate: sigma / sqrt(T_years)."""
        return self.sigma / math.sqrt(self.n_obs * C.DT)

    @classmethod
    def calibrate(cls, r: pd.Series, mean_d: float | None = None, n_drift: int | None = None) -> "GBMModel":
        m = sample_moments(r)
        md = m["mean"] if mean_d is None else float(mean_d)
        nu, sigma = _annualise(md, m["var"])
        return cls(nu=nu, sigma=sigma, n_obs=m["n"] if n_drift is None else int(n_drift))

    def increments(self, rng: np.random.Generator, shape) -> np.ndarray:
        return self.nu * C.DT + self.sigma * math.sqrt(C.DT) * rng.standard_normal(shape)

    def moments(self) -> dict:
        return {"mean": self.nu * C.DT, "var": self.sigma ** 2 * C.DT, "skew": 0.0, "exkurt": 0.0}

    def daily_cdf(self, y):
        return stats.norm.cdf(y, self.nu * C.DT, self.sigma * math.sqrt(C.DT))

    def daily_logpdf(self, y):
        return stats.norm.logpdf(y, self.nu * C.DT, self.sigma * math.sqrt(C.DT))

    def theory(self) -> dict:
        pc, tc = T.gbm_first_passage(self.nu, self.sigma)
        pd_, td = T.gbm_first_passage_daily(self.nu, self.sigma)
        ov = T.expected_daily_overshoot(self.sigma)
        return {
            "p_win_continuous": pc,
            "E_tau_days_continuous": tc * C.TRADING_DAYS,
            "p_win_daily_bgk": pd_,
            "E_tau_days_daily_bgk": td * C.TRADING_DAYS,
            "expected_stop_return_daily": math.exp(C.A_LOG - ov) - 1,
        }


# =============================================================== Model A: biased random walk
@dataclass
class RandomWalkModel:
    dx: float        # lattice step (log units)
    p: float         # P(up step)
    A: int           # ruin barrier in steps below 0
    B: int           # win barrier in steps above 0
    nu: float
    sigma: float

    name = "RandomWalk"

    @classmethod
    def calibrate(cls, r: pd.Series, mean_d: float | None = None) -> "RandomWalkModel":
        """Exact mean AND variance match of the daily step:
            mean = (2p-1) dx = nu dt,   var = dx^2 - (nu dt)^2 = sigma^2 dt
        =>  dx = sqrt(sigma^2 dt + (nu dt)^2),   p = (1 + nu dt / dx) / 2.
        (The draft's dx = sigma sqrt(dt) matches the mean but under-shoots the variance by
        (nu dt)^2 - negligible here, but this version is exact at no cost.)"""
        m = sample_moments(r)
        md = m["mean"] if mean_d is None else float(mean_d)
        nu, sigma = _annualise(md, m["var"])
        dx = math.sqrt(m["var"] + md ** 2)
        p = 0.5 * (1 + md / dx)
        B = int(round(C.B_LOG / dx))
        A = int(round(-C.A_LOG / dx))
        return cls(dx=dx, p=p, A=A, B=B, nu=nu, sigma=sigma)

    @property
    def effective_up_return(self) -> float:
        return math.exp(self.B * self.dx) - 1

    @property
    def effective_down_return(self) -> float:
        return math.exp(-self.A * self.dx) - 1

    def increments(self, rng: np.random.Generator, shape) -> np.ndarray:
        up = rng.random(shape) < self.p
        return np.where(up, self.dx, -self.dx)

    def moments(self) -> dict:
        m = (2 * self.p - 1) * self.dx
        v = self.dx ** 2 - m ** 2
        # skew of a two-point distribution; excess kurtosis = 1/(pq) - 6
        q = 1 - self.p
        skew = (q - self.p) / math.sqrt(self.p * q)
        return {"mean": m, "var": v, "skew": skew, "exkurt": 1 / (self.p * q) - 6}

    def theory(self) -> dict:
        pw, et = T.rw_first_passage(self.p, self.A, self.B)
        return {
            "p_win_exact_lattice": pw,
            "E_tau_days_exact_lattice": et,
            # lattice barriers are hit exactly: no overshoot, stop return is deterministic
            "expected_stop_return_daily": self.effective_down_return,
        }


# =============================================================== Model C: Merton jump-diffusion
@dataclass
class MertonModel:
    nu_d: float          # annual log drift of the diffusion part
    sigma_d: float       # annual diffusion volatility (moment-matched)
    lam: float           # jumps per year
    mu_J: float          # mean log jump
    sigma_J: float       # std of log jump
    # diagnostics from the filter (not used for simulation)
    sigma_d_filter: float = 0.0
    n_jumps: int = 0
    jump_dates: list = field(default_factory=list)
    jump_sizes: list = field(default_factory=list)
    filter_iterations: int = 0
    method: str = "filter"

    name = "Merton"

    @property
    def k(self) -> float:
        return math.exp(self.mu_J + 0.5 * self.sigma_J ** 2) - 1

    @property
    def mu(self) -> float:
        """Arithmetic drift mu in dX = (mu - sigma^2/2 - lam k) dt + sigma dW + J dN."""
        return self.nu_d + 0.5 * self.sigma_d ** 2 + self.lam * self.k

    @classmethod
    def calibrate(cls, r: pd.Series, k_sigma: float = C.JUMP_K, mean_d: float | None = None,
                  method: str = "filter") -> "MertonModel":
        """Calibrate Merton jump-diffusion via 'filter' (iterated k-sigma + moment match) or 'mle'."""
        if method == "mle":
            return cls.calibrate_mle(r, mean_d=mean_d)
        return cls.calibrate_filter(r, k_sigma=k_sigma, mean_d=mean_d)

    @classmethod
    def calibrate_filter(cls, r: pd.Series, k_sigma: float = C.JUMP_K,
                         mean_d: float | None = None) -> "MertonModel":
        """Iterated k-sigma filter, then moment-match the diffusion part.

        1. Flag |r - m| > k*s using m, s from the *currently normal* days; repeat until the
           flagged set stops changing (a single pass is circular: s includes the jumps).
        2. lam = #jump days / years.  Jump-day return = diffusion + jump, so
           mu_J = mean(r_jump) - m,  sigma_J^2 = var(r_jump) - s^2.
        3. Choose the diffusion (nu_d, sigma_d) so the model's daily mean and variance equal the
           target mean (or sample mean) and sample variance exactly:
              mean: nu_d dt + lam dt mu_J                      = target mean
              var : sigma_d^2 dt + lam dt (mu_J^2 + sigma_J^2) = sample var
        """
        x = r.to_numpy() if hasattr(r, "to_numpy") else np.asarray(r, float)
        mask = np.ones(len(x), dtype=bool)
        it = 0
        for it in range(1, 101):
            m, s = x[mask].mean(), x[mask].std(ddof=1)
            new = np.abs(x - m) <= k_sigma * s
            if np.array_equal(new, mask):
                break
            mask = new
        m, s = x[mask].mean(), x[mask].std(ddof=1)
        jumps = ~mask
        n_j = int(jumps.sum())
        years = len(x) * C.DT
        lam = n_j / years
        if n_j == 0:
            mu_J = 0.0
            sigma_J = 0.0
        else:
            J = x[jumps] - m
            mu_J = float(J.mean())
            sigma_J = math.sqrt(max(J.var(ddof=1) - s ** 2, 1e-8)) if n_j > 1 else 0.0

        sm = sample_moments(x)
        md = sm["mean"] if mean_d is None else float(mean_d)
        lam_dt = lam * C.DT
        var_d = sm["var"] - lam_dt * (mu_J ** 2 + sigma_J ** 2)
        if var_d <= 0:
            raise ValueError("jump component explains more than all variance; raise k_sigma")
        nu_d = (md - lam_dt * mu_J) / C.DT
        sigma_d = math.sqrt(var_d / C.DT)

        j_dates = [str(d.date()) for d in r.index[jumps]] if hasattr(r, "index") else []
        return cls(nu_d=nu_d, sigma_d=sigma_d, lam=lam, mu_J=mu_J, sigma_J=sigma_J,
                   sigma_d_filter=s / math.sqrt(C.DT), n_jumps=n_j,
                   jump_dates=j_dates,
                   jump_sizes=[float(v) for v in x[jumps]],
                   filter_iterations=it, method="filter")

    @classmethod
    def calibrate_mle(cls, r: pd.Series | np.ndarray, mean_d: float | None = None) -> "MertonModel":
        """Exact Maximum Likelihood on the Poisson-normal mixture daily log-density.

        Constrains total daily log-mean (nu_d * dt + lam * dt * mu_J) = mean_d (or sample mean)
        so drift stays aligned across models while (sigma_d, lam, mu_J, sigma_J) are fit by MLE."""
        x = r.to_numpy() if hasattr(r, "to_numpy") else np.asarray(r, float)
        dt = C.DT
        md = float(x.mean()) if mean_d is None else float(mean_d)
        s0 = float(x.std(ddof=1) / math.sqrt(dt))

        def nll(theta):
            lsd, llam, mu_j, lsj = theta
            sd = math.exp(lsd)
            lam = math.exp(llam)
            sj = math.exp(lsj)
            ld = lam * dt
            n_max = min(max(int(ld + 8 * math.sqrt(max(ld, 1e-6)) + 6), 8), 25)
            n = np.arange(n_max + 1, dtype=float)
            log_w = stats.poisson.logpmf(n, ld)
            m = (md - ld * mu_j) + n * mu_j
            v = sd * sd * dt + n * sj * sj
            diff = x[None, :] - m[:, None]
            lp = log_w[:, None] - 0.5 * (np.log(2 * np.pi * v[:, None]) + (diff * diff) / v[:, None])
            return -float(special.logsumexp(lp, axis=0).sum())

        bounds = [
            (math.log(0.02), math.log(1.5)),
            (math.log(0.05), math.log(200.0)),
            (-0.15, 0.15),
            (math.log(0.002), math.log(0.25)),
        ]
        # Multi-start: frequent-moderate jump start + 3-sigma filter start
        inits = [
            [math.log(max(0.75 * s0, 0.03)), math.log(15.0), -0.005, math.log(0.02)],
            [math.log(max(0.85 * s0, 0.03)), math.log(3.0), -0.02, math.log(0.03)],
        ]
        try:
            f0 = cls.calibrate_filter(r, mean_d=md)
            if f0.n_jumps > 1:
                inits.append([
                    math.log(np.clip(f0.sigma_d, 0.025, 1.4)),
                    math.log(np.clip(f0.lam, 0.1, 180.0)),
                    float(np.clip(f0.mu_J, -0.14, 0.14)),
                    math.log(np.clip(f0.sigma_J, 0.003, 0.24)),
                ])
        except ValueError:
            pass
        best = None
        for x0 in inits:
            res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        lsd, llam, mu_j, lsj = best.x
        sd, lam, sj = float(math.exp(lsd)), float(math.exp(llam)), float(math.exp(lsj))
        nu_d = (md - lam * dt * mu_j) / dt
        return cls(nu_d=nu_d, sigma_d=sd, lam=lam, mu_J=float(mu_j), sigma_J=sj, method="mle")

    def increments(self, rng: np.random.Generator, shape) -> np.ndarray:
        diff = self.nu_d * C.DT + self.sigma_d * math.sqrt(C.DT) * rng.standard_normal(shape)
        N = rng.poisson(self.lam * C.DT, shape)
        # sum of N iid N(mu_J, sigma_J^2) = N*mu_J + sqrt(N)*sigma_J*Z
        jump = N * self.mu_J + np.sqrt(N) * self.sigma_J * rng.standard_normal(shape)
        return diff + jump

    def moments(self) -> dict:
        """Daily cumulants: kappa_n(jump part) = lam dt * E[J^n]."""
        ld = self.lam * C.DT
        mJ, sJ = self.mu_J, self.sigma_J
        mean = self.nu_d * C.DT + ld * mJ
        var = self.sigma_d ** 2 * C.DT + ld * (mJ ** 2 + sJ ** 2)
        k3 = ld * (mJ ** 3 + 3 * mJ * sJ ** 2)
        k4 = ld * (mJ ** 4 + 6 * mJ ** 2 * sJ ** 2 + 3 * sJ ** 4)
        return {"mean": mean, "var": var, "skew": k3 / var ** 1.5, "exkurt": k4 / var ** 2}

    def theory(self) -> dict:
        # No elementary closed form for two-sided exit with jumps -> grid solver (theory.py).
        return {}

    def _mixture(self, n_max: int | None = None):
        """Daily increment = Normal mixture over the number of jumps n ~ Poisson(lam dt)."""
        ld = self.lam * C.DT
        if n_max is None:
            n_max = int(stats.poisson.ppf(1 - 1e-14, ld)) + 1 if ld > 0 else 0
        n = np.arange(n_max + 1)
        w = stats.poisson.pmf(n, ld) if ld > 0 else (n == 0).astype(float)
        mean = self.nu_d * C.DT + n * self.mu_J
        sd = np.sqrt(self.sigma_d ** 2 * C.DT + n * self.sigma_J ** 2)
        return w, mean, sd

    def daily_cdf(self, y):
        w, m, s = self._mixture()
        y = np.asarray(y, float)
        return sum(wi * stats.norm.cdf(y, mi, si) for wi, mi, si in zip(w, m, s))

    def daily_logpdf(self, y):
        w, m, s = self._mixture()
        y = np.asarray(y, float)
        terms = np.stack([np.log(wi) + stats.norm.logpdf(y, mi, si)
                          for wi, mi, si in zip(w, m, s) if wi > 0])
        return np.logaddexp.reduce(terms, axis=0)

    def jumps_per_year(self) -> dict:
        s = pd.Series(1, index=pd.to_datetime(self.jump_dates))
        return s.groupby(s.index.year).sum().astype(int).to_dict()


# =============================================================== Model D: GJR-GARCH(1,1)-t
@dataclass
class GJRGARCHModel:
    """Asymmetric GJR-GARCH(1,1) with unit-variance Student-t innovations:
        r_t     = mean_d + eps_t,        eps_t = sqrt(h_t) * z_t,   z_t ~ t_df (Var = 1)
        h_t     = omega + (alpha + gamma * 1_{eps_{t-1} < 0}) * eps_{t-1}^2 + beta * h_{t-1}
    Captures volatility clustering (alpha, beta), leverage effect (gamma > 0: down days spike
    volatility near the -10% stop), and fat tails (Student-t df)."""
    mean_d: float      # daily log-return mean
    omega: float
    alpha: float
    gamma: float
    beta: float
    df: float          # Student-t degrees of freedom (> 2)
    h_next: float      # one-step-ahead filtered daily variance at end of calibration window
    n_obs: int = C.ROLLING_DAYS

    name = "GJRGARCH"

    @property
    def persistence(self) -> float:
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def h_uncond(self) -> float:
        return self.omega / max(1.0 - self.persistence, 1e-4)

    @property
    def sigma_uncond(self) -> float:
        return math.sqrt(self.h_uncond / C.DT)

    @property
    def sigma_current(self) -> float:
        return math.sqrt(self.h_next / C.DT)

    @property
    def sigma(self) -> float:
        return self.sigma_current

    @property
    def nu(self) -> float:
        return self.mean_d / C.DT

    @property
    def mu(self) -> float:
        return self.nu + 0.5 * self.sigma_uncond ** 2

    @classmethod
    def calibrate(cls, r: pd.Series | np.ndarray, mean_d: float | None = None,
                  n_drift: int | None = None) -> "GJRGARCHModel":
        x = r.to_numpy() if hasattr(r, "to_numpy") else np.asarray(r, float)
        md = float(x.mean()) if mean_d is None else float(mean_d)
        eps = x - md
        e2 = eps * eps
        neg = (eps < 0).astype(float)
        v0 = float(np.var(eps, ddof=1))
        T_len = len(eps)

        def _filter_var(omega, alpha, gamma, beta):
            h = np.empty(T_len)
            h[0] = v0
            for t in range(1, T_len):
                h[t] = omega + (alpha + gamma * neg[t - 1]) * e2[t - 1] + beta * h[t - 1]
            return h

        def nll(theta):
            omega, alpha, gamma, beta, df = theta
            if (omega <= 0 or alpha < 0 or beta < 0 or alpha + gamma < 0
                    or alpha + 0.5 * gamma + beta >= 0.998 or df <= 2.1):
                return 1e12
            h = _filter_var(omega, alpha, gamma, beta)
            if not np.all(np.isfinite(h)) or np.any(h <= 1e-12):
                return 1e12
            scale = np.sqrt(h * (df - 2.0) / df)
            return -float(stats.t.logpdf(eps, df=df, scale=scale).sum())

        bounds = [
            (1e-9, max(v0 * 5.0, 1e-4)),
            (0.0, 0.5),
            (-0.2, 0.5),
            (0.0, 0.995),
            (2.2, 80.0),
        ]
        inits = [
            [v0 * 0.05, 0.03, 0.08, 0.88, 8.0],
            [v0 * 0.03, 0.01, 0.14, 0.86, 6.0],
        ]
        best = None
        for x0 in inits:
            res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        omega, alpha, gamma, beta, df = [float(v) for v in best.x]
        h = _filter_var(omega, alpha, gamma, beta)
        h_next = float(omega + (alpha + gamma * neg[-1]) * e2[-1] + beta * h[-1])
        return cls(mean_d=md, omega=omega, alpha=alpha, gamma=gamma, beta=beta,
                   df=df, h_next=max(h_next, 1e-10),
                   n_obs=len(x) if n_drift is None else int(n_drift))

    def filter_path(self, r_obs: np.ndarray, h0: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Strictly causal day-by-day filtering on out-of-sample returns.
        Returns (loglik, pit_u, h_used, h_after)."""
        r_obs = np.asarray(r_obs, float)
        n = len(r_obs)
        ll = np.empty(n)
        u = np.empty(n)
        h_used = np.empty(n)
        h_cur = self.h_next if h0 is None else float(h0)
        c_t = math.sqrt((self.df - 2.0) / self.df)
        om, al, ga, be, md, df = self.omega, self.alpha, self.gamma, self.beta, self.mean_d, self.df
        for i in range(n):
            h_used[i] = h_cur
            sc = math.sqrt(max(h_cur, 1e-12)) * c_t
            e = r_obs[i] - md
            ll[i] = stats.t.logpdf(e, df=df, scale=sc)
            u[i] = stats.t.cdf(e, df=df, scale=sc)
            h_cur = om + (al + ga * (1.0 if e < 0.0 else 0.0)) * (e * e) + be * h_cur
        return ll, u, h_used, float(h_cur)

    def increments(self, rng: np.random.Generator, shape, h0: float | None = None) -> np.ndarray:
        """Simulate stateful GJR-GARCH(1,1)-t daily log-return paths of shape (n_paths, n_days) or (n_days,)."""
        one_d = isinstance(shape, int) or len(shape) == 1
        n_paths, n_days = (1, shape if isinstance(shape, int) else shape[0]) if one_d else shape
        r = np.empty((n_paths, n_days))
        h = np.full(n_paths, self.h_next if h0 is None else float(h0))
        c_t = math.sqrt((self.df - 2.0) / self.df)
        om, al, ga, be, md, df = self.omega, self.alpha, self.gamma, self.beta, self.mean_d, self.df
        for t in range(n_days):
            z = rng.standard_t(df, size=n_paths) * c_t
            eps = np.sqrt(h) * z
            r[:, t] = md + eps
            h = om + (al + ga * (eps < 0.0)) * (eps * eps) + be * h
        return r[0] if one_d else r

    def simulate_exit_distribution(self, cap: int = C.CAP_DAYS, n_paths: int = 40_000,
                                   rng: np.random.Generator | None = None,
                                   h0: float | None = None) -> T.ExitDistribution:
        """Vectorized stateful Monte Carlo exit distribution starting from current variance h_next."""
        rng = rng or np.random.default_rng(C.SEED)
        a, b = C.A_LOG, C.B_LOG
        x = np.zeros(n_paths)
        h = np.full(n_paths, self.h_next if h0 is None else float(h0))
        alive = np.arange(n_paths)
        day = np.full(n_paths, cap, dtype=np.int64)
        lr = np.empty(n_paths)
        oc = np.full(n_paths, T.TIMEOUT, dtype=np.int8)
        c_t = math.sqrt((self.df - 2.0) / self.df)
        om, al, ga, be, md, df = self.omega, self.alpha, self.gamma, self.beta, self.mean_d, self.df
        for t in range(1, cap + 1):
            if alive.size == 0:
                break
            z = rng.standard_t(df, size=alive.size) * c_t
            eps = np.sqrt(h) * z
            x = x + md + eps
            up = x >= b
            dn = x <= a
            hit = up | dn
            if hit.any():
                idx = alive[hit]
                day[idx] = t
                lr[idx] = x[hit]
                oc[idx] = np.where(up[hit], T.WIN, T.RUIN)
                keep = ~hit
                alive = alive[keep]
                x = x[keep]
                h = h[keep]
                eps = eps[keep]
            if alive.size:
                h = om + (al + ga * (eps < 0.0)) * (eps * eps) + be * h
        if alive.size:
            lr[alive] = x
        # Compress onto (day, outcome, rounded log_ret) bins matching ExitDistribution format
        key_lr = np.round(lr / 0.0025).astype(np.int64)
        key = np.stack([day, oc.astype(np.int64), key_lr], axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        cnt = np.bincount(inv)
        mean_lr = np.bincount(inv, weights=lr) / cnt
        return T.ExitDistribution(uniq[:, 0].astype(np.int64), mean_lr,
                                  uniq[:, 1].astype(np.int8), cnt / float(n_paths), cap)

    def moments(self) -> dict:
        v = self.h_uncond
        exk = 6.0 / (self.df - 4.0) if self.df > 4.0 else float("inf")
        return {"mean": self.mean_d, "var": v, "skew": 0.0, "exkurt": exk}

    def theory(self) -> dict:
        return {}


def decoupled_daily_mean(r_drift: pd.Series, r_vol: pd.Series) -> float:
    """Estimate arithmetic drift on `r_drift` (expanding) and convert to daily log-mean at
    `r_vol`'s variance:  mean_d = (mu_drift - 0.5 * sigma_vol^2) * dt.
    When r_drift is identical to r_vol, this equals r_vol.mean() identically."""
    md_d = float(r_drift.mean())
    vd_d = float(r_drift.var(ddof=1))
    vv_d = float(r_vol.var(ddof=1))
    return md_d + 0.5 * (vd_d - vv_d)


def calibrate_all(r: pd.Series, r_drift: pd.Series | None = None,
                  merton_method: str = "mle", include_garch: bool = True) -> dict:
    r_d = r if r_drift is None else r_drift
    mean_d = decoupled_daily_mean(r_d, r)
    n_drift = len(r_d)
    out = {
        "RandomWalk": RandomWalkModel.calibrate(r, mean_d=mean_d),
        "GBM": GBMModel.calibrate(r, mean_d=mean_d, n_drift=n_drift),
        "Merton": MertonModel.calibrate(r, mean_d=mean_d, method=merton_method),
        "Merton3s": MertonModel.calibrate_filter(r, mean_d=mean_d),
    }
    if include_garch:
        out["GJRGARCH"] = GJRGARCHModel.calibrate(r, mean_d=mean_d, n_drift=n_drift)
    return out


def rolling_window_returns(full_returns: pd.Series, entry_date, window: int = C.ROLLING_DAYS) -> pd.Series:
    """Trailing `window` daily log returns known at the Close of `entry_date`."""
    r = full_returns.loc[:entry_date].iloc[-window:]
    if len(r) < window:
        raise ValueError(f"only {len(r)} returns before {entry_date}, window needs {window}")
    return r


def calibrate_rolling_at(full_returns: pd.Series, entry_date, window: int = C.ROLLING_DAYS,
                         drift_mode: str = "expanding", merton_method: str = "mle",
                         include_garch: bool = True) -> dict:
    """Calibrate all models at `entry_date` using trailing `window` days for vol/shape and
    `drift_mode` ('expanding' = all past returns up to entry_date; 'rolling' = same window) for drift."""
    r_vol = rolling_window_returns(full_returns, entry_date, window)
    r_drift = full_returns.loc[:entry_date] if drift_mode == "expanding" else r_vol
    return calibrate_all(r_vol, r_drift=r_drift, merton_method=merton_method, include_garch=include_garch)


@dataclass
class CalibrationGrid:
    """Rolling fits on the first trading day of each month. A day uses the latest fit dated on or
    before it, so every prediction only uses returns up to that day's close."""
    dates: pd.DatetimeIndex
    fits: list            # list of {model name: fitted model}
    window: int
    drift_mode: str = "expanding"

    def index_for(self, days, strictly_before: bool = False) -> np.ndarray:
        """Grid position used by each day (vectorised).

        strictly_before=False: latest fit dated on or before the day (decisions made at that day's
        close, e.g. entering a trade). True: latest fit dated before the day, for scoring the day's
        own return without having seen it. Days with no earlier fit get -1."""
        side = "left" if strictly_before else "right"
        pos = self.dates.searchsorted(pd.DatetimeIndex(days), side=side) - 1
        if not strictly_before and (pos < 0).any():
            raise ValueError("day before the first calibration date")
        return pos

    def model_for_day(self, day, name: str):
        return self.fits[int(self.index_for([day])[0])][name]


def month_starts(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of each calendar month in `index`."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).first().to_numpy())


def calibration_grid(full_returns: pd.Series, days: pd.DatetimeIndex,
                     window: int = C.ROLLING_DAYS, drift_mode: str = "expanding",
                     merton_method: str = "mle", include_garch: bool = True) -> CalibrationGrid:
    """Monthly rolling calibration covering `days` (e.g. the test period's trading days)."""
    dates = month_starts(days)
    fits = [calibrate_rolling_at(full_returns, d, window, drift_mode=drift_mode,
                                 merton_method=merton_method, include_garch=include_garch)
            for d in dates]
    return CalibrationGrid(dates=dates, fits=fits, window=window, drift_mode=drift_mode)
