"""Cox model engine for Part 3 (protocol v0.4, section 6). Imported, not run.

Model   stratified Cox proportional hazards, Breslow ties, left truncation (delayed entry), so that age can be
        the time scale: each person is at risk on (entry, exit]; strata (assessment centre) have separate
        baseline hazards. Newton-Raphson from a supplied start; Wald SE from the observed information.
Risk sets
        times are offset by 1,000 x stratum index, so the strata never overlap. The risk-set sum at an event
        time t is  sum_{exit >= t} w  -  sum_{entry >= t} w ; people of other strata cancel out of the
        difference, people who enter at or after t are removed by the second sum.
Masks   a boolean mask drops people (e.g. a missing protein value) without re-sorting: their weight is 0 and
        their events are not counted.
Checked against R survival::coxph (ties = "breslow", Surv(entry, exit, event), strata) in test_cox.py.
"""
import numpy as np
from scipy import stats


class CoxData:
    def __init__(self, entry, exit, event, strata):
        entry = np.asarray(entry, float); exit = np.asarray(exit, float)
        assert np.all(exit > entry), "exit must be after entry"
        s = np.unique(np.asarray(strata), return_inverse=True)[1]
        assert exit.max() < 1000
        off = s * 1000.0
        t_in, t_out = entry + off, exit + off
        self.n = len(entry)
        self.ev = np.asarray(event).astype(bool)
        self.ut, self.ev_t = np.unique(t_out[self.ev], return_inverse=True)   # unique event times; index per event
        # person i is in the risk set of event time u_j when entry_i < u_j <= exit_i, i.e. j <= bo_i and not j <= bi_i,
        # with bo_i = last j such that u_j <= exit_i and bi_i = last j such that u_j <= entry_i
        m = len(self.ut)
        bo = np.searchsorted(self.ut, t_out, "right") - 1
        bi = np.searchsorted(self.ut, t_in, "right") - 1
        po, pi_ = bo >= 0, bi >= 0
        rows = np.concatenate([bo[po], bi[pi_]]); cols = np.concatenate([np.where(po)[0], np.where(pi_)[0]])
        vals = np.concatenate([np.ones(po.sum()), -np.ones(pi_.sum())])
        import scipy.sparse as sp
        self.B = sp.csr_matrix((vals, (rows, cols)), shape=(m, self.n))
        self.ev_idx = np.where(self.ev)[0]

    def _suffix(self, V):
        """Risk-set sums of the rows of V at every unique event time: reverse cumulative sum over event-time bins."""
        S = self.B @ V
        return np.cumsum(S[::-1], axis=0)[::-1]

    def fit(self, X, beta0=None, mask=None, maxit=30, tol=1e-9, Hcc=None, qn_maxit=60, need_se=True):
        """X: n x k. Returns beta, se, loglik, n_used, events_used, converged.

        Hcc: optional information matrix of columns 1..k-1 at beta0[1:] (e.g. from the covariates-only model).
        When given, the iterations are quasi-Newton: the information is assembled from Hcc and an exact first
        row/column at beta0 and kept fixed, so each step needs only the score; the exact information is computed
        once at convergence for the SE. The estimate is the same maximum, reached with cheaper steps."""
        if Hcc is not None:
            return self._fit_qn(X, beta0, mask, Hcc, qn_maxit, tol, need_se)
        X = np.asarray(X, float); n, k = X.shape
        m = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
        Xm = np.where(m[:, None], X, 0.0)
        evm = m[self.ev_idx]
        d = np.bincount(self.ev_t[evm], minlength=len(self.ut)).astype(float)
        use = d > 0
        sx = Xm[self.ev_idx[evm]].sum(0)
        iu, ju = np.triu_indices(k)
        beta = np.zeros(k) if beta0 is None else np.asarray(beta0, float).copy()

        def parts(b, need_h=True):
            eta = Xm @ b; c = eta[m].max(); w = np.where(m, np.exp(eta - c), 0.0)
            V = [w[:, None], w[:, None] * Xm]
            if need_h: V.append(w[:, None] * Xm[:, iu] * Xm[:, ju])
            A = self._suffix(np.column_stack(V))[use]
            dd = d[use]; A0 = A[:, 0]; A1 = A[:, 1:1 + k]
            ll = float(sx @ b - (dd * (np.log(A0) + c)).sum())
            g = sx - (dd[:, None] * A1 / A0[:, None]).sum(0)
            if not need_h: return ll, g, None
            A2 = A[:, 1 + k:]
            Hu = (dd[:, None] * (A2 / A0[:, None] - A1[:, iu] * A1[:, ju] / A0[:, None] ** 2)).sum(0)
            H = np.zeros((k, k)); H[iu, ju] = Hu; H[ju, iu] = Hu
            return ll, g, H

        ll, g, H = parts(beta); conv = False
        for _ in range(maxit):
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            t = 1.0; ok_step = False
            for _h in range(20):
                nb = beta + t * step; nll, ng, nH = parts(nb)
                if np.isfinite(nll) and np.all(np.isfinite(nH)) and nll >= ll - 1e-10: ok_step = True; break
                t /= 2
            if not ok_step: break                                  # no acceptable step: keep the last valid estimate
            done = np.max(np.abs(nb - beta)) < tol or (abs(nll - ll) < 1e-11 * max(1.0, abs(ll)) and abs(nb[0] - beta[0]) < 1e-6)
            beta, ll, g, H = nb, nll, ng, nH
            if done: conv = True; break
        try:
            se = np.sqrt(np.diag(np.linalg.inv(H)))
        except np.linalg.LinAlgError:
            se = np.full(k, np.nan)
        return dict(beta=beta, se=se, loglik=ll, n=int(m.sum()), events=int(d.sum()), converged=conv, info=H)

    def _prep(self, X, mask):
        X = np.asarray(X, float); n, k = X.shape
        m = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
        Xm = np.where(m[:, None], X, 0.0)
        evm = m[self.ev_idx]
        d = np.bincount(self.ev_t[evm], minlength=len(self.ut)).astype(float)
        return Xm, m, d, d > 0, Xm[self.ev_idx[evm]].sum(0)

    def _fit_qn(self, X, beta0, mask, Hcc, maxit, tol, need_se=True):
        Xm, m, d, use, sx = self._prep(X, mask); n, k = Xm.shape; dd = d[use]
        beta = np.asarray(beta0, float).copy()

        def wts(b):
            eta = Xm @ b; c = eta[m].max(); return np.where(m, np.exp(eta - c), 0.0), c

        def score(b):
            w, c = wts(b)
            A = self._suffix(np.column_stack([w, w[:, None] * Xm]))[use]
            ll = float(sx @ b - (dd * (np.log(A[:, 0]) + c)).sum())
            return ll, sx - (dd[:, None] * A[:, 1:] / A[:, :1]).sum(0)

        # information: exact first row/column at beta0, covariate block from Hcc
        w, _ = wts(beta); z = Xm[:, 0]; C = Xm[:, 1:]
        A = self._suffix(np.column_stack([w, w * z, w[:, None] * C, w * z * z, (w * z)[:, None] * C]))[use]
        A0, Az, AC, Azz, AzC = A[:, 0], A[:, 1], A[:, 2:1 + k], A[:, 1 + k], A[:, 2 + k:]
        H = np.zeros((k, k)); H[1:, 1:] = Hcc
        H[0, 0] = (dd * (Azz / A0 - Az ** 2 / A0 ** 2)).sum()
        H[0, 1:] = H[1:, 0] = (dd[:, None] * (AzC / A0[:, None] - Az[:, None] * AC / A0[:, None] ** 2)).sum(0)
        Hi = np.linalg.inv(H)
        ll, g = score(beta); conv = False
        for _ in range(maxit):
            step = Hi @ g; t = 1.0; ok_step = False
            for _h in range(20):
                nb = beta + t * step; nll, ng = score(nb)
                if np.isfinite(nll) and np.all(np.isfinite(ng)) and nll >= ll - 1e-10: ok_step = True; break
                t /= 2
            if not ok_step: break
            done = np.max(np.abs(nb - beta)) < tol or (abs(nll - ll) < 1e-11 * max(1.0, abs(ll)) and abs(nb[0] - beta[0]) < 1e-6)
            beta, ll, g = nb, nll, ng
            if done: conv = True; break
        if not conv:                                              # fall back to full Newton from where it stopped
            return self.fit(X, beta0=beta, mask=mask, maxit=30, tol=tol)
        if not need_se:                                           # point estimate only (e.g. bootstrap resamples)
            return dict(beta=beta, se=np.full(k, np.nan), loglik=ll, n=int(m.sum()), events=int(d.sum()), converged=True, info=None)
        exact = self.fit(X, beta0=beta, mask=mask, maxit=0)      # exact information at the maximum, for the SE
        exact["converged"] = True
        return exact


def wald_p(b, se):
    return 2 * stats.norm.sf(np.abs(np.asarray(b) / np.asarray(se)))


def dummies(s, prefix="", drop_largest=True):
    """Indicator columns for a categorical vector (missing = its own level); the largest level is the reference."""
    import pandas as pd
    v = pd.Series(s).astype(object).where(pd.Series(s).notna(), "missing").astype(str)
    vc = v.value_counts()
    lev = list(vc.index[1:]) if drop_largest else list(vc.index)
    return np.column_stack([(v == L).to_numpy(float) for L in lev]) if lev else np.zeros((len(v), 0))


def ols_hc1(y, X):
    """OLS with HC1 standard errors; X includes the intercept. Returns beta, se (for the columns of X).
    Columns that are constant (other than one intercept), e.g. an empty indicator in a bootstrap resample, are
    dropped from the fit and get NaN."""
    n, k0 = X.shape
    sd = X.std(0); const = np.where(sd == 0)[0]
    keep = np.array([j for j in range(k0) if sd[j] > 0 or (len(const) and j == const[0] and X[0, j] != 0)])
    # linearly dependent columns (e.g. age spline x sex in a one-sex sample) are dropped as well: pivoted QR, columns
    # whose pivot falls below 1e-9 of the largest are removed; the first column (the term of interest) is kept unless
    # it is itself dependent
    import scipy.linalg as sla
    sc = np.sqrt((X[:, keep] ** 2).sum(0)); _, Rp, piv = sla.qr(X[:, keep] / sc, mode="economic", pivoting=True)
    dg = np.abs(np.diag(Rp)); rank = int((dg > 1e-9 * dg[0]).sum())
    keep = np.sort(keep[piv[:rank]])
    Xk = X[:, keep]
    Q, R = np.linalg.qr(Xk)
    b = np.linalg.solve(R, Q.T @ y)
    u = y - Xk @ b
    iR = np.linalg.inv(R); XtXi = iR @ iR.T
    meat = (Xk * u[:, None]).T @ (Xk * u[:, None])
    k = Xk.shape[1]
    V = XtXi @ meat @ XtXi * n / (n - k)
    bo, so = np.full(k0, np.nan), np.full(k0, np.nan); bo[keep] = b; so[keep] = np.sqrt(np.diag(V))
    return bo, so
