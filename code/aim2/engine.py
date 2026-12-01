"""Regression engine for Aim 2 (protocol v0.4, section 5.4; revision of 2026-11-30). Imported, not run.

Women and men pooled, with sex and age spline x sex in the model; proteins from the kNN-imputed matrix (5.2.2), rank-based inverse normal
transformed in the analysis sample (both sexes together); age-spline knots at the 5th/35th/65th/95th
percentiles of the main analysis set; a vectorised path for complete protein matrices (all proteins on the same
samples), with the per-protein path kept for matrices with missing values (sensitivity analyses).

Model  protein ~ exposure term(s) + covariates, OLS, HC1 standard errors. Frisch-Waugh-Lovell: coefficients
       and robust SEs equal those of the full regression.
Covariates (5.4.2)
  base (fully observed): restricted cubic spline of age (4 knots), sex, age spline x sex, assessment centre,
       season (sine/cosine of day of year), date of blood draw (storage time), fasting time, UKB-PPP group,
       Olink plate (fixed effects by within-plate centring; plates are nested in batches).
       Sex-specific fits (supplementary 5.7.4) drop sex and age spline x sex and keep the main-set knots.
  imputed blocks (m = 5 sets, Rubin's rules): eth (ethnic group), edu (highest qualification), and for the
       lifestyle sensitivity: smoke (status + pack-years), alcohol, bmi, pa (IPAQ), townsend, income.
  work: in work in the blood-draw year (observed).
  M0 = base + eth;  M1 = M0 + edu + work;  M1L = M1 + lifestyle / socioeconomic blocks.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
from joblib import Parallel, delayed

D = "data/derived"
PFX = "aim2v04b_"
N_IMP = 5
SEXES = ("Female", "Male")
LIFESTYLE = ["smoke", "alcohol", "bmi", "pa", "townsend", "income"]
MODELS = {"M0": ["eth"], "M1": ["eth", "edu", "work"], "M1L": ["eth", "edu", "work"] + LIFESTYLE}


def int_transform(Y):
    """Rank-based inverse normal transform of each column; missing values stay missing."""
    Z = np.full(Y.shape, np.nan)
    for j in range(Y.shape[1]):
        f = np.isfinite(Y[:, j])
        if f.sum() > 1: Z[f, j] = stats.norm.ppf((stats.rankdata(Y[f, j]) - 0.5) / f.sum())
    return Z


def rcs_knots(x, qs=(.05, .35, .65, .95)):
    return np.unique(np.quantile(x[np.isfinite(x)], qs))


def rcs(x, knots=None, qs=(.05, .35, .65, .95)):
    """Restricted cubic spline basis (Harrell); linear term first. Knots that coincide are merged."""
    k = rcs_knots(x, qs) if knots is None else np.asarray(knots)
    tk, tk1 = k[-1], k[-2]; cols = [x]
    for j in range(len(k) - 2):
        tj = k[j]
        b = (np.clip(x - tj, 0, None) ** 3 - np.clip(x - tk1, 0, None) ** 3 * (tk - tj) / (tk - tk1)
             + np.clip(x - tk, 0, None) ** 3 * (tk1 - tj) / (tk - tk1))
        cols.append(b / (tk - k[0]) ** 2)
    return np.column_stack(cols)


def dummies(s, min_n=1):
    """Indicators for every level except the most frequent; levels with < min_n members are pooled."""
    v = pd.Series(s).astype(str)
    vc = v.value_counts()
    small = [k for k, n in vc.items() if n < min_n]
    if small: v = v.where(~v.isin(small), "pooled"); vc = v.value_counts()
    lev = list(vc.index[1:])
    return np.column_stack([(v == L).to_numpy("float64") for L in lev]) if lev else np.zeros((len(v), 0))


def bh(p):
    """Benjamini-Hochberg q values (NaN-safe)."""
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); f = np.isfinite(p)
    if f.sum() == 0: return q
    pv = p[f]; o = np.argsort(pv); m = len(pv)
    r = pv[o] * m / np.arange(1, m + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(r, 1.0); q[f] = out
    return q


def meff(R):
    """Effective number of independent tests from a correlation matrix (Li & Ji 2005)."""
    ev = np.abs(np.linalg.eigvalsh(R))
    return float(((ev >= 1) + (ev - np.floor(ev))).sum())


def _qr_basis(A):
    """Orthonormal basis of the column space of A (columns scaled first; dependent columns dropped)."""
    nrm = np.sqrt((A ** 2).sum(0)); ok = nrm > 1e-10
    if not ok.any(): return np.zeros((A.shape[0], 0))
    A = A[:, ok] / nrm[ok]
    Q, R = np.linalg.qr(A); d = np.abs(np.diag(R)); keep = d > 1e-7
    if not keep.all(): Q, _ = np.linalg.qr(A[:, keep])
    return Q


def _plate_centre(X, plate):
    K = int(plate.max()) + 1; n = len(plate)
    S = sp.csr_matrix((np.ones(n), (plate, np.arange(n))), shape=(K, n))
    cnt = np.bincount(plate, minlength=K)
    return X - ((S @ X) / np.maximum(cnt, 1)[:, None])[plate], int((cnt > 0).sum())


def _fit_complete(Y, base, plate, V, plan):
    """All proteins observed on the same samples: every plan entry fitted for all columns of Y at once."""
    n, p = Y.shape; kb = base.shape[1]
    X, kp = _plate_centre(np.column_stack([Y, base, V]), plate)
    Q = _qr_basis(X[:, p:p + kb])
    Ry = X[:, :p]; Ry -= Q @ (Q.T @ Ry)
    RV = X[:, p + kb:]; RV -= Q @ (Q.T @ RV)
    k0 = kp + Q.shape[1]
    res = []
    for adj, single, joints in plan:
        if len(adj):
            QA = _qr_basis(RV[:, adj]); ka = QA.shape[1]
            Y2 = Ry - QA @ (QA.T @ Ry)
        else:
            QA, ka, Y2 = None, 0, Ry
        Bs, Ss = np.full((p, len(single)), np.nan), np.full((p, len(single)), np.nan)
        if len(single):
            E = RV[:, single]
            if QA is not None: E = E - QA @ (QA.T @ E)
            df = n - k0 - ka - 1
            ss = (E ** 2).sum(0)
            ok = ss > 1e-8
            with np.errstate(divide="ignore", invalid="ignore"):
                b = (E.T @ Y2) / ss[:, None]                                   # single x p
                Y22 = Y2 ** 2
                meat = (E ** 2).T @ Y22 - 2 * b * ((E ** 3).T @ Y2) + b ** 2 * (E ** 4).sum(0)[:, None]
                se = np.sqrt(np.maximum(meat, 0) / ss[:, None] ** 2 * n / df)
            b[~ok] = np.nan; se[~ok] = np.nan
            Bs, Ss = b.T, se.T
        Jb, Jc = [], []
        for js in joints:
            E = RV[:, js]
            if QA is not None: E = E - QA @ (QA.T @ E)
            df = n - k0 - ka - len(js)
            iX = np.linalg.inv(E.T @ E)
            b = iX @ (E.T @ Y2)                                                 # k x p
            U2 = (Y2 - E @ b) ** 2
            kk = len(js)
            meat = np.empty((p, kk, kk))
            for a_ in range(kk):
                for c_ in range(a_, kk):
                    v = (E[:, a_] * E[:, c_]) @ U2
                    meat[:, a_, c_] = v; meat[:, c_, a_] = v
            Jb.append(b.T); Jc.append(np.einsum("ij,pjk,kl->pil", iX, meat, iX) * n / df)
        res.append((Bs, Ss, Jb, Jc))
    return res, np.full(p, n)


def _fit_chunk(Y, base, plate, V, plan):
    """Fit every plan entry for every protein (column of Y).

    plan: list of (adj, single, joints); column indices into V.
      adj     adjustment variables on top of base + plate
      single  exposures fitted one at a time
      joints  list of index arrays fitted jointly (every term reported, with the robust covariance)
    Complete Y -> vectorised path; otherwise each protein on the samples that have it.
    """
    if np.isfinite(Y).all():
        return _fit_complete(Y, base, plate, V, plan)
    n, p = Y.shape; K = int(plate.max()) + 1; kb = base.shape[1]
    XV = np.column_stack([base, V])
    res = [(np.full((p, len(s)), np.nan), np.full((p, len(s)), np.nan),
            [np.full((p, len(j)), np.nan) for j in js], [np.full((p, len(j), len(j)), np.nan) for j in js]) for _, s, js in plan]
    N = np.zeros(p, int)
    for j in range(p):
        r = np.isfinite(Y[:, j]); nr = int(r.sum()); N[j] = nr
        if nr < 100: continue
        c = plate[r]
        S = sp.csr_matrix((np.ones(nr), (c, np.arange(nr))), shape=(K, nr))
        cnt = np.bincount(c, minlength=K)
        X = np.column_stack([Y[r, j], XV[r]])
        X -= ((S @ X) / np.maximum(cnt, 1)[:, None])[c]                 # within-plate centring
        Q = _qr_basis(X[:, 1:1 + kb])
        rest = np.column_stack([X[:, 0], X[:, 1 + kb:]])
        rest -= Q @ (Q.T @ rest)
        y, RV = rest[:, 0], rest[:, 1:]
        k0 = int((cnt > 0).sum()) + Q.shape[1]
        for a, (adj, single, joints) in enumerate(plan):
            if len(adj):
                QA = _qr_basis(RV[:, adj]); ka = QA.shape[1]
                y2 = y - QA @ (QA.T @ y)
            else:
                QA, ka, y2 = None, 0, y
            if len(single):
                E = RV[:, single]
                if QA is not None: E = E - QA @ (QA.T @ E)
                df = nr - k0 - ka - 1
                ss = (E ** 2).sum(0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    b = (E.T @ y2) / ss
                    U = y2[:, None] - E * b
                    se = np.sqrt(((E * U) ** 2).sum(0) / ss ** 2 * nr / df)
                bad = ss < 1e-8
                b[bad] = np.nan; se[bad] = np.nan
                res[a][0][j], res[a][1][j] = b, se
            for t, js in enumerate(joints):
                E = RV[:, js]
                if QA is not None: E = E - QA @ (QA.T @ E)
                df = nr - k0 - ka - len(js)
                try:
                    iX = np.linalg.inv(E.T @ E)
                except np.linalg.LinAlgError:
                    continue
                b = iX @ (E.T @ y2); Eu = E * (y2 - E @ b)[:, None]
                res[a][2][t][j], res[a][3][t][j] = b, iX @ (Eu.T @ Eu) @ iX * nr / df
    return res, N


def load_frame():
    return pd.read_csv(f"{D}/{PFX}frame.csv.gz", low_memory=False)


def load_proteins(eids, imputed=True):
    """Protein matrix for the given eids (order kept) and the assay names.
    imputed=True: the kNN-imputed z matrix (QC-passing samples only); False: raw NPX with missing values."""
    pq = pd.read_csv(f"{D}/{PFX}protein_qc.csv"); keep = pq["keep"].to_numpy() == 1
    genes = pq.loc[keep, "gene"].to_numpy()
    eids = np.asarray(eids)
    if imputed:
        info = pd.read_csv(f"{D}/{PFX}proteins_imputed_rows.csv")
        pos = pd.Series(np.arange(len(info)), index=info["eid"]).reindex(eids)
        assert pos.notna().all(), "sample without imputed proteins (not passing QC)"
        M = np.load(f"{D}/{PFX}proteins_imputed.npy", mmap_mode="r")
        return np.asarray(M[pos.to_numpy(int)], dtype="float64"), genes
    all_e = pd.read_csv(f"{D}/olink_i0_eids.csv")["eid"].to_numpy()
    rows = np.searchsorted(all_e, eids); assert (all_e[rows] == eids).all()
    M = np.load(f"{D}/olink_i0_npx.npy", mmap_mode="r")
    return np.asarray(M[rows][:, keep], dtype="float64"), genes


class Study:
    """Analysis sample, protein matrix (INT in the sample, sexes together) and covariates.

    sample   "main" (main analysis set) or "ext" (all five dimensions, any number of missing assays, sex
             concordant; sensitivity 5.8, raw proteins without imputation)
    imputed  True: kNN-imputed proteins (main set only); False: measured values only (sensitivity)
    sex      None (pooled) or "Female"/"Male": sex-specific fit (5.7.4). The protein transformation, the
             exposure scaling and the age knots stay those of the pooled sample; sex terms are dropped.
    Y        optional outcome matrix aligned to the frame rows of the sample (e.g. module eigengenes)
    """

    def __init__(self, sample="main", imputed=True, sex=None, Y=None, names=None, transform=True):
        fr = load_frame()
        fr = fr[fr[sample] == 1].reset_index(drop=True)
        self.cat = pd.read_csv(f"{D}/{PFX}exposures.csv")
        if Y is None:
            Y, names = load_proteins(fr["eid"].to_numpy(), imputed=imputed and sample == "main")
        Y = int_transform(Y) if transform else np.asarray(Y, float)
        knots = rcs_knots(fr["age_blood"].to_numpy(float))
        mi = pd.read_csv(f"{D}/{PFX}covar_mi.csv.gz")
        mi = mi[mi["set"] == sample]
        if sex is not None:
            k = (fr["sex"] == sex).to_numpy()
            fr, Y = fr[k].reset_index(drop=True), Y[k]
        self.sex, self.sample, self.fr, self.n, self.Y, self.genes = sex, sample, fr, len(fr), Y, np.asarray(names)
        age = fr["age_blood"].to_numpy(float)
        A = rcs(age, knots)
        cols = [A]
        if sex is None:
            fem = fr["female"].to_numpy(float)[:, None]
            cols += [fem, A * fem]
        cols += [dummies(fr["centre"], 50), fr[["season_sin", "season_cos", "blood_time", "fasting_h"]].to_numpy(float), dummies(fr["ppp_group"])]
        base = np.column_stack(cols)
        assert np.isfinite(base).all()
        sd_ = base.std(0); base = base[:, sd_ > 0]
        self.base = (base - base.mean(0)) / base.std(0)
        self.plate = pd.factorize(fr["olink_plate"])[0]
        self.V, self.idx, self.blocks = [], {}, []
        z = lambda v: (v - v.mean()) / v.std()
        for m in range(1, N_IMP + 1):
            d = mi[mi["imp"] == m].set_index("eid").reindex(fr["eid"]); assert d["bmi"].notna().all()
            blk = {}

            def put(name, arr):
                arr = np.asarray(arr, float); arr = arr[:, None] if arr.ndim == 1 else arr
                i0 = len(self.V); self.V.extend(arr.T); blk[name] = list(range(i0, i0 + arr.shape[1]))
            put("eth", dummies(d["ethnic4"])); put("edu", dummies(d["edu_rank"].astype(int)))
            put("smoke", np.column_stack([dummies(d["smoking"].astype(int)), z(d["pack_years"].to_numpy(float))]))
            put("alcohol", dummies(d["alcohol_freq"].astype(int))); put("bmi", z(d["bmi"].to_numpy(float)))
            put("pa", dummies(d["ipaq"].astype(int))); put("townsend", z(d["townsend"].to_numpy(float)))
            put("income", dummies(d["hh_income"].astype(int)))
            self.blocks.append(blk)
        self.add("work", fr["working_at_blood"].to_numpy(float))
        for b in self.blocks: b["work"] = [self.idx["work"]]

    def add(self, name, values):
        """Register a variable (exposure or adjustment variable); NaN allowed."""
        if name in self.idx: return self.idx[name]
        v = np.asarray(values, float); assert len(v) == self.n
        self.idx[name] = len(self.V); self.V.append(v)
        return self.idx[name]

    def col(self, name):
        if name not in self.idx: self.add(name, self.fr[name].to_numpy(float))
        return self.idx[name]

    def residualise(self, names, model="M1", imp=0, rows=None):
        """Named variables residualised on plate + base + the model's covariates (one imputed set).
        Used for exposure partial correlations and VIFs; missing values set to the column mean."""
        rows = np.ones(self.n, bool) if rows is None else np.asarray(rows, bool)
        cols = [self.col(v) for v in names]
        V = np.column_stack(self.V)[rows]
        a = [c for blk in MODELS[model] for c in self.blocks[imp][blk]]
        Z = np.column_stack([pd.get_dummies(self.plate[rows]).to_numpy(float), self.base[rows], V[:, a]])
        Q = _qr_basis(Z)
        E = V[:, cols]; E = np.where(np.isfinite(E), E, np.nanmean(E, 0)); E = E - E.mean(0)
        return E - Q @ (Q.T @ E)

    def fit(self, specs, rows=None, n_jobs=10, label="", cols=None):
        """specs: list of dicts
             tag    label carried to the output
             expo   list of variable names
             model  key of MODELS
             adj    extra adjustment variable names (optional)
             joint  True: expo terms fitted jointly (default False: one at a time)
             wald   optional list of expo names tested jointly (joint specs only); adds a row with term "wald"
           rows: optional boolean mask over the frame; cols: optional protein (column) indices.
           Returns a long DataFrame: tag, term, model, gene, beta, se, n, z, p (pooled over imputations;
           for the "wald" rows beta = chi-square statistic, se = df)."""
        t0 = time.time()
        rows = np.ones(self.n, bool) if rows is None else np.asarray(rows, bool)
        cols = np.arange(self.Y.shape[1]) if cols is None else np.asarray(cols)
        split = []
        for s in specs:                         # one-at-a-time exposures keep their own samples
            if s.get("joint") or len(s["expo"]) <= 1: split.append(dict(s)); continue
            pats = {}
            for v in s["expo"]: pats.setdefault(np.isfinite(self.V[self.col(v)]).tobytes(), []).append(v)
            split += [{**s, "expo": vs} for vs in pats.values()]
        specs = split
        for s in specs:
            s["_e"] = [self.col(v) for v in s["expo"]]; s["_a"] = [self.col(v) for v in s.get("adj", [])]
        V = np.column_stack(self.V)
        groups = {}
        for i, s in enumerate(specs):
            ok = rows & np.isfinite(V[:, s["_e"] + s["_a"]]).all(1) if (s["_e"] + s["_a"]) else rows
            groups.setdefault(ok.tobytes(), (ok, []))[1].append(i)
        out = []
        for ok, members in groups.values():
            keys, plan_single, plan_joint = {}, {}, {}
            for i in members:
                s = specs[i]
                for m in range(N_IMP):
                    k = (m, s["model"], tuple(s["_a"]))
                    keys.setdefault(k, len(keys))
                    (plan_joint if s.get("joint") else plan_single).setdefault(k, []).append(i)
            used = sorted({c for (m, model, a) in keys for blk in MODELS[model] for c in self.blocks[m][blk]}
                          | {c for i in members for c in specs[i]["_e"] + specs[i]["_a"]})
            pos = {c: j for j, c in enumerate(used)}
            plan, layout = [], []
            for k in keys:
                m, model, a = k
                adj = np.array([pos[c] for blk in MODELS[model] for c in self.blocks[m][blk]] + [pos[c] for c in a], int)
                sing = [(i, c) for i in plan_single.get(k, []) for c in specs[i]["_e"]]
                joints = [np.array([pos[c] for c in specs[i]["_e"]], int) for i in plan_joint.get(k, [])]
                plan.append((adj, np.array([pos[c] for _, c in sing], int), joints))
                layout.append((k, sing, plan_joint.get(k, [])))
            Vs = np.ascontiguousarray(V[ok][:, used]); Ys = self.Y[ok][:, cols]; base = self.base[ok]; plate = pd.factorize(self.plate[ok])[0]
            complete = np.isfinite(Ys).all()
            nchunk = max(1, min(n_jobs * (1 if complete else 3), Ys.shape[1] // 20 or 1))
            chunks = np.array_split(np.arange(Ys.shape[1]), nchunk)
            parts = Parallel(n_jobs=min(n_jobs, nchunk))(delayed(_fit_chunk)(Ys[:, ch], base, plate, Vs, plan) for ch in chunks)
            N = np.concatenate([p[1] for p in parts])
            acc, jacc = {}, {}
            for a, (k, sing, jspecs) in enumerate(layout):
                B = np.vstack([p[0][a][0] for p in parts]); S = np.vstack([p[0][a][1] for p in parts])
                for t, (i, c) in enumerate(sing): acc.setdefault((i, c), []).append((B[:, t], S[:, t]))
                for t, i in enumerate(jspecs):
                    Bj = np.vstack([p[0][a][2][t] for p in parts]); Cj = np.concatenate([p[0][a][3][t] for p in parts])
                    jacc.setdefault(i, []).append((Bj, Cj))
            names = {v: k for k, v in self.idx.items()}
            genes = self.genes[cols]
            for (i, c), lst in acc.items():
                b = np.array([x[0] for x in lst]); s2 = np.array([x[1] for x in lst]) ** 2
                beta = b.mean(0); T = s2.mean(0) + (1 + 1 / len(lst)) * (b.var(0, ddof=1) if len(lst) > 1 else 0)
                se = np.sqrt(T); zz = beta / se
                out.append(pd.DataFrame({"tag": specs[i].get("tag", ""), "term": names[c], "model": specs[i]["model"], "gene": genes,
                                         "beta": beta, "se": se, "n": N, "z": zz, "p": 2 * stats.norm.sf(np.abs(zz))}))
            for i, lst in jacc.items():
                s = specs[i]; m_ = len(lst)
                Bm = np.stack([x[0] for x in lst]); Cm = np.stack([x[1] for x in lst])          # imp x P x k (x k)
                qbar = Bm.mean(0); Ubar = Cm.mean(0)
                dev = Bm - qbar
                Bv = np.einsum("mpi,mpj->pij", dev, dev) / max(m_ - 1, 1)
                T = Ubar + (1 + 1 / m_) * Bv
                se = np.sqrt(np.einsum("pii->pi", T))
                for u, c in enumerate(s["_e"]):
                    zz = qbar[:, u] / se[:, u]
                    out.append(pd.DataFrame({"tag": s.get("tag", ""), "term": names[c], "model": s["model"], "gene": genes,
                                             "beta": qbar[:, u], "se": se[:, u], "n": N, "z": zz, "p": 2 * stats.norm.sf(np.abs(zz))}))
                if s.get("wald"):
                    w = [s["expo"].index(v) for v in s["wald"]]
                    stat = np.full(len(genes), np.nan)
                    for g in range(len(genes)):
                        bq = qbar[g, w]; Tq = T[g][np.ix_(w, w)]
                        if np.all(np.isfinite(bq)) and np.all(np.isfinite(Tq)):
                            stat[g] = float(bq @ np.linalg.solve(Tq, bq))
                    out.append(pd.DataFrame({"tag": s.get("tag", ""), "term": "wald", "model": s["model"], "gene": genes,
                                             "beta": stat, "se": float(len(w)), "n": N, "z": np.nan, "p": stats.chi2.sf(stat, len(w))}))
        who = "pooled" if self.sex is None else self.sex
        print(f"  [{who}, {self.sample}] fit {label}: {len(specs)} specs, {len(groups)} sample pattern(s), {time.time() - t0:.0f}s", flush=True)
        return pd.concat(out, ignore_index=True)
