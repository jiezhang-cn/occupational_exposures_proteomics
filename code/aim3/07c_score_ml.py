"""Part 3 (protocol v0.4, sections 6.6.3-6.6.5; revision of 2026-11-30), step 7c. Non-linear algorithms for the score.

Same outer folds, same target T (fold-specific v, 07b) and same screened proteins as the elastic net (6.6.3).
Tuning inside the outer training rows, 50 random configurations per algorithm (seed 20261130 + fold):
  LightGBM        learning rate 10^U(-2,-1), leaves 7-63, minimum leaf size 10-100, feature fraction 0.1-0.8; row
                  subsampling 0.8. Inner 5-fold CV with early stopping (50 rounds, at most 5,000 rounds); refit on the
                  outer training rows with the mean of the inner best numbers of rounds.
  Random forest   candidate proteins per split 0.02-0.33 (fraction), minimum leaf size 5-50; tuned on the out-of-bag
                  R^2 with 200 trees; final model 500 trees.
  SVR (RBF)       C 10^U(-1,1.5), gamma 10^U(-1.5,0.5)/p, epsilon 0.05-0.5; inner 5-fold CV (precomputed kernel).
Permutation importance (6.6.5), in every outer test fold: each screened protein permuted once (fixed seed), increase
of the test-fold squared error; proteins not screened in a fold contribute 0. Averaged over the 10 folds in 07d.
Fold 0 = final model on the whole training set (saved for the application set, 08).

Version "xp30" (6.6.6; only for the main score when it is non-linear, decided in 07d): the same procedure on the
screened proteins with an Eldjarn cross-platform rho >= 0.30 (07b's f<k>_sel_xp30.txt).

Each (algorithm, version, fold) is cached in data/derived/aim3v04b_score/ml/<alg>_<version>_f<k>.pkl, so an
interrupted run resumes.
Output  results/aim3/score/ml_oof_<version>.csv, ml_tuning_<version>.csv, ml_importance_<version>.csv.gz
        results/aim3/score/final_<alg>_<version>.(txt|joblib)
Run from the project root:  python code/aim3/07c_score_ml.py <lgbm|rf|svr|all> [version] [n_jobs]
"""
import os, sys, time, json, pickle
import numpy as np, pandas as pd
from joblib import Parallel, delayed

D = "data/derived/aim3v04b_score"; CACHE = f"{D}/ml"; OUT = "results/aim3/score"
SEED, N_CFG, N_INNER, N_FOLD = 20261130, 50, 5, 10


def load(k, P, version):
    fo = pd.read_csv(f"{D}/folds.csv"); n = len(fo)
    X = np.fromfile(f"{D}/f{k}_X.f32", dtype="float32").reshape(P, n).T
    T = pd.read_csv(f"{D}/f{k}_T.csv")["T"].to_numpy()
    sel = np.atleast_1d(np.loadtxt(f"{D}/f{k}_sel_{version}.txt", dtype=int)) - 1
    return fo, np.ascontiguousarray(X[:, sel], dtype="float64"), T, sel


def inner_folds(n, seed):
    r = np.random.default_rng(seed); f = np.empty(n, int); f[r.permutation(n)] = np.arange(n) % N_INNER
    return f


def mse(a, b): return float(np.mean((a - b) ** 2))


# ---------------------------------------------------------------- LightGBM
def lgb_eval(Xtr, ytr, inner, cfg):
    import warnings; warnings.simplefilter("ignore")          # lightgbm 4.7 deprecation notice for eval_set
    import lightgbm as lgb
    err, its = [], []
    for g in range(N_INNER):
        a, b = inner != g, inner == g
        m = lgb.LGBMRegressor(n_estimators=5000, subsample=0.8, subsample_freq=1, n_jobs=1, verbose=-1, random_state=SEED, **cfg)
        m.fit(Xtr[a], ytr[a], eval_set=[(Xtr[b], ytr[b])], callbacks=[lgb.early_stopping(50, verbose=False)])
        its.append(m.best_iteration_); err.append(mse(m.predict(Xtr[b], num_iteration=m.best_iteration_), ytr[b]))
    return float(np.mean(err)), int(round(np.mean(its)))


def fit_lgbm(Xtr, ytr, r, inner, nj):
    import lightgbm as lgb
    cfgs = [dict(learning_rate=float(10 ** r.uniform(-2, -1)), num_leaves=int(r.integers(7, 64)), min_child_samples=int(r.integers(10, 101)),
                 colsample_bytree=float(r.uniform(0.1, 0.8))) for _ in range(N_CFG)]
    ev = Parallel(n_jobs=nj)(delayed(lgb_eval)(Xtr, ytr, inner, c) for c in cfgs)
    b = int(np.argmin([e[0] for e in ev])); c = cfgs[b]
    m = lgb.LGBMRegressor(n_estimators=max(ev[b][1], 10), subsample=0.8, subsample_freq=1, n_jobs=nj, verbose=-1, random_state=SEED, **c).fit(Xtr, ytr)
    return m, {**c, "n_estimators": ev[b][1]}, ev[b][0]


# ---------------------------------------------------------------- random forest
def fit_rf(Xtr, ytr, r, inner, nj):
    from sklearn.ensemble import RandomForestRegressor
    cfgs = [dict(max_features=float(r.uniform(0.02, 0.33)), min_samples_leaf=int(r.integers(5, 51))) for _ in range(N_CFG)]
    ev = []
    for c in cfgs:
        m = RandomForestRegressor(n_estimators=200, oob_score=True, n_jobs=nj, random_state=SEED, **c).fit(Xtr, ytr)
        ev.append(float(m.oob_score_)); del m
    b = int(np.argmax(ev)); c = cfgs[b]
    m = RandomForestRegressor(n_estimators=500, n_jobs=nj, random_state=SEED, **c).fit(Xtr, ytr)
    return m, c, ev[b]


# ---------------------------------------------------------------- SVR
def sqdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0)


def svr_eval(d2, ytr, inner, cfg):
    from sklearn.svm import SVR
    err = []
    K = np.exp(-cfg["gamma"] * d2)
    for g in range(N_INNER):
        a, b = np.where(inner != g)[0], np.where(inner == g)[0]
        m = SVR(kernel="precomputed", C=cfg["C"], epsilon=cfg["epsilon"], cache_size=1000).fit(K[np.ix_(a, a)], ytr[a])
        err.append(mse(m.predict(K[np.ix_(b, a)]), ytr[b]))
    return float(np.mean(err))


class SVRModel:
    """RBF SVR stored as support vectors, dual coefficients, intercept and gamma (predicts from raw features)."""
    def __init__(self, sv, coef, b, gamma): self.sv, self.coef, self.b, self.gamma = sv, coef, b, gamma

    def predict(self, X, chunk=4000):
        out = np.empty(len(X))
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = np.exp(-self.gamma * sqdist(X[s:s + chunk], self.sv)) @ self.coef + self.b
        return out


def fit_svr(Xtr, ytr, r, inner, nj):
    from sklearn.svm import SVR
    p = Xtr.shape[1]
    cfgs = [dict(C=float(10 ** r.uniform(-1, 1.5)), gamma=float(10 ** r.uniform(-1.5, 0.5) / p), epsilon=float(r.uniform(0.05, 0.5))) for _ in range(N_CFG)]
    d2 = sqdist(Xtr, Xtr)
    ev = Parallel(n_jobs=nj, max_nbytes="1M")(delayed(svr_eval)(d2, ytr, inner, c) for c in cfgs)
    b = int(np.argmin(ev)); c = cfgs[b]
    m = SVR(kernel="precomputed", C=c["C"], epsilon=c["epsilon"], cache_size=2000).fit(np.exp(-c["gamma"] * d2), ytr)
    mod = SVRModel(Xtr[m.support_].copy(), m.dual_coef_.ravel().copy(), float(m.intercept_[0]), c["gamma"])
    return mod, c, ev[b]


# ---------------------------------------------------------------- permutation importance
def perm_importance(alg, model, Xte, yte, seed, block=20):
    r = np.random.default_rng(seed)
    base = mse(model.predict(Xte), yte)
    p, n = Xte.shape[1], len(Xte)
    perms = [r.permutation(n) for _ in range(p)]
    imp = np.empty(p)
    if alg == "svr":
        D2 = sqdist(Xte, model.sv)
        for j in range(p):
            dj = (Xte[:, j, None] - model.sv[None, :, j]) ** 2
            djp = (Xte[perms[j], j, None] - model.sv[None, :, j]) ** 2
            pred = np.exp(-model.gamma * (D2 - dj + djp)) @ model.coef + model.b
            imp[j] = mse(pred, yte) - base
        return imp, base
    for s in range(0, p, block):
        js = list(range(s, min(p, s + block)))
        Xs = np.tile(Xte, (len(js), 1))
        for t, j in enumerate(js): Xs[t * n:(t + 1) * n, j] = Xte[perms[j], j]
        pr = model.predict(Xs)
        for t, j in enumerate(js): imp[j] = mse(pr[t * n:(t + 1) * n], yte) - base
    return imp, base


FIT = {"lgbm": fit_lgbm, "rf": fit_rf, "svr": fit_svr}
NAME = {"lgbm": "LightGBM", "rf": "Random forest", "svr": "SVR"}


def run(alg, k, P, version, nj):
    path = f"{CACHE}/{alg}_{version}_f{k}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    t0 = time.time()
    fo, X, T, sel = load(k, P, version)
    tr = fo["fold"].to_numpy() != k; te = ~tr
    r = np.random.default_rng(SEED + k + {"lgbm": 0, "rf": 1000, "svr": 2000}[alg])
    inner = inner_folds(int(tr.sum()), SEED + k)
    model, params, metric = FIT[alg](X[tr], T[tr], r, inner, nj)
    res = dict(alg=alg, version=version, fold=k, params=params, inner_metric=metric, sel=sel, seconds=None)
    if te.any():
        res["eid"] = fo.loc[te, "eid"].to_numpy(); res["pred"] = model.predict(X[te]); res["T"] = T[te]
        res["imp"], res["base_mse"] = perm_importance(alg, model, X[te], T[te], SEED + k)
    else:
        if alg == "lgbm": model.booster_.save_model(f"{OUT}/final_lgbm_{version}.txt")
        import joblib; joblib.dump(dict(model=model, sel=sel, params=params), f"{OUT}/final_{alg}_{version}.joblib", compress=3)
    res["seconds"] = time.time() - t0
    pickle.dump(res, open(path, "wb"))
    return res


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    algs = ["lgbm", "rf", "svr"] if sys.argv[1] == "all" else ([] if sys.argv[1] == "collect" else sys.argv[1].split(","))
    version = sys.argv[2] if len(sys.argv) > 2 else "main"
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    P = int(open(f"{D}/dims.txt").read())
    genes = pd.read_csv("data/derived/aim3v04b_prot_genes.csv")["gene"].to_numpy()[:P]
    t00 = time.time()
    order = list(range(1, N_FOLD + 1)) + [0]
    if os.environ.get("AIM3_FOLD_ORDER") == "reverse": order = order[::-1]   # a second process can work from the other end
    for alg in algs:
        for k in order:
            lock = f"{CACHE}/{alg}_{version}_f{k}.lock"
            if not os.path.exists(f"{CACHE}/{alg}_{version}_f{k}.pkl") and os.path.exists(lock):
                print(f"{alg} {version} fold {k}: running in another process, skipped", flush=True); continue
            open(lock, "w").close()
            res = run(alg, k, P, version, nj)
            if os.path.exists(lock): os.remove(lock)
            print(f"{alg} {version} fold {k}: inner {res['inner_metric']:.4f} {json.dumps(res['params'])} "
                  f"{res['seconds']:.0f}s (total {time.time() - t00:.0f}s)", flush=True)
    # collect every algorithm whose 11 folds are cached
    oof, tun, imp = [], [], []
    for alg in ("lgbm", "rf", "svr"):
        paths = [f"{CACHE}/{alg}_{version}_f{k}.pkl" for k in range(0, N_FOLD + 1)]
        if not all(os.path.exists(p) for p in paths): continue
        for p in paths:
            r = pickle.load(open(p, "rb"))
            tun.append(dict(algorithm=NAME[alg], fold=r["fold"], params=json.dumps(r["params"]), inner_metric=r["inner_metric"],
                            n_screened=len(r["sel"]), seconds=r["seconds"]))
            if r["fold"] == 0: continue
            oof.append(pd.DataFrame({"algorithm": alg, "eid": r["eid"], "fold": r["fold"], "T": r["T"], "score": r["pred"]}))
            imp.append(pd.DataFrame({"algorithm": alg, "fold": r["fold"], "gene": genes[r["sel"]], "imp": r["imp"]}))
    if oof:
        O = pd.concat(oof); O.pivot_table(index=["eid", "fold"], columns="algorithm", values="score").add_prefix("score_").reset_index() \
            .to_csv(f"{OUT}/ml_oof_{version}.csv", index=False)
        pd.DataFrame(tun).to_csv(f"{OUT}/ml_tuning_{version}.csv", index=False)
        pd.concat(imp).to_csv(f"{OUT}/ml_importance_{version}.csv.gz", index=False)
        print(O.groupby("algorithm").apply(lambda g: np.corrcoef(g["T"], g["score"])[0, 1]).to_string())
