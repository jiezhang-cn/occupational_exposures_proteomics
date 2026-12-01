"""Part 3 (protocol v0.4, section 6.5; revision of 2026-11-30), step 6. Single-protein mediation in the training set, sexes pooled.

Triples   exposure (D1-D5) x protein x outcome with the protein M1 FDR q < 0.05 for the exposure (Part 2, pooled)
          and atlas FDR q < 0.05 for the outcome (05_atlas.py, main analysis); outcomes with >= 100 incident events
          in the training set after T_q. Risk-concordant and discordant triples are both tested.
Sample    training set, people without the outcome at T_q (field 22500). Proteins: inverse normal transformed in the
          training set (both sexes), technical covariates removed (04_proteins.py).
Models    mediator  protein ~ exposure + age (restricted cubic spline, 4 knots at the 5/35/65/95th percentiles of age at
                    blood draw in the training set) + sex + age spline x sex + assessment centre + ethnic group + highest
                    qualification (missing as a category) + in work in the blood-draw year; OLS, HC1 SE         -> a
          outcome   Cox, age time scale, delayed entry at T_q, strata = assessment centre x sex, + ethnic group,
                    qualification, in work; exposure + protein                                              -> b, c'
          total     same Cox without the protein                                                            -> c
Effects   indirect a*b (log HR per SD of exposure), delta-method SE; BH over all triples.
          Proportion mediated a*b / (a*b + c') reported when c has q < 0.05 (BH over exposure x outcome pairs) and a*b
          has the sign of c.
          Significant triples: 1,000 person-level bootstrap resamples (shared across triples), all three models
          refitted, percentile 95% CI of a*b (and of the proportion when reported). Per resample and outcome the risk
          sets are built once; a by least squares for all proteins of a dimension at once; the outcome model by
          quasi-Newton warm-started from the resample's total-effect model (same maximum as a cold Newton fit).
Sensitivity  significant triples refitted with the lifestyle / socioeconomic block added to all models (Part 2
          imputations of the main set, 5 sets, Rubin's rules; 6.10).
Output    results/aim3/mediation/mediation_long.csv.gz, total_effects.csv
Run from the project root:  python code/aim3/06_mediation.py [n_jobs]
"""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "code/aim3"); sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from cox import CoxData, wald_p, dummies, ols_hc1
from common import D, PFX, A2, SEED, DIMS, MIN_EVENTS, SRC_CENS, load_frame, follow_up, strata, bh, LIFE_NUM, LIFE_CAT, prune_cols, part2_m1
from engine import rcs

OUT = "results/aim3/mediation"
N_BOOT = 1000
NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def _centre(d):
    v = d["centre"].astype(str); vc = v.value_counts()
    v = v.where(~v.isin(vc[vc < 50].index), "pooled"); vc = v.value_counts()
    return np.column_stack([(v == L).to_numpy(float) for L in vc.index[1:]])


def designs(d, life=None):
    """Linear-model design (with intercept) and Cox covariates for frame rows d."""
    A = rcs(d["age_blood"].to_numpy(float)); fem = d["female"].to_numpy(float)[:, None]
    eth, edu = dummies(d["ethnic4"]), dummies(d["edu_rank"])
    work = d["working_at_blood"].to_numpy(float)[:, None]
    cox = np.column_stack([eth, edu, work])
    lin = np.column_stack([np.ones(len(d)), A, fem, A * fem, _centre(d), eth, edu, work])
    if life is not None:
        z = lambda v: (v - v.mean()) / v.std()
        L = np.column_stack([z(life[c].to_numpy(float)) for c in ["pack_years", "bmi", "townsend"]] +
                            [dummies(life[c].astype(int)) for c in ["smoking", "alcohol_freq", "ipaq", "hh_income"]])
        cox = np.column_stack([cox, L]); lin = np.column_stack([lin, L])
    return lin, cox - cox.mean(0)


def fit_triple(x, z, surv, lin, cox, strat, rows):
    """a, b, c' on the given row indices (may contain repeats)."""
    entry, exit_, event = surv
    m = rows
    a, sa = ols_hc1(z[m], np.column_stack([x[m], lin[m]]))
    cd = CoxData(entry[m], exit_[m], event[m], strat[m])
    r = cd.fit(np.column_stack([x[m], z[m], prune_cols(cox[m], event[m])]))
    return a[0], sa[0], r["beta"][1], r["se"][1], r["beta"][0], r["se"][0], len(m), int(event[m].sum())


def boot_outcome(surv, okr, groups, X, Z, lin, cox, strat, draws):
    """Bootstrap of all significant triples of one outcome over the given resamples.
    groups: list of (k, protein columns, triple ids). For each resample (rows = draws restricted to people at risk):
    a = OLS coefficient of the dimension for every protein of the group at once (same design as fit_triple);
    outcome model fitted by warm-started quasi-Newton from the total-effect model of the same resample (same maximum
    as fit_triple). Returns {triple id: array (n_draws, 2) of (a*b, c')}; failed fits are NaN."""
    entry, exit_, event = surv
    okm = np.zeros(len(X), bool); okm[okr] = True
    out = {t: np.full((len(draws), 2), np.nan) for _, _, ids in groups for t in ids}
    for bi, B in enumerate(draws):
        R = B[okm[B]]
        try:
            cd = CoxData(entry[R], exit_[R], event[R], strat[R]); C = prune_cols(cox[R], event[R]); L = lin[R]
        except Exception:
            continue
        for k, cols, ids in groups:
            x = X[R, k]
            try:
                coef, *_ = np.linalg.lstsq(np.column_stack([x, L]), Z[np.ix_(R, cols)], rcond=None); a = coef[0]
                tf = cd.fit(np.column_stack([x, C])); b0, Hcc = tf["beta"], tf["info"]
            except Exception:
                continue
            for t, j in enumerate(cols):
                try:
                    r = cd.fit(np.column_stack([Z[R, j], x, C]), beta0=np.concatenate([[0.0], b0]), Hcc=Hcc, need_se=False)
                    out[ids[t]][bi] = (a[t] * r["beta"][0], r["beta"][1])
                except Exception:
                    pass
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t00 = time.time()
    fr, ev, cat = load_frame()
    genes = pd.read_csv(f"{D}/{PFX}prot_genes.csv")["gene"].to_numpy(); gi = {g: j for j, g in enumerate(genes)}
    x_all = pd.read_csv(f"{D}/{A2}frame.csv.gz", usecols=["eid"] + [f"x_{k}" for k in DIMS]).set_index("eid")
    pw = part2_m1("main"); pw = pw[pw["q"] < .05]
    at = pd.read_csv("results/aim3/atlas/atlas_long.csv.gz")
    at = at[(at["analysis"] == "main") & (at["q"] < .05)]
    mi2 = pd.read_csv(f"{D}/{A2}covar_mi.csv.gz"); mi2 = mi2[mi2["set"] == "main"]
    rng = np.random.default_rng(SEED)

    Z = np.load(f"{D}/{PFX}prot_training.npy").astype(float)
    e_ids = pd.read_csv(f"{D}/{PFX}prot_training_eid.csv")["eid"].to_numpy()
    idx = np.where(fr["training"] == 1)[0]
    assert (fr["eid"].to_numpy()[idx] == e_ids).all()
    d = fr.iloc[idx].reset_index(drop=True); evs = ev.iloc[idx].reset_index(drop=True)
    X = x_all.loc[d["eid"], [f"x_{k}" for k in DIMS]].to_numpy(float)
    lin, cox = designs(d)
    st = strata(d); n = len(d)
    draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    outs = []
    for _, o in cat.iterrows():
        entry, exit_, event, ok = follow_up(d, evs[o["outcome"]], "date_tq", SRC_CENS[o["source"]])
        if o["sex"] != "both": ok &= (d["sex"] == o["sex"]).to_numpy()
        if event[ok].sum() < MIN_EVENTS: continue
        outs.append((o, (entry, exit_, event), np.where(ok)[0]))
    print("outcomes with >= 100 events in the training set:", [o["abbr"] for o, _, _ in outs], flush=True)

    tot = []
    for o, surv, okr in outs:
        cd = CoxData(surv[0][okr], surv[1][okr], surv[2][okr], st[okr])
        for k, e in enumerate(DIMS):
            r = cd.fit(np.column_stack([X[okr, k], prune_cols(cox[okr], surv[2][okr])]))
            tot.append(dict(exposure=e, outcome=o["outcome"], c=r["beta"][0], c_se=r["se"][0], n=r["n"], events=r["events"]))
    T = pd.DataFrame(tot); T["c_p"] = wald_p(T["c"], T["c_se"]); T["c_q"] = bh(T["c_p"])
    T.to_csv(f"{OUT}/total_effects.csv", index=False)
    print("total effects with q < 0.05:", int((T["c_q"] < .05).sum()), "of", len(T), flush=True)

    jobs = []
    for o, surv, okr in outs:
        pg = set(at[at["outcome"] == o["outcome"]]["gene"])
        for k, e in enumerate(DIMS):
            eg = set(pw[pw["exposure"] == e]["gene"])
            for g in sorted(eg & pg):
                jobs.append((o["outcome"], e, k, g, surv, okr))
    print("candidate triples:", len(jobs), flush=True)
    stage1 = f"{OUT}/_stage1_fits.csv.gz"
    if os.path.exists(stage1):
        R = pd.read_csv(stage1)[["a", "a_se", "b", "b_se", "c_prime", "c_prime_se", "n", "events"]]
        assert len(R) == len(jobs)
    else:
        res = Parallel(n_jobs=NJ, batch_size=8)(delayed(fit_triple)(X[:, k], Z[:, gi[g]], surv, lin, cox, st, okr)
                                                for (_, _, k, g, surv, okr) in jobs)
        R = pd.DataFrame(res, columns=["a", "a_se", "b", "b_se", "c_prime", "c_prime_se", "n", "events"])
        R.to_csv(stage1, index=False)
    R.insert(0, "gene", [j[3] for j in jobs]); R.insert(0, "outcome", [j[0] for j in jobs]); R.insert(0, "exposure", [j[1] for j in jobs])
    R["ab"] = R["a"] * R["b"]; R["ab_se"] = np.sqrt(R["b"] ** 2 * R["a_se"] ** 2 + R["a"] ** 2 * R["b_se"] ** 2)
    R["ab_p"] = wald_p(R["ab"], R["ab_se"]); R["ab_q"] = bh(R["ab_p"])
    R = R.merge(T[["exposure", "outcome", "c", "c_se", "c_p", "c_q"]], on=["exposure", "outcome"], how="left")
    rep = (R["c_q"] < .05) & (np.sign(R["ab"]) == np.sign(R["c"]))
    R["proportion"] = np.where(rep, R["ab"] / (R["ab"] + R["c_prime"]), np.nan)
    sig = np.where(R["ab_q"] < .05)[0]
    print("significant triples:", len(sig), f"{time.time() - t00:.0f}s", flush=True)
    for c in ["ab_lo", "ab_hi", "prop_lo", "prop_hi", "boot_failed", "ab_life", "ab_life_se"]: R[c] = np.nan
    if len(sig):
        okr_of = {o["outcome"]: okr for o, _, okr in outs}; surv_of = {o["outcome"]: sv for o, sv, _ in outs}
        bjobs = []
        for oc in R.loc[sig, "outcome"].unique():
            si = [i for i in sig if R.loc[i, "outcome"] == oc]
            groups = []
            for k, e in enumerate(DIMS):
                ids = [i for i in si if R.loc[i, "exposure"] == e]
                if ids: groups.append((k, [gi[R.loc[i, "gene"]] for i in ids], ids))
            for ch in np.array_split(np.arange(N_BOOT), 10):
                bjobs.append((oc, groups, ch))
        print("bootstrap jobs:", len(bjobs), f"{time.time() - t00:.0f}s", flush=True)
        parts = Parallel(n_jobs=NJ, verbose=5)(delayed(boot_outcome)(surv_of[oc], okr_of[oc], groups, X, Z, lin, cox, st, [draws[c] for c in ch])
                                              for oc, groups, ch in bjobs)
        BOOT = {i: np.full((N_BOOT, 2), np.nan) for i in sig}
        for (oc, groups, ch), part in zip(bjobs, parts):
            for i, arr in part.items(): BOOT[i][ch] = arr
        for i in sig:
            B = BOOT[i]; okb = np.isfinite(B).all(1)          # resamples whose fits failed are dropped and counted
            R.loc[i, "boot_failed"] = int((~okb).sum())
            R.loc[i, ["ab_lo", "ab_hi"]] = np.percentile(B[okb, 0], [2.5, 97.5])
            if np.isfinite(R.loc[i, "proportion"]):
                pr = B[okb, 0] / (B[okb, 0] + B[okb, 1])
                R.loc[i, ["prop_lo", "prop_hi"]] = np.percentile(pr, [2.5, 97.5])
        print("bootstrap done", f"{time.time() - t00:.0f}s", flush=True)
        est = np.zeros((5, len(sig))); var = np.zeros((5, len(sig)))
        for m in range(5):
            life = mi2[mi2["imp"] == m + 1].set_index("eid").loc[d["eid"]]
            linL, coxL = designs(d, life)
            rr = np.array(Parallel(n_jobs=NJ, batch_size=8)(delayed(fit_triple)(X[:, jobs[i][2]], Z[:, gi[jobs[i][3]]], jobs[i][4], linL, coxL, st, jobs[i][5])
                                                            for i in sig))
            est[m] = rr[:, 0] * rr[:, 2]; var[m] = rr[:, 2] ** 2 * rr[:, 1] ** 2 + rr[:, 0] ** 2 * rr[:, 3] ** 2
        qb = est.mean(0); Tv = var.mean(0) + 1.2 * est.var(0, ddof=1)
        R.loc[sig, "ab_life"] = qb; R.loc[sig, "ab_life_se"] = np.sqrt(Tv)
    R.to_csv(f"{OUT}/mediation_long.csv.gz", index=False)
    s = R.assign(sig=R["ab_q"] < .05).groupby("exposure")["sig"].agg(["size", "sum"])
    print(s.to_string()); print(f"done {time.time() - t00:.0f}s")
