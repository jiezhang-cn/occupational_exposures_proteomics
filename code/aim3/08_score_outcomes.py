"""Part 3 (protocol v0.4, sections 6.6.5, 6.7, 6.10; revision of 2026-11-30), step 8. Score and disease / death.

Application set (6.7.1; no employment history, no member of the training set)
  Score     the final model of the main algorithm (07d decision) applied to the application-set protein matrix (07a:
            inverse normal transform in the set, M1 covariates available in the set removed, SD 1); standardised in the
            set. Also: the cross-platform version (xp30) of the main algorithm, the elastic-net xp30 version when the
            main score is non-linear, and the final models of the other three algorithms (sensitivity, 6.10).
  Model     Cox, age time scale from blood draw, strata = assessment centre x sex, + ethnic group and highest
            qualification (missing as a category); score per SD; outcomes with >= 100 events in the set; BH over outcomes
            within analysis. Proportional hazards: 08b_zph.R from the exported data.
  Random    random-protein control (Li et al. 2026): the final model unchanged, each input protein replaced by a different
            panel protein drawn without replacement; 1,000 draws (linear score) or 200 (non-linear; computing time);
            percentile of the score's log HR among the random log HRs. Reported in a supplementary table only (Fig. 5 no
            longer shows it; PI 2026-11-30).
  Sex       women and men separately (strata = centre), z = (logHR_F - logHR_M) / sqrt(SE_F^2 + SE_M^2) for outcomes
            analysed in both sexes (>= 100 events in each); BH.
  Sensitivity  + lifestyle / socioeconomic block (03_impute.R, 5 sets, Rubin's rules); people with the outcome within 2
            years of blood draw excluded; cross-platform and other-algorithm scores.
  Ventiles  observed event rate (events / people at risk) by score ventile among people at risk, and its Pearson r with
            the ventile (Fig. 5b; Li et al. use percentiles).
  Validity  (6.6.5) Spearman correlation of the score with the baseline-job D4 and D5 (occupation-level factor scores of
            Part 1 for the SOC2000 code of field 20277) and with baseline items 816, 806, 826, 3426, 767, 4825, in people
            in paid work at baseline with a job code; and with lifestyle / socioeconomic variables (observed values).
Training set (6.7.2; follow-up from T_q)
  Out-of-fold main score (standardised). Cox, strata = centre x sex, + ethnic group, qualification, in work in the blood-
  draw year: (1) score; (2) score + T; (3) T -> score -> outcome: a = OLS of score on T (+ M1 covariates, as 06), b = score
  log HR in (2), c' = T log HR in (2), c = T total effect; a*b with delta-method SE, BH over outcomes; proportion only when
  c has q < 0.05 and a*b the sign of c; 1,000 bootstrap resamples for triples with q(a*b) < 0.05.
Output   results/aim3/score/score_outcomes.csv, score_outcomes_sex.csv, score_outcomes_training.csv, random_scores.csv.gz,
         random_score_percentiles.csv, score_validity.csv, score_application.csv.gz, zph_input.csv.gz, ventiles.csv
Run from the project root:  python code/aim3/08_score_outcomes.py [n_jobs]
"""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "code/aim3"); sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
from scipy import stats
from cox import CoxData, wald_p, dummies, ols_hc1
from common import (D, PFX, SEED, MIN_EVENTS, SRC_CENS, load_frame, follow_up, strata, base_covariates, lifestyle_covariates,
                    bh, prune_cols)

OUT, SD_ = "results/aim3/score", f"{D}/{PFX}score"
NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 10
ALGS = ["en", "lgbm", "rf", "svr"]


def _register_svr_class():
    """07c saved the SVR model class from its __main__; make it resolvable when unpickling here."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("aim3_ml", "code/aim3/07c_score_ml.py"); ml = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ml)
    setattr(sys.modules["__main__"], "SVRModel", ml.SVRModel)


class Scorer:
    """Final model of one algorithm and version; predict() takes the full protein matrix (n x 2,916)."""
    def __init__(self, alg, version, genes):
        self.alg, self.version = alg, version
        if alg == "en":
            w = pd.read_csv(f"{OUT}/en_weights.csv"); w = w[(w["version"] == version) & (w["gene"] != "(Intercept)") & (w["weight"] != 0)]
            gi = pd.Series(np.arange(len(genes)), index=genes)
            self.cols, self.w = gi.loc[w["gene"]].to_numpy(), w["weight"].to_numpy()
        else:
            if alg == "svr": _register_svr_class()
            m = joblib.load(f"{OUT}/final_{alg}_{version}.joblib"); self.model, self.cols = m["model"], np.asarray(m["sel"])

    def predict(self, X, cols=None):
        c = self.cols if cols is None else cols
        if self.alg == "en": return X[:, c] @ self.w
        return self.model.predict(np.ascontiguousarray(X[:, c], dtype="float64"))


def zs(s): return (s - s.mean()) / s.std()


def cox_one(s, surv, ok, C, st, extra=None):
    cd = CoxData(surv[0][ok], surv[1][ok], surv[2][ok], st[ok])
    X = [s[ok]] + ([] if extra is None else [extra[ok]]) + [prune_cols(C[ok], surv[2][ok])]
    r = cd.fit(np.column_stack(X))
    return r["beta"], r["se"], r["n"], r["events"]


def rand_job(scorer, X, k, survs, C, st, seeds, P):
    out = []
    for sd in seeds:
        r = np.random.default_rng(sd)
        s = zs(scorer.predict(X, r.choice(P, k, replace=False)))
        out.append([cox_one(s, sv, ok, C, st)[0][0] for sv, ok in survs])
    return np.array(out)


def designs_training(d):
    sys.path.insert(0, "code/aim3")
    import importlib.util
    spec = importlib.util.spec_from_file_location("med", "code/aim3/06_mediation.py"); med = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(med)
    return med.designs(d)


if __name__ == "__main__":
    t00 = time.time()
    fr, ev, cat = load_frame()
    genes = pd.read_csv(f"{D}/{PFX}prot_genes.csv")["gene"].to_numpy()[:-1]; P = len(genes)
    dec = pd.read_csv(f"{OUT}/decision.csv").iloc[0]; main = dec["main"]
    print("main score:", dec["main_name"], "| OOF r", round(dec["r_main"], 3), "| passes threshold", dec["passes_threshold"], flush=True)
    if not bool(dec["passes_threshold"]):
        sys.exit("main-score OOF r < 0.10: sections 6.7 and 6.8 are not run (6.6.4 rule 5)")
    mi = pd.read_csv(f"{D}/{PFX}lifestyle_mi.csv.gz")
    occ = pd.read_csv("results/aim1/supplementary_data/occupation_scales_factors_soc2000.csv").set_index("soc4")

    # ---- application set -------------------------------------------------------------------------------
    d = fr[fr["application"] == 1].reset_index(drop=True); evs = ev[fr["application"] == 1].reset_index(drop=True)
    assert (pd.read_csv(f"{SD_}/app_eid.csv")["eid"].to_numpy() == d["eid"].to_numpy()).all()
    X = np.fromfile(f"{SD_}/app_X.f32", dtype="float32").reshape(P, len(d)).T.astype("float64")
    scorers = {"main": Scorer(main, "main", genes), "xp30": Scorer(main, "xp30", genes)}
    if main != "en": scorers["en_xp30"] = Scorer("en", "xp30", genes)
    for a in ALGS:
        if a != main and (a == "en" or os.path.exists(f"{OUT}/final_{a}_main.joblib")): scorers[f"alg_{a}"] = Scorer(a, "main", genes)
    sc = {k: zs(v.predict(X)) for k, v in scorers.items()}
    pd.DataFrame({"eid": d["eid"], "sex": d["sex"], **{f"score_{k}": v for k, v in sc.items()}}).to_csv(f"{OUT}/score_application.csv.gz", index=False)
    print("application scores:", {k: round(float(np.corrcoef(sc["main"], v)[0, 1]), 3) for k, v in sc.items()}, f"{time.time() - t00:.0f}s", flush=True)
    C0 = base_covariates(d); st = strata(d)
    lifeC = [np.column_stack([C0, lifestyle_covariates(mi[mi["imp"] == m].set_index("eid").loc[d["eid"]])]) for m in range(1, 6)]
    res, survs, labs, zph, vent, sexres = [], [], [], [], [], []
    for _, o in cat.iterrows():
        surv = follow_up(d, evs[o["outcome"]], "date_i0", SRC_CENS[o["source"]]); ok = surv[3].copy()
        if o["sex"] != "both": ok &= (d["sex"] == o["sex"]).to_numpy()
        if surv[2][ok].sum() < MIN_EVENTS: continue
        sv = surv[:3]; survs.append((sv, ok)); labs.append(o["outcome"])
        for k, s in sc.items():
            b, se, n, e = cox_one(s, sv, ok, C0, st)
            res.append(dict(analysis=k, outcome=o["outcome"], beta=b[0], se=se[0], n=n, events=e))
            if k == "main": hr_main = float(np.exp(b[0]))
        s2 = follow_up(d, evs[o["outcome"]], "date_i0", SRC_CENS[o["source"]], skip_years=2.0); ok2 = s2[3] & ok
        b, se, n, e = cox_one(sc["main"], s2[:3], ok2, C0, st)
        res.append(dict(analysis="excl2y", outcome=o["outcome"], beta=b[0], se=se[0], n=n, events=e))
        est, var = [], []
        for CL in lifeC:
            b, se, n, e = cox_one(sc["main"], sv, ok, CL, st); est.append(b[0]); var.append(se[0] ** 2)
        est, var = np.array(est), np.array(var)
        res.append(dict(analysis="lifestyle", outcome=o["outcome"], beta=est.mean(), se=float(np.sqrt(var.mean() + 1.2 * est.var(ddof=1))), n=n, events=e))
        for sx in ("Female", "Male"):
            k_ = ok & (d["sex"] == sx).to_numpy()
            if o["sex"] == "both" and surv[2][k_].sum() >= MIN_EVENTS:
                b, se, n, e = cox_one(sc["main"], sv, k_, C0, st)
                sexres.append(dict(outcome=o["outcome"], sex=sx, beta=b[0], se=se[0], n=n, events=e))
        zph.append(pd.DataFrame({"outcome": o["outcome"], "entry": sv[0][ok], "exit": sv[1][ok], "event": sv[2][ok],
                                 "score": sc["main"][ok], "stratum": st[ok]}))
        s_ok = sc["main"][ok]; e_ok = sv[2][ok]
        vt = pd.qcut(pd.Series(s_ok).rank(method="first"), 20, labels=False) + 1
        g = pd.DataFrame({"v": vt, "e": e_ok}).groupby("v")["e"].agg(["size", "sum"]).reset_index()
        rr, pp = stats.pearsonr(g["v"], g["sum"] / g["size"])
        for t in g.itertuples(): vent.append(dict(outcome=o["outcome"], ventile=int(t.v), n=int(t.size), events=int(t.sum), rate=t.sum / t.size, r=rr, p=pp))
        print(f"  {o['abbr']:<14} events {int(e_ok.sum()):>5}  HR {hr_main:.2f}  {time.time() - t00:.0f}s", flush=True)
    R = pd.DataFrame(res); R["p"] = wald_p(R["beta"], R["se"]); R["q"] = R.groupby("analysis")["p"].transform(bh)
    R["hr"], R["lo"], R["hi"] = np.exp(R["beta"]), np.exp(R["beta"] - 1.96 * R["se"]), np.exp(R["beta"] + 1.96 * R["se"])
    R.to_csv(f"{OUT}/score_outcomes.csv", index=False)
    pd.concat(zph).to_csv(f"{OUT}/zph_input.csv.gz", index=False)
    pd.DataFrame(vent).to_csv(f"{OUT}/ventiles.csv", index=False)
    S = pd.DataFrame(sexres)
    if len(S):
        Sw = S.pivot(index="outcome", columns="sex", values=["beta", "se", "events"]); Sw.columns = [f"{a}_{b}" for a, b in Sw.columns]
        Sw = Sw.dropna().reset_index()
        Sw["z_diff"] = (Sw["beta_Female"] - Sw["beta_Male"]) / np.sqrt(Sw["se_Female"] ** 2 + Sw["se_Male"] ** 2)
        Sw["p_diff"] = 2 * stats.norm.sf(np.abs(Sw["z_diff"])); Sw["q_diff"] = bh(Sw["p_diff"])
        Sw.to_csv(f"{OUT}/score_outcomes_sex.csv", index=False)
    print("application outcomes analysed:", len(labs), "| main q < 0.05:", int((R[(R["analysis"] == "main")]["q"] < .05).sum()), f"{time.time() - t00:.0f}s", flush=True)

    # random-protein control
    n_rand = 1000 if main == "en" else 200
    k = len(scorers["main"].cols)
    seeds = np.arange(n_rand) + SEED
    nj = NJ if main == "en" else max(1, NJ // 2)
    Rb = np.vstack(Parallel(n_jobs=nj)(delayed(rand_job)(scorers["main"], X, k, survs, C0, st, s, P) for s in np.array_split(seeds, nj * 3)))
    RN = pd.concat([pd.DataFrame({"outcome": o, "draw": np.arange(n_rand), "beta": Rb[:, t]}) for t, o in enumerate(labs)])
    RN.to_csv(f"{OUT}/random_scores.csv.gz", index=False)
    b0 = R[R["analysis"] == "main"].set_index("outcome")["beta"]
    pct = RN.groupby("outcome")["beta"].apply(lambda v: pd.Series({"n_draws": len(v), "pct_signed": 100 * (v < b0[v.name]).mean(),
                                                                    "pct_abs": 100 * (v.abs() < abs(b0[v.name])).mean(),
                                                                    "median_random_hr": float(np.exp(v.median()))})).unstack().reset_index()
    pct.to_csv(f"{OUT}/random_score_percentiles.csv", index=False)
    print("random scores done", f"{time.time() - t00:.0f}s", flush=True)

    # validity and correlates
    val = []; sm = sc["main"]
    def corr(x, name, kind):
        x = pd.to_numeric(x, errors="coerce").to_numpy(float); f = np.isfinite(x)
        if f.sum() < 30: return
        r, p = stats.spearmanr(sm[f], x[f]); val.append(dict(variable=name, kind=kind, n=int(f.sum()), rho=r, p=p))
    work = (pd.to_numeric(d["emp_paid"], errors="coerce") == 1) & d["job_code_base"].notna()
    jc = pd.to_numeric(d["job_code_base"], errors="coerce")
    corr(jc.map(occ["dim_status"]).where(work), "Occupational status (baseline job)", "exposure validity")
    corr(jc.map(occ["dim_physical"]).where(work), "Physical load (baseline job)", "exposure validity")
    for col, name in (("job_heavy", "Heavy manual work (816)"), ("job_walkstand", "Walking or standing (806)"), ("job_shift", "Shift work (826)"),
                      ("job_night", "Night shifts (3426)"), ("job_hours_base", "Weekly hours (767)"), ("noisy_work_base", "Noisy workplace (4825)")):
        v = pd.to_numeric(d[col], errors="coerce"); corr(v.where((v >= 0) & work), name, "exposure validity")
    corr(d["smoking"].where(d["smoking"] >= 0).map({0: 0, 1: 1, 2: 1}), "Ever smoked", "correlate")
    corr(d["pack_years"], "Pack-years", "correlate"); corr(d["alcohol_freq"].where(d["alcohol_freq"] >= 0), "Alcohol frequency", "correlate")
    corr(d["bmi"], "BMI", "correlate"); corr(d["ipaq"].where(d["ipaq"] >= 0), "Physical activity (IPAQ group)", "correlate")
    corr(d["townsend"], "Townsend index", "correlate"); corr(d["hh_income"].where(d["hh_income"] >= 0), "Household income", "correlate")
    pd.DataFrame(val).to_csv(f"{OUT}/score_validity.csv", index=False)
    del X

    # ---- training set ----------------------------------------------------------------------------------
    oof = pd.read_csv(f"{OUT}/en_oof.csv")[["eid", "T", "score_main"]].rename(columns={"score_main": "score_en"})
    if main != "en":
        oof = oof.merge(pd.read_csv(f"{OUT}/ml_oof_main.csv")[["eid", f"score_{main}"]], on="eid")
    dt = fr[fr["training"] == 1].reset_index(drop=True); evt = ev[fr["training"] == 1].reset_index(drop=True)
    o_ = oof.set_index("eid").loc[dt["eid"]]
    s = zs(o_[f"score_{main}"].to_numpy()); Tv = o_["T"].to_numpy()
    lin, cox = designs_training(dt); stt = strata(dt); n = len(dt)
    rng = np.random.default_rng(SEED)
    rows, boots = [], []
    for _, o in cat.iterrows():
        entry, exit_, event, ok = follow_up(dt, evt[o["outcome"]], "date_tq", SRC_CENS[o["source"]])
        if o["sex"] != "both": ok &= (dt["sex"] == o["sex"]).to_numpy()
        if event[ok].sum() < MIN_EVENTS: continue
        sv = (entry, exit_, event)
        b1, s1, n1, e1 = cox_one(s, sv, ok, cox, stt)
        b2, s2_, _, _ = cox_one(s, sv, ok, cox, stt, extra=Tv)
        bT, sT, _, _ = cox_one(Tv, sv, ok, cox, stt)
        a, sa = ols_hc1(s[ok], np.column_stack([Tv[ok], lin[ok]]))
        ab = a[0] * b2[0]; ab_se = np.sqrt(b2[0] ** 2 * sa[0] ** 2 + a[0] ** 2 * s2_[0] ** 2)
        rows.append(dict(outcome=o["outcome"], n=n1, events=e1, beta=b1[0], se=s1[0], beta_adjT=b2[0], se_adjT=s2_[0],
                         beta_T_adj=b2[1], se_T_adj=s2_[1], c=bT[0], c_se=sT[0], a=a[0], a_se=sa[0], ab=ab, ab_se=ab_se, okr=np.where(ok)[0], sv=sv))
    TR = pd.DataFrame(rows)
    for b, s_, p_ in (("beta", "se", "p"), ("beta_adjT", "se_adjT", "p_adjT"), ("c", "c_se", "c_p"), ("ab", "ab_se", "ab_p")):
        TR[p_] = wald_p(TR[b], TR[s_])
    TR["q"] = bh(TR["p"]); TR["c_q"] = bh(TR["c_p"]); TR["ab_q"] = bh(TR["ab_p"])
    rep = (TR["c_q"] < .05) & (np.sign(TR["ab"]) == np.sign(TR["c"]))
    TR["proportion"] = np.where(rep, TR["ab"] / (TR["ab"] + TR["beta_T_adj"]), np.nan)
    TR["ab_lo"] = TR["ab_hi"] = TR["prop_lo"] = TR["prop_hi"] = np.nan
    draws = [rng.integers(0, n, n) for _ in range(1000)]

    def boot_one(okr, sv):
        okm = np.zeros(n, bool); okm[okr] = True; out = []
        for B in draws:
            Bb = B[okm[B]]
            try:
                cd = CoxData(sv[0][Bb], sv[1][Bb], sv[2][Bb], stt[Bb])
                r = cd.fit(np.column_stack([s[Bb], Tv[Bb], prune_cols(cox[Bb], sv[2][Bb])]))
                aa, _ = ols_hc1(s[Bb], np.column_stack([Tv[Bb], lin[Bb]]))
                out.append((aa[0] * r["beta"][0], r["beta"][1]))
            except Exception:
                out.append((np.nan, np.nan))
        return np.array(out)
    sig = np.where(TR["ab_q"] < .05)[0]
    if len(sig):
        BB = Parallel(n_jobs=NJ)(delayed(boot_one)(TR.loc[i, "okr"], TR.loc[i, "sv"]) for i in sig)
        for i, B in zip(sig, BB):
            f = np.isfinite(B).all(1)
            TR.loc[i, ["ab_lo", "ab_hi"]] = np.percentile(B[f, 0], [2.5, 97.5])
            if np.isfinite(TR.loc[i, "proportion"]):
                TR.loc[i, ["prop_lo", "prop_hi"]] = np.percentile(B[f, 0] / (B[f, 0] + B[f, 1]), [2.5, 97.5])
    TR.drop(columns=["okr", "sv"]).to_csv(f"{OUT}/score_outcomes_training.csv", index=False)
    pd.set_option("display.width", 220)
    M = R[R["analysis"] == "main"].merge(cat[["outcome", "abbr"]], on="outcome").sort_values("p")
    print(M[["abbr", "events", "hr", "lo", "hi", "q"]].round(3).head(25).to_string(index=False))
    print(TR.merge(cat[["outcome", "abbr"]], on="outcome")[["abbr", "events", "beta", "q", "beta_adjT", "c", "c_q", "ab", "ab_q", "proportion"]].round(3).to_string(index=False))
    print(pd.DataFrame(val).round(3).to_string(index=False)); print(f"done {time.time() - t00:.0f}s")
