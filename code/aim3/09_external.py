"""Part 3 (protocol v0.4, section 6.8; revision of 2026-11-30), step 9. External validation, following Li et al. (2026) Fig. 4C-E and Fig. 5F-G.

Scores   cross-platform main score (6.6.6, version xp30): the elastic-net weights when the main score is the elastic net,
         otherwise the main algorithm's xp30 model (07c); Pan-monogenic always uses the elastic-net xp30 weights (only a
         linear score can be computed from group means, 6.6.4). Sensitivity: elastic net without the cross-platform filter
         (xpall). Each Olink protein maps to one SomaScan aptamer (07x: highest Eldjarn cross-platform rho); in a cohort the
         aptamer is found by SeqId, else by single-target UniProt; proteins not found are set to 0 (as Li et al.).
HERITAGE (individual level, baseline; Robbins et al. 2021)
         log2 RFU, inverse normal transform within sex, residualised on age and race, scaled to SD 1 (6.8.2); score
         standardised in the baseline sample. VO2max per kg = VO2max (ml/min) / body mass, body mass = fat-free mass /
         (1 - body fat %) (the public file has no body weight). Cardiorespiratory fitness (CRF) groups: sex-specific
         tertiles of VO2max per kg -> High, Mid, Low CRF (Li et al.: tertiles of VO2max).
         (1) Li Fig. 4D-E: score by CRF group; two-sided Wilcoxon rank-sum tests High vs Mid and High vs Low (Li's
             comparisons), plus Mid vs Low and a Jonckheere-Terpstra trend test (6.8.3).
         (2) Li Fig. 5F-G: outcome = Low CRF. Base model age + sex + race + BMI vs base + score; LASSO logistic regression
             (penalty chosen by inner 10-fold CV) evaluated by outer 10-fold stratified CV AUROC; 95% CI of the AUROC
             difference from 1,000 paired bootstrap resamples of the out-of-fold predictions. Contribution of each
             predictor = |coefficient| / sum of |coefficients| in the base + score model fitted on all participants with
             standardised predictors (Li et al.).
Pan-monogenic (condition-level means only, serum SomaScan 1.3k; Sparks et al. 2024)
         Li Fig. 4C compares healthy people with three disease groups. The public dashboard gives one mean profile per
         condition (and one for the healthy controls), so the per-person comparison cannot be repeated: the score
         difference of each condition from the healthy controls = sum_p w_p (mean_condition - mean_healthy) / s_p, s_p the
         SD of the same aptamer's log2 RFU in the HERITAGE baseline sample, divided by the SD of the same raw score in
         HERITAGE (unit = one score SD). Groups: autoinflammatory (AID), primary immunodeficiency / immune dysregulation
         (PID), telomere disorders (Telo). Wilcoxon signed-rank test of the condition-level differences against 0 (the
         healthy reference), all conditions and by group.
Fidelity (2026-12-01) Pearson r between the score from the proteins found in a cohort and the full score, in the UKB
         application set (07a matrix); for Pan-monogenic also in HERITAGE (panel proteins vs all proteins in HERITAGE).
Output   results/aim3/external/heritage_scores.csv, heritage_tests.csv, heritage_auc.csv, heritage_contribution.csv,
         panmonogenic_differences.csv, panmonogenic_tests.csv, coverage.csv
Run from the project root:  python code/aim3/09_external.py   (after 07d; 07c xp30 when the main score is non-linear)
"""
import os, sys
sys.path.insert(0, "code/aim3")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import D, PFX, SEED

OUT, SC = "results/aim3/external", "results/aim3/score"
TELO = {"TERC", "TERT"}
AIF = {"DADA2", "FCAS", "FMF", "HIDS", "Muckle-Wells", "PAPA", "TRAPS"}
GROUP = lambda c: "Telo" if c in TELO else ("AID" if c in AIF else "PID")


def int_tr(x):
    f = np.isfinite(x); z = np.full(len(x), np.nan)
    z[f] = stats.norm.ppf((stats.rankdata(x[f]) - 0.5) / f.sum()); return z


def jt_test(groups):
    """Jonckheere-Terpstra test for ordered groups (increasing), normal approximation with tie correction."""
    x = np.concatenate(groups); J = 0.0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a, b = groups[i][:, None], groups[j][None, :]
            J += (b > a).sum() + 0.5 * (b == a).sum()
    n = np.array([len(v) for v in groups]); N = n.sum()
    _, t = np.unique(x, return_counts=True)
    var = (N * (N - 1) * (2 * N + 5) - (n * (n - 1) * (2 * n + 5)).sum() - (t * (t - 1) * (2 * t + 5)).sum()) / 72 \
        + (n * (n - 1) * (n - 2)).sum() * (t * (t - 1) * (t - 2)).sum() / (36 * N * (N - 1) * (N - 2)) \
        + (n * (n - 1)).sum() * (t * (t - 1)).sum() / (8 * N * (N - 1))
    z = (J - (N ** 2 - (n ** 2).sum()) / 4) / np.sqrt(var)
    return z, 2 * stats.norm.sf(abs(z))


def locate(mp, key):
    by_seq = dict(zip(key["seqid"], key["col"])); by_uni = key.groupby("uniprot")["col"].first().to_dict()
    out = {}
    for _, r in mp.iterrows():
        c = by_seq.get(r["seqid"]) or by_uni.get(r["uniprot"])
        if c is not None: out[r["gene"]] = c
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dec = pd.read_csv(f"{SC}/decision.csv").iloc[0]; main = dec["main"]
    genes_all = pd.read_csv(f"{D}/aim3v04b_prot_genes.csv")["gene"].to_numpy()[:-1]
    W = pd.read_csv(f"{SC}/en_weights.csv"); W = W[(W["gene"] != "(Intercept)") & (W["weight"] != 0)]
    mp = pd.read_csv(f"{D}/aim3_crossplatform_map.csv")
    gi = pd.Series(np.arange(len(genes_all)), index=genes_all)
    XA = np.memmap(f"{D}/{PFX}score/app_X.f32", dtype="float32", mode="r",       # UKB application set, proteins x people
                   shape=(len(genes_all), len(pd.read_csv(f"{D}/{PFX}score/app_eid.csv"))))

    def ukb_r(w, found):
        """Fidelity: Pearson r in the UKB application set between the score from the proteins found and the full score."""
        Xw = np.asarray(XA[gi.loc[w["gene"]].to_numpy()], dtype="float64"); wt = w["weight"].to_numpy()
        m = w["gene"].isin(found).to_numpy()
        return float(np.corrcoef(wt @ Xw, wt[m] @ Xw[m])[0, 1])

    # ---- HERITAGE ----------------------------------------------------------------------------------
    h = pd.read_csv(f"{D}/aim3_heritage.csv.gz", low_memory=False)
    key = pd.read_csv(f"{D}/aim3_heritage_key.csv")
    key = key[(key["type"] == "Protein") & ~key["uniprot"].astype(str).str.contains(r"[|,; ]")]
    for c in ["age", "bmi", "vo2max_mlmin", "ffm_kg", "bodyfat_pct"]: h[c] = pd.to_numeric(h[c], errors="coerce")
    h["mass_kg"] = h["ffm_kg"] / (1 - h["bodyfat_pct"] / 100)
    h["vo2max_kg"] = h["vo2max_mlmin"] / h["mass_kg"]
    h = h[h["vo2max_kg"].notna()].reset_index(drop=True)
    loc_h = locate(mp, key)
    Ahr = np.column_stack([np.ones(len(h)), h["age"].to_numpy(float), (h["race"] == "Black").to_numpy(float)])
    def zval(c):                                                # protein z values: INT within sex, age/race residuals, SD 1
        v = np.log2(pd.to_numeric(h[c], errors="coerce").to_numpy(float)); z = np.full(len(h), np.nan)
        for sx in ("Female", "Male"):
            i = (h["sex"] == sx).to_numpy(); z[i] = int_tr(v[i])
        f = np.isfinite(z); b, *_ = np.linalg.lstsq(Ahr[f], z[f], rcond=None); e = np.full(len(h), np.nan); e[f] = z[f] - Ahr[f] @ b
        return np.where(np.isfinite(e), e / np.nanstd(e), 0.0)
    Zh = {g: zval(c) for g, c in loc_h.items()}

    def heritage_score(ver):
        if ver.startswith("en_"):
            w = W[W["version"] == ver[3:]]
            S = sum(wt * Zh[g] for g, wt in zip(w["gene"], w["weight"]) if g in Zh)
            found = [g for g in w["gene"] if g in Zh]
            share = float(w.loc[w["gene"].isin(found), "weight"].abs().sum() / w["weight"].abs().sum())
            return S, len(w), len(found), share
        import joblib
        m = joblib.load(f"{SC}/final_{main}_xp30.joblib"); sel_g = genes_all[m["sel"]]
        X = np.column_stack([Zh.get(g, np.zeros(len(h))) for g in sel_g])
        return m["model"].predict(X), len(sel_g), int(sum(g in Zh for g in sel_g)), np.nan

    versions = {"main_xp30": "en_xp30" if main == "en" else f"{main}_xp30", "en_xpall": "en_xpall"}
    if main != "en": versions["en_xp30"] = "en_xp30"
    cov = []
    for lab, ver in versions.items():
        S, nw, nf, share = heritage_score(ver)
        h[f"score_{lab}"] = (S - S.mean()) / S.std()
        r_ukb = ukb_r(W[W["version"] == ver[3:]], set(Zh)) if ver.startswith("en_") else np.nan
        cov.append(dict(cohort="HERITAGE", version=lab, model=ver, n_inputs=nw, n_found=nf, weight_share_found=share,
                        r_full_ukb=r_ukb, r_full_heritage=np.nan))
    h["crf_tertile"] = h.groupby("sex")["vo2max_kg"].transform(lambda v: pd.qcut(v, 3, labels=[1, 2, 3]).astype(int))
    h["crf"] = h["crf_tertile"].map({1: "Low CRF", 2: "Mid CRF", 3: "High CRF"})
    h["low_crf"] = (h["crf_tertile"] == 1).astype(int)
    h[["id", "sex", "race", "age", "bmi", "vo2max_kg", "crf"] + [f"score_{v}" for v in versions]].to_csv(f"{OUT}/heritage_scores.csv", index=False)
    tests = []
    for lab in versions:
        for grp, d in (("Pooled", h), ("Female", h[h["sex"] == "Female"]), ("Male", h[h["sex"] == "Male"])):
            g = {k: d.loc[d["crf"] == k, f"score_{lab}"].to_numpy() for k in ("High CRF", "Mid CRF", "Low CRF")}
            row = dict(version=lab, group=grp, n=len(d), **{f"median_{k.split()[0]}": np.median(v) for k, v in g.items()},
                       **{f"n_{k.split()[0]}": len(v) for k, v in g.items()})
            for a, b in (("High CRF", "Mid CRF"), ("High CRF", "Low CRF"), ("Mid CRF", "Low CRF")):
                row[f"p_{a.split()[0]}_vs_{b.split()[0]}"] = stats.mannwhitneyu(g[a], g[b]).pvalue
            row["jt_z"], row["jt_p"] = jt_test([g["High CRF"], g["Mid CRF"], g["Low CRF"]])
            row["spearman_vo2"], row["spearman_p"] = stats.spearmanr(d[f"score_{lab}"], d["vo2max_kg"])
            tests.append(row)
    pd.DataFrame(tests).to_csv(f"{OUT}/heritage_tests.csv", index=False)

    base_cols = dict(age=h["age"].to_numpy(float), sex_male=(h["sex"] == "Male").to_numpy(float),
                     race_black=(h["race"] == "Black").to_numpy(float), bmi=h["bmi"].to_numpy(float))
    y = h["low_crf"].to_numpy(); auc_rows, contrib = [], []
    inner = StratifiedKFold(10, shuffle=True, random_state=SEED + 1)
    lasso = lambda: LogisticRegressionCV(Cs=20, cv=inner, penalty="l1", solver="liblinear", scoring="roc_auc", max_iter=5000)
    for lab in versions:
        Xd = pd.DataFrame({**base_cols, "score": h[f"score_{lab}"].to_numpy()})
        f = Xd.notna().all(1).to_numpy(); yy = y[f]
        oof = {}
        for nm, cols in (("base", list(base_cols)), ("base+score", list(base_cols) + ["score"])):
            X = Xd.loc[f, cols].to_numpy(); p = np.zeros(f.sum())
            for trn, tst in StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, yy):
                mu, sd = X[trn].mean(0), X[trn].std(0); sd[sd == 0] = 1
                m = lasso().fit((X[trn] - mu) / sd, yy[trn]); p[tst] = m.predict_proba((X[tst] - mu) / sd)[:, 1]
            oof[nm] = p
            if nm == "base+score":
                mu, sd = X.mean(0), X.std(0); m = lasso().fit((X - mu) / sd, yy); cf = np.abs(m.coef_.ravel())
                for c, v in zip(cols, cf): contrib.append(dict(version=lab, predictor=c, abs_coef=v, share=v / cf.sum()))
        a0, a1 = roc_auc_score(yy, oof["base"]), roc_auc_score(yy, oof["base+score"])
        r = np.random.default_rng(SEED); diffs = []
        for _ in range(1000):
            b = r.integers(0, len(yy), len(yy))
            if yy[b].min() == yy[b].max(): continue
            diffs.append(roc_auc_score(yy[b], oof["base+score"][b]) - roc_auc_score(yy[b], oof["base"][b]))
        auc_rows.append(dict(version=lab, n=int(f.sum()), cases=int(yy.sum()), auc_base=a0, auc_score=a1, diff=a1 - a0,
                             diff_lo=np.percentile(diffs, 2.5), diff_hi=np.percentile(diffs, 97.5)))
    pd.DataFrame(auc_rows).to_csv(f"{OUT}/heritage_auc.csv", index=False)
    pd.DataFrame(contrib).to_csv(f"{OUT}/heritage_contribution.csv", index=False)

    # ---- Pan-monogenic --------------------------------------------------------------------------------
    pm = pd.read_csv("external/panmonogenic/somalogic_mean-2026-11-28.csv").rename(columns={"Unnamed: 0": "Protein"})
    mem = pd.read_csv("external/panmonogenic/pm_members-2026-11-28.csv")
    pm = pm.merge(mem[["Protein", "SomaId", "UniProt", "SeqId"]].drop_duplicates("Protein"), on="Protein", how="left")
    pm = pm[pm["UniProt"].notna() & ~pm["UniProt"].astype(str).str.contains(r"[|,; ]")]
    loc_p = locate(mp, pm.rename(columns={"SeqId": "seqid", "UniProt": "uniprot"}).assign(col=pm["Protein"]))
    conds = [c for c in pm.columns if c not in ("Protein", "SomaId", "UniProt", "SeqId", "Healthy")]
    hk = pd.read_csv(f"{D}/aim3_heritage_key.csv"); hk = hk[hk["type"] == "Protein"]
    hk["somaid"] = hk["sasname"].str.replace(r"[A-Z]$", "", regex=True)
    hcol = {}                                                   # panel aptamer -> HERITAGE column (SomaId, else UniProt)
    for _, r in pm.iterrows():
        c = hk.loc[hk["somaid"] == r["SomaId"], "col"]
        if not len(c): c = hk.loc[hk["uniprot"] == r["UniProt"], "col"]
        if len(c): hcol[r["Protein"]] = c.iloc[0]
    sd_h = {p: float(np.nanstd(np.log2(pd.to_numeric(h[c], errors="coerce")))) for p, c in hcol.items()}
    pmi = pm.set_index("Protein"); diffs, ptests = [], []
    for ver in ("xp30", "xpall"):
        w = W[W["version"] == ver]
        use = [(g, wt, loc_p[g]) for g, wt in zip(w["gene"], w["weight"]) if g in loc_p and loc_p[g] in sd_h]
        s_full_h = sum(wt * Zh[g] for g, wt in zip(w["gene"], w["weight"]) if g in Zh)
        s_pan_h = sum(wt * zval(hcol[p]) for _, wt, p in use)
        cov.append(dict(cohort="Pan-monogenic", version=f"en_{ver}", model=f"en_{ver}", n_inputs=len(w), n_found=len(use),
                        weight_share_found=float(sum(abs(u[1]) for u in use) / w["weight"].abs().sum()),
                        r_full_ukb=ukb_r(w, {u[0] for u in use}), r_full_heritage=float(np.corrcoef(s_pan_h, s_full_h)[0, 1])))
        unit = np.std(s_full_h)
        for cnd in conds:
            dlt = sum(wt * (pmi.loc[p, cnd] - pmi.loc[p, "Healthy"]) / sd_h[p] for _, wt, p in use) / unit
            diffs.append(dict(version=f"en_{ver}", condition=cnd, group=GROUP(cnd), difference_sd=dlt))
        dd = pd.DataFrame([x for x in diffs if x["version"] == f"en_{ver}"])
        for grp, g in [("All", dd)] + [(k, dd[dd["group"] == k]) for k in ("AID", "PID", "Telo")]:
            ptests.append(dict(version=f"en_{ver}", group=grp, n_conditions=len(g), median=g["difference_sd"].median(),
                               n_positive=int((g["difference_sd"] > 0).sum()),
                               p_signed_rank=stats.wilcoxon(g["difference_sd"]).pvalue if len(g) >= 2 else np.nan))
    pd.DataFrame(diffs).to_csv(f"{OUT}/panmonogenic_differences.csv", index=False)
    pd.DataFrame(ptests).to_csv(f"{OUT}/panmonogenic_tests.csv", index=False)
    pd.DataFrame(cov).to_csv(f"{OUT}/coverage.csv", index=False)
    pd.set_option("display.width", 220)
    for t in (cov, tests, auc_rows, contrib, ptests, diffs): print(pd.DataFrame(t).round(4).to_string(index=False))
