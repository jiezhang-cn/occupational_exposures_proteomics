"""Aim 2 (protocol v0.4, section 5.7.4), step 8. Sex differences (supplementary analysis).

Women and men of the main set fitted separately with M1 (sex and age spline x sex dropped; age knots of the main
analysis); proteins and exposures keep the transformation and scaling of the pooled analysis, so the units are
the same; covariates from the main analysis's 5 imputed sets. All 34 exposures, continuous coding.
  per protein   two-sex difference z = (beta_women - beta_men) / sqrt(SE_women^2 + SE_men^2); BH over proteins
                within exposure
  overall       Pearson correlation of women's and men's M1 z values over all proteins (independent samples,
                null value 0); among proteins FDR-significant in the pooled main analysis, share with the same
                sign in women and men
Women's and men's numbers of significant proteins are not compared (different sample sizes).

Output  results/aim2/pwas/pwas_sex.csv.gz   exposure, gene, beta/se/z/p for women and men, diff_beta, diff_z, diff_p, diff_q
        results/aim2/tables/sex_comparison.csv
Run from the project root:  python code/aim2/08_sex_differences.py
"""
import sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from scipy import stats
from engine import Study, SEXES, bh

OUT, TAB = "results/aim2/pwas", "results/aim2/tables"

if __name__ == "__main__":
    cat = pd.read_csv("data/derived/aim2v04b_exposures.csv"); ids = list(cat["id"]); lab = dict(zip(cat["id"], cat["label"]))
    prim = list(cat.loc[cat["level"] == "primary", "id"])
    res = {}
    for sex in SEXES:
        st = Study("main", sex=sex)
        r = st.fit([dict(tag="M1", expo=[f"x_{i}" for i in ids], model="M1")], label="M1 by sex")
        r["exposure"] = r["term"].str.replace("x_", "", regex=False)
        res[sex] = r.set_index(["exposure", "gene"])[["beta", "se", "n", "z", "p"]]
        del st
    X = res["Female"].merge(res["Male"], left_index=True, right_index=True, suffixes=("_women", "_men")).reset_index()
    X["diff_beta"] = X["beta_women"] - X["beta_men"]
    X["diff_z"] = X["diff_beta"] / np.sqrt(X["se_women"] ** 2 + X["se_men"] ** 2)
    X["diff_p"] = 2 * stats.norm.sf(np.abs(X["diff_z"]))
    X["diff_q"] = X.groupby("exposure")["diff_p"].transform(bh)
    X.to_csv(f"{OUT}/pwas_sex.csv.gz", index=False)
    M = pd.read_csv(f"{OUT}/pwas_long.csv.gz")
    M = M[(M["model"] == "M1") & (M["coding"] == "continuous")].set_index(["exposure", "gene"])
    rows = []
    for e in ids:
        x = X[X["exposure"] == e].set_index("gene")
        m = M.loc[e].reindex(x.index)
        hit = m["q"] < .05
        r_, p_ = stats.pearsonr(x["z_women"], x["z_men"])
        top = x.nsmallest(1, "diff_p").iloc[0]
        rows.append(dict(exposure=e, label=lab[e], level="primary" if e in prim else "secondary",
                         n_women=int(x["n_women"].median()), n_men=int(x["n_men"].median()),
                         r_z_women_men=round(r_, 3), r_p=p_, n_pooled_fdr=int(hit.sum()),
                         same_sign_pct=round(100 * float((np.sign(x.loc[hit, "beta_women"]) == np.sign(x.loc[hit, "beta_men"])).mean()), 1) if hit.any() else np.nan,
                         n_sexdiff_fdr=int((x["diff_q"] < .05).sum()),
                         sexdiff_proteins=";".join(x.index[x["diff_q"] < .05]),
                         top_sexdiff_protein=top.name, top_beta_women=round(top["beta_women"], 4), top_beta_men=round(top["beta_men"], 4),
                         top_diff_p=top["diff_p"], top_diff_q=top["diff_q"]))
    SC = pd.DataFrame(rows); SC.to_csv(f"{TAB}/sex_comparison.csv", index=False)
    pd.set_option("display.width", 250); print(SC.drop(columns=["sexdiff_proteins", "r_p"]).to_string(index=False))
