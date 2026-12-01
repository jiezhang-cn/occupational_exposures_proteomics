"""Aim 2 (protocol v0.4, sections 5.4-5.5; revision of 2026-11-30), step 5. Protein-wide association scan, sexes pooled.

Main analysis set, 2,916 proteins (kNN-imputed, INT in the main set):
  M0, M1   each of the 34 exposures (continuous coding) on its own
  M1 ever  the 13 zero-heavy exposures, ever/never coding
  M2       primary: the five dimensions in one model (M1 covariates); secondary: each single exposure + the
           dimensions of the other domains (5.4.3)
q values   Benjamini-Hochberg over proteins within exposure x coding x model.
Thresholds study-wide Bonferroni 0.05 / (effective proteins x effective exposures), Li & Ji (2005), for the five
           primary exposures and for all 34 (5.5).
VIF        M2 variance inflation of each exposure relative to M1: 1 / (1 - R^2), R^2 of the exposure on its M2
           adjustment dimensions after the M1 covariates (5.4.3).

Output  results/aim2/pwas/pwas_long.csv.gz      exposure, coding, model, gene, beta, se, n, z, p, q
        results/aim2/supplementary_data/{z,beta}_{M1,M2}.csv   proteins x 34 exposures
        results/aim2/tables/hits_summary.csv, multiple_testing.csv, m2_vif.csv
Run from the project root:  python code/aim2/05_pwas.py
"""
import os, sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import Study, bh, meff

OUT, TAB, SUP = "results/aim2/pwas", "results/aim2/tables", "results/aim2/supplementary_data"

if __name__ == "__main__":
    for p in (OUT, TAB, SUP): os.makedirs(p, exist_ok=True)
    cat = pd.read_csv("data/derived/aim2v04b_exposures.csv")
    ids = list(cat["id"]); prim = list(cat.loc[cat["level"] == "primary", "id"])
    zh = list(cat.loc[cat["zero_heavy"], "id"])
    adj = dict(zip(cat["id"], cat["m2_adjust"].str.split(";")))
    st = Study("main")
    X = [f"x_{i}" for i in ids]
    specs = [dict(tag="M0", expo=X, model="M0"), dict(tag="M1", expo=X, model="M1"),
             dict(tag="M1", expo=[f"ev_{i}" for i in zh], model="M1"),
             dict(tag="M2", expo=[f"x_{i}" for i in prim], model="M1", joint=True)]
    specs += [dict(tag="M2", expo=[f"x_{i}"], model="M1", adj=[f"x_{d}" for d in adj[i]]) for i in ids if i not in prim]
    R = st.fit(specs, label="M0/M1/M2")
    R["coding"] = np.where(R["term"].str.startswith("ev_"), "ever", "continuous")
    R["exposure"] = R["term"].str.split("_", n=1).str[1]
    R["model"] = R["tag"]
    R = R[["exposure", "coding", "model", "gene", "beta", "se", "n", "z", "p"]]
    R["q"] = R.groupby(["exposure", "coding", "model"])["p"].transform(bh)
    R.to_csv(f"{OUT}/pwas_long.csv.gz", index=False)

    # effective numbers of tests (Li & Ji)
    me_p = meff(np.corrcoef(st.Y, rowvar=False))
    me_x = meff(st.fr[X].corr().to_numpy()); me_d = meff(st.fr[[f"x_{i}" for i in prim]].corr().to_numpy())
    mt = pd.DataFrame([dict(n=st.n, women=int((st.fr["sex"] == "Female").sum()), men=int((st.fr["sex"] == "Male").sum()),
                            proteins=len(st.genes), eff_proteins=round(me_p, 1), eff_exposures_34=round(me_x, 1),
                            eff_exposures_primary=round(me_d, 1), bonf_protein=0.05 / len(st.genes),
                            bonf_study_primary=0.05 / (me_p * me_d), bonf_study_34=0.05 / (me_p * me_x))])
    mt.to_csv(f"{TAB}/multiple_testing.csv", index=False)
    # M2 variance inflation relative to M1
    vif = []
    for i in ids:
        a = [f"x_{d}" for d in adj[i]]
        ok = np.isfinite(st.fr[f"x_{i}"].to_numpy())
        E = st.residualise([f"x_{i}"] + a, model="M1", rows=ok)
        e, A = E[:, 0], E[:, 1:]
        fit = A @ np.linalg.lstsq(A, e, rcond=None)[0]
        r2 = 1 - ((e - fit) ** 2).sum() / (e ** 2).sum()
        vif.append(dict(exposure=i, m2_adjust=";".join(adj[i]), partial_r2=round(r2, 4), vif=round(1 / (1 - r2), 3), se_inflation=round(1 / np.sqrt(1 - r2), 3)))
    pd.DataFrame(vif).to_csv(f"{TAB}/m2_vif.csv", index=False)

    for m in ("M1", "M2"):
        d = R[(R["model"] == m) & (R["coding"] == "continuous")]
        for v in ("z", "beta"):
            d.pivot(index="gene", columns="exposure", values=v)[ids].to_csv(f"{SUP}/{v}_{m}.csv")

    lab = dict(zip(cat["id"], cat["label"]))
    thr = mt.iloc[0]
    rows = []
    for (e, cd, m), g in R.groupby(["exposure", "coding", "model"], sort=False):
        g = g[np.isfinite(g["p"])]
        hit = g["q"] < .05
        top = g.loc[g["p"].idxmin()]
        b = thr["bonf_study_primary"] if e in prim else thr["bonf_study_34"]
        rows.append(dict(exposure=e, label=lab[e], level="primary" if e in prim else "secondary", coding=cd, model=m,
                         n_median=int(g["n"].median()), n_p05=int((g["p"] < .05).sum()), n_fdr=int(hit.sum()),
                         n_fdr_up=int((hit & (g["beta"] > 0)).sum()), n_fdr_down=int((hit & (g["beta"] < 0)).sum()),
                         n_bonf_study=int((g["p"] < b).sum()),
                         median_abs_beta_hits=round(float(g.loc[hit, "beta"].abs().median()), 4) if hit.any() else np.nan,
                         top_protein=top["gene"], top_beta=round(top["beta"], 4), top_se=round(top["se"], 4), top_p=top["p"], top_q=top["q"]))
    H = pd.DataFrame(rows)
    H["exposure"] = pd.Categorical(H["exposure"], ids)
    H = H.sort_values(["exposure", "coding", "model"]).reset_index(drop=True)
    H.to_csv(f"{TAB}/hits_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(mt.to_string(index=False))
    print(H[H["coding"] == "continuous"].pivot_table(index="exposure", columns="model", values="n_fdr", observed=True).to_string())
    print(H[H["coding"] == "ever"][["exposure", "label", "n_fdr", "top_protein", "top_beta"]].to_string(index=False))
    print(H[(H["coding"] == "continuous") & (H["model"] == "M1") & (H["level"] == "primary")]
          [["exposure", "label", "n_fdr", "n_fdr_up", "n_fdr_down", "n_bonf_study", "median_abs_beta_hits", "top_protein", "top_beta"]].to_string(index=False))
