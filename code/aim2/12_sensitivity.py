"""Aim 2 (protocol v0.4, section 5.8; revision of 2026-11-30), step 12. Sensitivity analyses, five dimensions, M1, pooled.

Each analysis is summarised over the proteins that are M1 FDR-significant for that exposure in the main analysis:
slope of the sensitivity coefficients on the main coefficients (regression through the origin) and the share with
the same sign; the analysis's own FDR count is also given.

  Lifestyle / socioeconomic   M1 + smoking (status, pack-years), alcohol, BMI, IPAQ group, Townsend, income
  Never smokers               never smokers only; A1-A10 analysed as well
  No chronic disease          no self-reported heart attack, angina, stroke, diabetes, cancer, emphysema/bronchitis
  No health-related gap       never a sickness/disability gap before the blood draw
  Random UKB-PPP sample       consortium-selected and COVID-19 imaging samples excluded
  White + 20 genetic PCs      White only, M1 + 20 genetic principal components
  + time of blood draw        M1 + hour of the draw and its square
  + general component         M1 + the general component (09c)
  + data-quality variables    M1 + share of "don't know" agent years, share of banded weekly hours, panel coverage,
                              ever two concurrent jobs
  No imputed indicator        people with no mean-imputed individual-level indicator (n_imputed_individual = 0)
  No protein imputation       main set, each protein on the samples with a measured value (INT of measured values)
  Include samples failing QC  S2 with the five dimensions and concordant sex, including samples with > 1,000 assays
                              missing; measured values only; covariates from the separate imputation in this set
  Complete-case covariates    people with ethnic group and qualification observed (M1 covariates not imputed)
The cohort-internal occupation-mean analysis (5.8, last row) waits for the PI's decision (4.7) and is not run.

Output  results/aim2/pwas/pwas_sensitivity.csv.gz, results/aim2/tables/sensitivity.csv
Run from the project root:  python code/aim2/12_sensitivity.py   (after 09c)
"""
import sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import Study, bh

OUT, TAB, D = "results/aim2/pwas", "results/aim2/tables", "data/derived"
ORDER = ["Lifestyle and socioeconomic variables", "Never smokers", "No chronic disease at baseline", "No health-related career gap",
         "Random UKB-PPP sample", "White, + 20 genetic PCs", "+ Time of blood draw", "+ General component", "+ Data-quality variables",
         "No mean-imputed individual-level indicator", "No protein imputation", "Include samples failing sample QC", "Complete-case covariates"]


def slope(ref, b):
    m = np.isfinite(ref) & np.isfinite(b)
    return float((ref[m] * b[m]).sum() / (ref[m] ** 2).sum()) if m.sum() >= 3 else np.nan


if __name__ == "__main__":
    cat = pd.read_csv(f"{D}/aim2v04b_exposures.csv"); lab = dict(zip(cat["id"], cat["label"]))
    prim = [f"x_D{k}" for k in range(1, 6)]; agents = [f"x_A{k}" for k in range(1, 11)]
    main = pd.read_csv(f"{OUT}/pwas_long.csv.gz")
    main = main[(main["model"] == "M1") & (main["coding"] == "continuous")]
    eg = pd.read_csv(f"{D}/aim2v04b_module_eigengenes.csv.gz", usecols=["eid", "MG"]).set_index("eid")
    out = []
    st = Study("main"); fr = st.fr
    st.add("draw_hour2", (fr["draw_hour"] - fr["draw_hour"].mean()) ** 2)
    st.add("MG", eg["MG"].reindex(fr["eid"]).to_numpy())
    cc = (fr["ethnic4"].notna() & fr["edu_rank"].notna()).to_numpy()
    runs = {"Lifestyle and socioeconomic variables": dict(model="M1L"),
            "Never smokers": dict(rows=fr["never_smoker"] == 1, expo=prim + agents),
            "No chronic disease at baseline": dict(rows=fr["chronic_base"] == 0),
            "No health-related career gap": dict(rows=fr["no_health_gap"] == 1),
            "Random UKB-PPP sample": dict(rows=fr["random_ppp"] == 1),
            "White, + 20 genetic PCs": dict(rows=(fr["white"] == 1) & (fr["has_pcs"] == 1), adj=[f"pc{k}" for k in range(1, 21)]),
            "+ Time of blood draw": dict(adj=["draw_hour", "draw_hour2"]),
            "+ General component": dict(adj=["MG"]),
            "+ Data-quality variables": dict(adj=["dk_share", "hours_banded_share", "coverage", "ever_concurrent_jobs"]),
            "No mean-imputed individual-level indicator": dict(rows=fr["no_imputed_indicator"] == 1),
            "Complete-case covariates": dict(rows=cc)}
    for name, k in runs.items():
        spec = dict(tag=name, expo=k.get("expo", prim), model=k.get("model", "M1"), **({"adj": k["adj"]} if "adj" in k else {}))
        r = st.fit([spec], rows=None if "rows" not in k else np.asarray(k["rows"], bool), label=name)
        out.append(r.assign(analysis=name))
    del st
    for name, kw in (("No protein imputation", dict(sample="main", imputed=False)), ("Include samples failing sample QC", dict(sample="ext", imputed=False))):
        s2 = Study(**kw)
        r = s2.fit([dict(tag=name, expo=prim, model="M1")], label=name)
        out.append(r.assign(analysis=name)); del s2
    S = pd.concat(out, ignore_index=True)
    S["exposure"] = S["term"].str.replace("x_", "", regex=False)
    S["q"] = S.groupby(["analysis", "exposure"])["p"].transform(bh)
    S = S[["analysis", "exposure", "gene", "beta", "se", "n", "z", "p", "q"]]
    S.to_csv(f"{OUT}/pwas_sensitivity.csv.gz", index=False)
    rows = []
    for (an, e), g in S.groupby(["analysis", "exposure"], sort=False):
        ref = main[main["exposure"] == e].set_index("gene")
        hits = ref.index[ref["q"] < .05]
        g = g.set_index("gene")
        b0, b1 = ref.loc[hits, "beta"].to_numpy(), g["beta"].reindex(hits).to_numpy()
        rows.append(dict(analysis=an, exposure=e, label=lab[e], n=int(g["n"].median()), main_fdr=len(hits),
                         sensitivity_fdr=int((g["q"] < .05).sum()), slope=round(slope(b0, b1), 3) if len(hits) >= 3 else np.nan,
                         same_sign_pct=round(100 * float((np.sign(b0) == np.sign(b1)).mean()), 1) if len(hits) else np.nan))
    T = pd.DataFrame(rows)
    T["analysis"] = pd.Categorical(T["analysis"], ORDER); T = T.sort_values(["analysis", "exposure"]).reset_index(drop=True)
    T.to_csv(f"{TAB}/sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    d = T[T["exposure"].str.startswith("D")]
    print(d.pivot_table(index="analysis", columns="exposure", values="slope", observed=True).round(2).to_string())
    print(d.pivot_table(index="analysis", columns="exposure", values="sensitivity_fdr", observed=True).to_string())
    print(d.pivot_table(index="analysis", columns="exposure", values="n", observed=True).to_string())
