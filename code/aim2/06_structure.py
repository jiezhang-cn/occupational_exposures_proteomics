"""Aim 2 (protocol v0.4, sections 5.7.1-5.7.2; revision of 2026-11-30), step 6. Structure of the associations.

5.7.1  Specific / shared proteins between the five dimensions (M1, FDR q < 0.05):
         specific = significant for exactly one dimension; shared = significant for >= 2 dimensions.
       Counts per dimension; all significant proteins by number of dimensions (1, 2, >= 3); shared proteins by
       combination of dimensions with the direction of each effect; for each significant protein the dimensions
       still significant in M2 (five dimensions in one model); shared proteins with >= 2 dimensions in M2.
5.7.2  Effect correlation: Pearson correlation of the M1 z values over proteins for all 34 exposures; reference =
       partial correlation of the two exposures given the M1 covariates (one imputed set; missing exposure values
       set to the mean). PCA of the proteins x 5 dimensions z matrix (correlation matrix of the columns);
       reference = eigenvalue shares of the 5 x 5 partial correlation matrix.

Output  results/aim2/tables/specific_shared.csv, shared_combinations.csv, effect_correlation_primary.csv, effect_pca.csv
        results/aim2/supplementary_data/protein_dimension_classes.csv, effect_correlation.csv,
        exposure_partial_correlation.csv
Run from the project root:  python code/aim2/06_structure.py
"""
import sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import Study

OUT, TAB, SUP = "results/aim2/pwas", "results/aim2/tables", "results/aim2/supplementary_data"

if __name__ == "__main__":
    cat = pd.read_csv("data/derived/aim2v04b_exposures.csv")
    ids = list(cat["id"]); prim = list(cat.loc[cat["level"] == "primary", "id"]); lab = dict(zip(cat["id"], cat["label"]))
    R = pd.read_csv(f"{OUT}/pwas_long.csv.gz")
    R = R[R["coding"] == "continuous"]
    piv = {(m, v): R[R["model"] == m].pivot(index="gene", columns="exposure", values=v)[ids] for m in ("M1", "M2") for v in ("beta", "se", "q", "z", "p")}

    # ---- 5.7.1 specific / shared ---------------------------------------------------------------
    H1 = piv[("M1", "q")][prim] < .05; H2 = piv[("M2", "q")][prim] < .05
    B1, B2 = piv[("M1", "beta")][prim], piv[("M2", "beta")][prim]
    k1 = H1.sum(axis=1)
    sig = k1[k1 >= 1].index
    rows = []
    for g in sig:
        d1 = [e for e in prim if H1.loc[g, e]]
        d2 = [e for e in prim if H2.loc[g, e]]
        r = dict(gene=g, n_dims_M1=len(d1), cls="specific" if len(d1) == 1 else "shared", dims_M1="+".join(d1),
                 directions_M1="".join("+" if B1.loc[g, e] > 0 else "-" for e in d1),
                 dims_M2_sig="+".join(d2), n_dims_M2=len(d2), M1_dims_sig_in_M2="+".join(e for e in d1 if e in d2))
        for e in prim:
            r[f"beta_M1_{e}"] = B1.loc[g, e]; r[f"q_M1_{e}"] = piv[("M1", "q")].loc[g, e]
            r[f"beta_M2_{e}"] = B2.loc[g, e]; r[f"q_M2_{e}"] = piv[("M2", "q")].loc[g, e]
        rows.append(r)
    PC = pd.DataFrame(rows).rename(columns={"cls": "class"}).sort_values(["n_dims_M1", "dims_M1"], ascending=[False, True])
    PC.to_csv(f"{SUP}/protein_dimension_classes.csv", index=False)
    ss = []
    for e in prim:
        h = PC[PC["dims_M1"].str.split("+").apply(lambda L: e in L)]
        sp_ = h[h["class"] == "specific"]; sh = h[h["class"] == "shared"]
        ss.append(dict(exposure=e, label=lab[e], n_M1=len(h), n_specific=len(sp_), n_shared=len(sh),
                       specific_sig_M2=int(sp_["dims_M2_sig"].str.split("+").apply(lambda L: e in L).sum()),
                       shared_sig_M2=int(sh["dims_M2_sig"].str.split("+").apply(lambda L: e in L).sum()),
                       n_M2=int(H2[e].sum())))
    SS = pd.DataFrame(ss)
    tot = dict(exposure="all", label="Any dimension", n_M1=len(PC), n_specific=int((PC["class"] == "specific").sum()),
               n_shared=int((PC["class"] == "shared").sum()), n_dims_1=int((PC["n_dims_M1"] == 1).sum()),
               n_dims_2=int((PC["n_dims_M1"] == 2).sum()), n_dims_3plus=int((PC["n_dims_M1"] >= 3).sum()),
               shared_with_2plus_dims_M2=int(((PC["class"] == "shared") & (PC["n_dims_M2"] >= 2)).sum()),
               shared_with_1_dim_M2=int(((PC["class"] == "shared") & (PC["n_dims_M2"] == 1)).sum()),
               shared_with_0_dims_M2=int(((PC["class"] == "shared") & (PC["n_dims_M2"] == 0)).sum()))
    SS = pd.concat([SS, pd.DataFrame([tot])], ignore_index=True)
    SS.to_csv(f"{TAB}/specific_shared.csv", index=False)
    sh = PC[PC["class"] == "shared"]
    comb = []
    for (dm, dr), g in sh.groupby(["dims_M1", "directions_M1"]):
        comb.append(dict(dims=dm, labels=" + ".join(lab[x] for x in dm.split("+")), directions=dr, n_dims=len(dm.split("+")), n_proteins=len(g),
                         n_2plus_dims_M2=int((g["n_dims_M2"] >= 2).sum()), proteins=";".join(g["gene"])))
    CB = pd.DataFrame(comb).sort_values(["n_dims", "n_proteins"], ascending=[True, False])
    CB.to_csv(f"{TAB}/shared_combinations.csv", index=False)

    # ---- 5.7.2 effect correlation and PCA -------------------------------------------------------
    Z = piv[("M1", "z")]
    EC = Z.corr(); EC.to_csv(f"{SUP}/effect_correlation.csv")
    st = Study("main")
    E = st.residualise([f"x_{i}" for i in ids], model="M1")
    PCm = pd.DataFrame(np.corrcoef(E, rowvar=False), index=ids, columns=ids); PCm.to_csv(f"{SUP}/exposure_partial_correlation.csv")
    rc = st.fr[[f"x_{i}" for i in prim]].corr(method="spearman")
    del st
    pairs = []
    for a in range(len(prim)):
        for b in range(a + 1, len(prim)):
            e, f = prim[a], prim[b]
            pairs.append(dict(exposure_1=e, exposure_2=f, label_1=lab[e], label_2=lab[f], effect_correlation=round(EC.loc[e, f], 3),
                              partial_correlation=round(PCm.loc[e, f], 3), spearman_main_set=round(rc.iloc[a, b], 3),
                              difference=round(EC.loc[e, f] - PCm.loc[e, f], 3)))
    pd.DataFrame(pairs).to_csv(f"{TAB}/effect_correlation_primary.csv", index=False)
    Cz = EC.loc[prim, prim].to_numpy(); Cp = PCm.loc[prim, prim].to_numpy()
    ev, V = np.linalg.eigh(Cz); o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]
    V = V * np.sign(V.sum(0) + 1e-12)
    evp = np.sort(np.linalg.eigvalsh(Cp))[::-1]
    pca = []
    for k in range(len(prim)):
        row = dict(component=k + 1, share=round(ev[k] / len(prim), 4), reference_share=round(evp[k] / len(prim), 4))
        row.update({f"loading_{e}": round(V[j, k] * np.sqrt(ev[k]), 3) for j, e in enumerate(prim)})
        pca.append(row)
    P = pd.DataFrame(pca); P.to_csv(f"{TAB}/effect_pca.csv", index=False)
    iu = np.triu_indices(len(prim), 1)
    allu = np.triu_indices(len(ids), 1)
    print(f"effect vs partial correlation: 5 dimensions r = {np.corrcoef(Cz[iu], Cp[iu])[0, 1]:.2f}; "
          f"34 exposures r = {np.corrcoef(EC.to_numpy()[allu], PCm.to_numpy()[allu])[0, 1]:.2f}")

    pd.set_option("display.width", 250)
    print(SS.to_string(index=False))
    print(CB.drop(columns="proteins").to_string(index=False))
    print(pd.DataFrame(pairs).to_string(index=False))
    print(P.to_string(index=False))
    print(PC[PC["n_dims_M1"] >= 3][["gene", "dims_M1", "directions_M1", "dims_M2_sig"]].to_string(index=False))
