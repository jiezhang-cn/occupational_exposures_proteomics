"""Part 3 (protocol v0.4, section 6.4.2 "general component"), step 5a. Part 2 "M1 + general component" for all 2,916 proteins.

The GC-removed overlap needs the exposure side of the Part 2 sensitivity analysis "+ General component" (5.8) for every
protein, not only the M1 FDR proteins. This script fits exactly that specification with the Part 2 engine (main set,
kNN-imputed proteins, M1 + MG, MG = Part 2 general component from 09c, one dimension at a time, 5 covariate
imputations, Rubin's rules). When Part 2's own output (results/aim2/pwas/pwas_sensitivity.csv.gz) exists, its rows for
this analysis are compared with these and the largest absolute difference is printed.
q: BH over the 2,916 proteins within exposure.
Output  data/derived/aim3v04b_part2_m1_gc.csv.gz   exposure, gene, beta, se, z, p, q
Run from the project root:  python code/aim3/05a_part2_gc.py
"""
import os, sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import Study, bh

D = "data/derived"
if __name__ == "__main__":
    st = Study("main")
    eg = pd.read_csv(f"{D}/aim2v04b_module_eigengenes.csv.gz", usecols=["eid", "MG"]).set_index("eid")
    st.add("MG", eg["MG"].reindex(st.fr["eid"]).to_numpy())
    r = st.fit([dict(tag="gc", expo=[f"x_D{k}" for k in range(1, 6)], model="M1", adj=["MG"])], n_jobs=4, label="M1+GC")
    r["exposure"] = r["term"].str.replace("x_", "", regex=False)
    r["q"] = r.groupby("exposure")["p"].transform(bh)
    R = r[["exposure", "gene", "beta", "se", "z", "p", "q"]]
    R.to_csv(f"{D}/aim3v04b_part2_m1_gc.csv.gz", index=False)
    print(R.assign(hit=R["q"] < .05).groupby("exposure")["hit"].sum().to_string())
    p2 = "results/aim2/pwas/pwas_sensitivity.csv.gz"
    if os.path.exists(p2):
        S = pd.read_csv(p2)
        tagcol = [c for c in S.columns if S[c].astype(str).str.contains("General component").any()]
        if tagcol:
            S = S[S[tagcol[0]].astype(str).str.contains("General component")]
            m = S.merge(R, on=["exposure", "gene"], suffixes=("_p2", ""))
            print("compared with Part 2:", len(m), "rows; max |beta difference|", float((m["beta_p2"] - m["beta"]).abs().max()))
