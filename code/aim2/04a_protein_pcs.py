"""Aim 2 (protocol v0.4, section 5.4.2), step 4a. Protein principal components as auxiliary variables of the
covariate imputation model (04b). Not used in any association model.

Per imputation sample (main set; sensitivity set "ext"), sexes together: rank-based inverse normal transform of the
measured values, missing values set to 0, first 10 principal components.

Output  data/derived/aim2v04b_protein_pcs.csv   set, eid, ppc1-ppc10
Run from the project root:  python code/aim2/04a_protein_pcs.py
"""
import sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import load_frame, load_proteins, int_transform

if __name__ == "__main__":
    fr = load_frame()
    out = []
    for s in ("main", "ext"):
        e = fr.loc[fr[s] == 1, "eid"].to_numpy()
        Y, _ = load_proteins(e, imputed=False)
        Z = int_transform(Y); Z[~np.isfinite(Z)] = 0.0
        U, S, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        pc = pd.DataFrame(U[:, :10] * S[:10], columns=[f"ppc{k}" for k in range(1, 11)])
        pc.insert(0, "eid", e); pc.insert(0, "set", s)
        out.append(pc)
        print(s, len(e), "share of variance, PCs 1-5:", (S[:5] ** 2 / (S ** 2).sum()).round(3))
    pd.concat(out).to_csv("data/derived/aim2v04b_protein_pcs.csv", index=False)
