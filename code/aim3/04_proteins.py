"""Part 3 (protocol v0.4, sections 6.4.1, 6.5.2; revision of 2026-11-30), step 4. Protein matrices of the analysis sets.

For each set (atlas; application; training): the 2,916 proteins of the Part 2 kNN-imputed matrix (5.2.2; no
missing value), rank-based inverse normal transform in that set with both sexes together, residualised on the
technical covariates -- fasting time, season (sine/cosine of day of year), date of blood draw (storage time),
UKB-PPP group, Olink plate (fixed effects by within-plate centring) -- and scaled to SD 1. Age and sex are not
removed: age is the Cox time scale and sex a stratum. The general component of Part 2 (5.7.5) is added as one more
column, MG = proteins x the Part 2 derivation weights (aim2v04b_modules.csv), standardised in the set.

Output  data/derived/aim3v04b_prot_<set>.npy (float32, n x 2,917; last column MG), aim3v04b_prot_<set>_eid.csv,
        data/derived/aim3v04b_prot_genes.csv
Run from the project root:  python code/aim3/04_proteins.py
"""
import sys
sys.path.insert(0, "code/aim2"); sys.path.insert(0, "code/aim3")
import numpy as np, pandas as pd
from engine import int_transform, dummies, _qr_basis, _plate_centre
from common import D, PFX, A2

if __name__ == "__main__":
    fr = pd.read_csv(f"{D}/{PFX}frame.csv.gz", low_memory=False)
    pq = pd.read_csv(f"{D}/{A2}protein_qc.csv"); pq = pq[pq["keep"] == 1]
    mod = pd.read_csv(f"{D}/{A2}modules.csv")
    genes = pq["gene"].to_numpy(); assert (mod["gene"].to_numpy() == genes).all()
    pd.DataFrame({"gene": list(genes) + ["MG"]}).to_csv(f"{D}/{PFX}prot_genes.csv", index=False)
    w = mod["general_weight"].to_numpy()
    info = pd.read_csv(f"{D}/{A2}proteins_imputed_rows.csv")
    pos = pd.Series(np.arange(len(info)), index=info["eid"])
    M = np.load(f"{D}/{A2}proteins_imputed.npy", mmap_mode="r")
    assert M.shape[1] == len(genes)
    for setname in ("atlas", "application", "training"):
        d = fr[fr[setname] == 1].reset_index(drop=True)
        Y = int_transform(np.asarray(M[pos.loc[d["eid"]].to_numpy()], dtype="float64"))
        base = np.column_stack([d[["season_sin", "season_cos", "blood_time", "fasting_h"]].to_numpy(float), dummies(d["ppp_group"])])
        base = (base - base.mean(0)) / base.std(0)
        plate = pd.factorize(d["olink_plate"])[0]
        X, _ = _plate_centre(np.column_stack([Y, base]), plate)
        p = Y.shape[1]; del Y
        Q = _qr_basis(X[:, p:]); R = X[:, :p]; R -= Q @ (Q.T @ R)
        R /= R.std(0)
        mg = R @ w; mg = (mg - mg.mean()) / mg.std()
        Z = np.column_stack([R, mg]).astype("float32"); del X, R
        np.save(f"{D}/{PFX}prot_{setname}.npy", Z)
        d[["eid"]].to_csv(f"{D}/{PFX}prot_{setname}_eid.csv", index=False)
        print(setname, Z.shape, "finite", bool(np.isfinite(Z).all()), flush=True)
