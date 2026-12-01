"""Aim 2 (protocol v0.4, section 5.7.5), step 9a. Protein matrix for the module derivation.

Derivation sample = the imputation reference set (QC-passing baseline Olink participants outside S2; no exposure
data, no analysis-sample member), kNN-imputed values (no missing value). Within each sex: rank-based inverse
normal transform, residualise on the technical model (age spline with within-sex knots, assessment centre,
season, date of blood draw, fasting time, Olink plate), scale to SD 1. The two sexes are then stacked, so sex
differences in protein means do not create protein-protein correlation.

Output  data/derived/aim2v04b_module_expr.f32 (n x P, column-major float32), aim2v04b_module_expr_meta.csv,
        aim2v04b_module_expr_dim.txt
Run from the project root:  python code/aim2/09a_module_inputs.py
"""
import sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import int_transform, rcs, dummies, _qr_basis, _plate_centre

D = "data/derived"

if __name__ == "__main__":
    info = pd.read_csv(f"{D}/aim2v04b_proteins_imputed_rows.csv")
    pq = pd.read_csv(f"{D}/aim2v04b_protein_qc.csv"); pq = pq[pq["keep"] == 1]
    b = pd.read_csv(f"{D}/baseline_olink_i0.csv.gz", low_memory=False).set_index("eid")
    M = np.load(f"{D}/aim2v04b_proteins_imputed.npy", mmap_mode="r")
    ref = np.where(info["ref"].to_numpy() == 1)[0]
    d0 = b.reindex(info["eid"].to_numpy()[ref])
    assert d0["age_blood"].notna().all() and d0["olink_plate"].notna().all()
    parts, nsex = [], {}
    for s in ("Female", "Male"):
        i = ref[(d0["sex"] == s).to_numpy()]
        d = b.reindex(info["eid"].to_numpy()[i]).reset_index()
        Y = int_transform(np.asarray(M[i], dtype="float64"))
        date = pd.to_datetime(d["date_i0"]); doy = date.dt.day_of_year.to_numpy(float)
        fast = d["fasting_time"].fillna(d["fasting_time"].median()).clip(upper=24).to_numpy(float)
        base = np.column_stack([rcs(d["age_blood"].to_numpy(float)), dummies(d["centre"], 50), np.sin(2 * np.pi * doy / 365.25),
                                np.cos(2 * np.pi * doy / 365.25), (date - pd.Timestamp("2006-01-01")).dt.days.to_numpy(float) / 365.25, fast])
        base = (base - base.mean(0)) / base.std(0)
        plate = pd.factorize(d["olink_plate"])[0]
        X, _ = _plate_centre(np.column_stack([Y, base]), plate)
        Q = _qr_basis(X[:, Y.shape[1]:]); R = X[:, :Y.shape[1]]; R -= Q @ (Q.T @ R)
        R /= R.std(0)
        parts.append(R.astype("float32")); nsex[s] = len(i)
        print(s, "derivation sample:", R.shape, flush=True)
    R = np.vstack(parts)
    R.T.tofile(f"{D}/aim2v04b_module_expr.f32")
    pq[["protein_id", "gene", "panel4"]].to_csv(f"{D}/aim2v04b_module_expr_meta.csv", index=False)
    open(f"{D}/aim2v04b_module_expr_dim.txt", "w").write(f"{R.shape[0]} {R.shape[1]} {nsex['Female']} {nsex['Male']}")
    print("written", R.shape)
