"""Aim 2 (protocol v0.4, section 5.2.2), step 3. k-nearest-neighbour imputation of missing protein values.

Done once; the imputed matrix is shared by this part and the later parts. Uses protein values only.
  reference set   QC-passing baseline Olink participants outside S2 (01_olink_qc.py)
  standardisation each protein z-transformed with the reference set's mean and SD (observed values); the same
                  mean and SD for every sample
  imputer         scikit-learn KNNImputer, k = round(sqrt(n reference)), nan_euclidean distance, uniform weights
                  (the last two are the function's defaults); fitted on the reference set only, so neighbours come
                  only from the reference set
  imputed         every QC-passing sample (reference set and S2)
Evaluation (as Oh et al. 2025)
  1  in the samples with no missing value (S2 and reference set separately), cells set to missing completely at
     random at the overall post-QC missing rate (fixed seed)
  2  for the masked reference samples the imputer is refitted on the reference set with those cells missing, so a
     sample's true values cannot serve as neighbours
  3  masked cells imputed (S2: the main imputer; reference: the refitted one); mean absolute error (z units)
     overall and per protein, Pearson r of imputed and true values per protein
  4  mean imputation (z = 0) as the comparison
Output  data/derived/aim2v04b_proteins_imputed.npy        float32, QC-passing samples x 2,916 proteins, z scale
        data/derived/aim2v04b_proteins_imputed_rows.csv   eid, S2, ref, n_imputed (row order of the matrix)
        data/derived/aim2v04b_protein_ref_scale.csv       gene, ref_mean, ref_sd (NPX)
        results/aim2/tables/imputation_eval.csv
        results/aim2/supplementary_data/imputation_eval_protein.csv, imputation_eval_cells.csv.gz (sample of cells)
Run from the project root:  python code/aim2/03_impute_proteins.py   (about 20 minutes, 8 processes)
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import time
import numpy as np, pandas as pd
import sklearn
from sklearn.impute import KNNImputer
from joblib import Parallel, delayed

D, TAB, SUP = "data/derived", "results/aim2/tables", "results/aim2/supplementary_data"
SEED = 20261130
N_JOBS = 8


def transform_rows(imp, X):
    with sklearn.config_context(working_memory=512):
        return imp.transform(X).astype("float32")


def par_transform(imp, X, n_jobs=N_JOBS):
    """KNNImputer.transform in row blocks (identical to one call: each row is imputed independently)."""
    miss = ~np.isfinite(X).all(1)
    out = X.astype("float32").copy()
    idx = np.where(miss)[0]
    if len(idx) == 0: return out
    blocks = np.array_split(idx, max(1, min(n_jobs * 4, len(idx) // 200)))
    parts = Parallel(n_jobs=n_jobs, max_nbytes="1M")(delayed(transform_rows)(imp, X[b]) for b in blocks)
    for b, p in zip(blocks, parts): out[b] = p
    return out


if __name__ == "__main__":
    for p in (TAB, SUP): os.makedirs(p, exist_ok=True)
    t0 = time.time()
    eids = pd.read_csv(f"{D}/olink_i0_eids.csv")["eid"].to_numpy()
    q = pd.read_csv(f"{D}/aim2v04b_olink_sample_qc.csv")
    assert (q["eid"].to_numpy() == eids).all()
    pq = pd.read_csv(f"{D}/aim2v04b_protein_qc.csv"); keep = pq["keep"].to_numpy() == 1
    rows = np.where(q["qc_pass"].to_numpy() == 1)[0]
    M = np.load(f"{D}/olink_i0_npx.npy", mmap_mode="r")
    X = np.asarray(M[rows], dtype="float64")[:, keep]
    info = q.iloc[rows][["eid", "S2", "ref"]].reset_index(drop=True)
    ref = info["ref"].to_numpy() == 1; s2 = info["S2"].to_numpy() == 1
    assert (ref | s2).all() and not (ref & s2).any()
    mu = np.nanmean(X[ref], 0); sd = np.nanstd(X[ref], 0, ddof=1)
    Z = (X - mu) / sd; del X
    pd.DataFrame({"gene": pq.loc[keep, "gene"].to_numpy(), "ref_mean": mu, "ref_sd": sd}).to_csv(f"{D}/aim2v04b_protein_ref_scale.csv", index=False)
    obs = np.isfinite(Z)
    k = int(round(np.sqrt(ref.sum())))
    rate = 1 - obs.mean()
    print(f"QC-passing samples {len(Z):,} (reference {ref.sum():,}, S2 {s2.sum():,}); proteins {Z.shape[1]:,}; k = {k}; "
          f"missing {100 * rate:.2f}%; sklearn {sklearn.__version__}", flush=True)

    # ---- main imputation ------------------------------------------------------------------------
    imp = KNNImputer(n_neighbors=k, weights="uniform", metric="nan_euclidean").fit(Z[ref])
    Zi = par_transform(imp, Z)
    assert np.isfinite(Zi).all()
    assert np.allclose(Zi[obs], Z[obs].astype("float32"))
    np.save(f"{D}/aim2v04b_proteins_imputed.npy", Zi)
    info["n_imputed"] = (~obs).sum(1)
    info.to_csv(f"{D}/aim2v04b_proteins_imputed_rows.csv", index=False)
    print(f"imputed {int((~obs).sum()):,} cells; {time.time() - t0:.0f}s", flush=True)

    # ---- evaluation ---------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    comp = obs.all(1)
    res, cells = [], []
    for grp, sel in (("S2", comp & s2), ("Reference set", comp & ref)):
        ii = np.where(sel)[0]
        T = Z[ii].copy()
        mask = rng.random(T.shape) < rate
        Tm = T.copy(); Tm[mask] = np.nan
        if grp == "S2":
            P = par_transform(imp, Tm)
        else:
            Zr = Z[ref].copy()
            pos = np.searchsorted(np.where(ref)[0], ii)
            Zr[pos] = Tm
            imp2 = KNNImputer(n_neighbors=k, weights="uniform", metric="nan_euclidean").fit(Zr)
            P = par_transform(imp2, Tm); del Zr, imp2
        err = np.abs(P - T)[mask]; err0 = np.abs(T)[mask]
        res.append(dict(group=grp, samples=len(ii), masked_cells=int(mask.sum()), masked_pct=round(100 * mask.mean(), 2),
                        mae_knn=round(float(err.mean()), 4), mae_mean_imputation=round(float(err0.mean()), 4),
                        ratio=round(float(err.mean() / err0.mean()), 3),
                        r_pooled=round(float(np.corrcoef(P[mask], T[mask])[0, 1]), 4)))
        per = []
        for j in range(T.shape[1]):
            m = mask[:, j]
            per.append((np.abs(P[m, j] - T[m, j]).mean(), np.abs(T[m, j]).mean(),
                        np.corrcoef(P[m, j], T[m, j])[0, 1] if m.sum() > 2 else np.nan, int(m.sum())))
        per = np.array(per)
        res[-1].update(protein_mae_median=round(float(np.median(per[:, 0])), 4), protein_mae_q1=round(float(np.quantile(per[:, 0], .25)), 4),
                       protein_mae_q3=round(float(np.quantile(per[:, 0], .75)), 4), protein_r_median=round(float(np.nanmedian(per[:, 2])), 4),
                       protein_r_below_0_3=int((per[:, 2] < 0.3).sum()))
        tag = "s2" if grp == "S2" else "ref"
        cells_i = np.argwhere(mask)
        pick = rng.choice(len(cells_i), min(20000, len(cells_i)), replace=False)
        cells.append(pd.DataFrame({"group": grp, "gene": pq.loc[keep, "gene"].to_numpy()[cells_i[pick, 1]],
                                   "true_z": T[mask][pick], "imputed_z": P[mask][pick]}))
        if grp == "S2":
            PP = pd.DataFrame({"gene": pq.loc[keep, "gene"].to_numpy(), "miss_pct_qc": np.round(100 * (1 - obs.mean(0)), 3)})
        PP[f"mae_{tag}"] = per[:, 0].round(4); PP[f"mae_mean_{tag}"] = per[:, 1].round(4); PP[f"r_{tag}"] = per[:, 2].round(4); PP[f"cells_{tag}"] = per[:, 3].astype(int)
        print(res[-1], f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(res).to_csv(f"{TAB}/imputation_eval.csv", index=False)
    PP.to_csv(f"{SUP}/imputation_eval_protein.csv", index=False)
    pd.concat(cells).to_csv(f"{SUP}/imputation_eval_cells.csv.gz", index=False)
    print(f"done, {time.time() - t0:.0f}s")
