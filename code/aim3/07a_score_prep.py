"""Part 3 (protocol v0.4, sections 6.6.2-6.6.3, 6.7.1; revision of 2026-11-30), step 7a. Fold-wise matrices for the score.

Training set (Part 2 main set), women and men together. Proteins: Part 2 kNN-imputed matrix, rank-based inverse
normal transform in the training set (both sexes together, as in Part 2). No imputation inside the folds (6.6.3).
Outer 10-fold split (seed 20261130); fold 0 = the whole training set (final model). For each outer fold, using the
outer training rows only, the proteins and D1-D5 are residualised on the M1 covariates (5.4.2; Part 3 rules):
technical covariates (season, date of blood draw, fasting time, UKB-PPP group, Olink plate), age at blood draw
(restricted cubic spline, knots at the 5/35/65/95th percentiles of the training rows), sex, age spline x sex,
assessment centre, ethnic group and highest qualification (missing as a category), in work in the blood-draw year.
Coefficients come from the training rows and are applied to the test rows; proteins and D1-D5 are then scaled by
the training-row mean and SD of the residuals (6.6.2 step 1).

Application set (6.7.1): the same proteins, inverse normal transformed in the application set, residualised there
on the M1 covariates the set has (all of the above except "in work in the blood-draw year", which comes from the
employment history), scaled to SD 1. The final model is applied to this matrix in 08_score_outcomes.py.

Output  data/derived/aim3v04b_score/f<k>_X.f32   (n x 2,916 float32, column-major, row order = training set by eid)
        data/derived/aim3v04b_score/f<k>_D.csv   residualised and scaled D1-D5 (all rows)
        data/derived/aim3v04b_score/folds.csv    eid, fold;  dims.txt (number of proteins)
        data/derived/aim3v04b_score/app_X.f32, app_eid.csv
Run from the project root:  python code/aim3/07a_score_prep.py
"""
import os, sys, time
sys.path.insert(0, "code/aim2"); sys.path.insert(0, "code/aim3")
import numpy as np, pandas as pd
from engine import int_transform, rcs, rcs_knots
from common import D, PFX, A2, SEED, DIMS

OUT = f"{D}/{PFX}score"
N_FOLD = 10


def design(d, tr, work=True):
    age = d["age_blood"].to_numpy(float)
    kn = rcs_knots(age[tr]); A = rcs(age, kn); fem = d["female"].to_numpy(float)[:, None]
    def cat(s, min_n=1):
        v = s.astype(str).where(s.notna(), "missing")
        vc = v[tr].value_counts(); lev = [L for L in vc.index[1:] if vc[L] >= min_n]
        return np.column_stack([(v == L).to_numpy(float) for L in lev])
    cols = [np.ones(len(d)), d[["season_sin", "season_cos", "blood_time", "fasting_h"]].to_numpy(float), cat(d["ppp_group"]),
            cat(d["olink_plate"]), A, fem, A * fem, cat(d["centre"]), cat(d["ethnic4"]), cat(d["edu_rank"])]
    if work: cols.append(d["working_at_blood"].to_numpy(float))
    return np.column_stack(cols)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t00 = time.time()
    fr = pd.read_csv(f"{D}/{PFX}frame.csv.gz", low_memory=False, dtype={"centre": str})
    x = pd.read_csv(f"{D}/{A2}frame.csv.gz", usecols=["eid"] + [f"x_{k}" for k in DIMS]).set_index("eid")
    info = pd.read_csv(f"{D}/{A2}proteins_imputed_rows.csv"); pos = pd.Series(np.arange(len(info)), index=info["eid"])
    M = np.load(f"{D}/{A2}proteins_imputed.npy", mmap_mode="r")
    rng = np.random.default_rng(SEED)

    d = fr[fr["training"] == 1].reset_index(drop=True)
    Y = int_transform(np.asarray(M[pos.loc[d["eid"]].to_numpy()], dtype="float64"))
    Dm = x.loc[d["eid"], [f"x_{k}" for k in DIMS]].to_numpy(float); assert np.isfinite(Dm).all()
    assert d["working_at_blood"].notna().all()
    n = len(d); fold = np.empty(n, int); fold[rng.permutation(n)] = np.arange(n) % N_FOLD + 1
    pd.DataFrame({"eid": d["eid"], "fold": fold}).to_csv(f"{OUT}/folds.csv", index=False)
    P = Y.shape[1]
    for f in range(0, N_FOLD + 1):
        tr = fold != f
        W = design(d, tr)
        B, *_ = np.linalg.lstsq(W[tr], np.column_stack([Y[tr], Dm[tr]]), rcond=None)
        E = np.column_stack([Y, Dm]) - W @ B
        E = (E - E[tr].mean(0)) / E[tr].std(0)
        E[:, :P].astype("float32").T.tofile(f"{OUT}/f{f}_X.f32")          # column-major for R
        pd.DataFrame(E[:, P:], columns=DIMS).to_csv(f"{OUT}/f{f}_D.csv", index=False)
        print(f"fold {f}: train {tr.sum()}, design cols {W.shape[1]}, {time.time() - t00:.0f}s", flush=True)
    open(f"{OUT}/dims.txt", "w").write(f"{P}\n")

    a = fr[fr["application"] == 1].reset_index(drop=True)
    Ya = int_transform(np.asarray(M[pos.loc[a["eid"]].to_numpy()], dtype="float64"))
    allr = np.ones(len(a), bool)
    W = design(a, allr, work=False)
    B, *_ = np.linalg.lstsq(W, Ya, rcond=None)
    Ea = Ya - W @ B; Ea = (Ea - Ea.mean(0)) / Ea.std(0)
    Ea.astype("float32").T.tofile(f"{OUT}/app_X.f32")
    a[["eid"]].to_csv(f"{OUT}/app_eid.csv", index=False)
    print("application", Ea.shape, f"{time.time() - t00:.0f}s")
