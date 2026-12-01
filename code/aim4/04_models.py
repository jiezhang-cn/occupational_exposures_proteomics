"""Part 4 (protocol v0.4, sections 7.4-7.7), step 4. Occupational exposure protein score and multisystem phenotypes.

Score    Part 3 main score in the application set (results/aim3/score/score_application.csv.gz, column score_main:
         final model of the algorithm chosen in 07d_score_select.py, applied to the application-set protein matrix,
         standardised in the application set; 6.7.1). Not re-standardised within phenotype samples.
Model    phenotype (inverse normal transformed, 03_phenotypes.py) ~ score + covariates, OLS with HC1 standard errors,
         one model per phenotype, people with the phenotype. Fitted by Frisch-Waugh-Lovell (residualise score and
         phenotypes on the covariates; robust variances equal those of the full regression; HC1 factor n / (n - p)
         with p the full number of coefficients). Phenotypes with the same rows and covariate set share one design.
         Covariates by layer: 03_phenotypes.py docstring and protocol 7.4. Age spline: restricted cubic spline, knots
         at the 5/35/65/95th percentiles of the phenotype's main sample (kept in every version of that phenotype).
Versions main; lifestyle (+ smoking status, pack-years, alcohol frequency, BMI, IPAQ group, Townsend index, household
         income from Part 3's 5 imputed sets, aim3v04b_lifestyle_mi.csv.gz, Rubin's rules); excl_chronic (major chronic
         disease before the measurement date); excl_lipid_drug (lipid phenotypes); excl_beta_blocker (VO2max);
         Female, Male (sex and age spline x sex dropped).
Testing  BH within layer and version (brain: all 268 together); sex difference z = (b_F - b_M) / sqrt(se_F^2 + se_M^2), BH
         within layer.
Output   <out>/associations/score_phenotype_long.csv, score_phenotype_sex.csv, sensitivity_summary.csv
Run from the project root:  python code/aim4/04_models.py [score_csv] [out_dir]
         defaults: data/derived/aim4_score_application.csv.gz (03b_score.py; identical to Part 3's
         results/aim3/score/score_application.csv.gz, checked by 03b_score.py check), results/aim4
"""
import os, sys, time
sys.path.insert(0, "code/aim2"); sys.path.insert(0, "code/aim3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np, pandas as pd
from scipy import stats
from scipy.linalg import qr
from engine import rcs, rcs_knots, bh
from common import lifestyle_covariates

D = "data/derived"
SCORE = sys.argv[1] if len(sys.argv) > 1 else "data/derived/aim4_score_application.csv.gz"     # 03b_score.py
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/aim4"
IMAGING = {"brain_morph", "brain_dti", "imaging_height", "liver"}


def cat(s, rows):
    """Indicators (all levels but the most frequent in rows); missing is its own level."""
    v = pd.Series(s).astype(object).where(pd.Series(s).notna(), "missing").astype(str).to_numpy()
    vc = pd.Series(v[rows]).value_counts()
    return np.column_stack([(v == L).astype(float) for L in vc.index[1:]]) if len(vc) > 1 else np.zeros((len(v), 0))


def cont(x, rows):
    """Median-filled continuous covariate (median over rows) plus a missing indicator when any is missing in rows."""
    x = np.asarray(x, float); m = ~np.isfinite(x); med = np.nanmedian(x[rows]) if np.isfinite(x[rows]).any() else 0.0
    out = [np.where(m, med, x)]
    if m[rows].any(): out.append(m.astype(float))
    return np.column_stack(out)


def design(cv, rows, covset, knots, sex_specific=False):
    age = cv["age_scan" if covset in IMAGING else "age_blood"].to_numpy(float)
    A = rcs(np.where(np.isfinite(age), age, np.nanmedian(age[rows])), knots)
    cols = [np.ones(len(cv)), A]
    if not sex_specific:
        f = cv["female"].to_numpy(float)[:, None]; cols += [f, A * f]
    cols += [cat(cv["centre"], rows), cat(cv["ethnic4"], rows), cat(cv["edu_rank"], rows)]
    if covset in IMAGING:
        cols += [cont(cv["interval"], rows), cat(cv["imaging_centre"], rows)]
    if covset == "brain_morph": cols.append(cont(cv["etiv"], rows))
    if covset in ("imaging_height", "liver", "spiro", "vo2", "asi"): cols.append(cont(cv["height"], rows))
    if covset == "liver": cols.append(cat(cv["liver_protocol"], rows))
    if covset in ("blood", "biochem"):
        cols += [cont(cv["fasting"], rows), cont(cv["draw_hour"], rows), cv[["season_sin", "season_cos"]].to_numpy(float)]
    if covset == "biochem": cols.append(cont(cv["dilution"], rows))
    if covset == "spiro": cols.append(cat(cv["spiro_qc"], rows))
    if covset == "vo2": cols += [cat(cv["vo2_model"], rows), cat(cv["vo2_hr"], rows)]
    return np.column_stack(cols)


def log10_bh(lp):
    """Benjamini-Hochberg on log10 P (same as bh() but without underflow)."""
    lp = np.asarray(lp, float); m = len(lp); o = np.argsort(lp)
    r = lp[o] + np.log10(m) - np.log10(np.arange(1, m + 1))
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(r, 0.0); return out


def fwl(s, Y, W):
    """Score coefficient, HC1 SE and n for each column of Y (complete rows), covariates W (rank-revealing QR)."""
    Q, Rm, piv = qr(W, mode="economic", pivoting=True)
    d = np.abs(np.diag(Rm)); k = int((d > d[0] * 1e-10).sum()); Q = Q[:, :k]
    es = s - Q @ (Q.T @ s); EY = Y - Q @ (Q.T @ Y)
    ss = es @ es; b = es @ EY / ss
    U = EY - np.outer(es, b); n = len(s)
    v = (es ** 2) @ (U ** 2) / ss ** 2 * n / (n - k - 1)
    return b, np.sqrt(v), n


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(f"{OUT}/associations", exist_ok=True)
    dic = pd.read_csv("results/aim4/tables/phenotype_dictionary.csv")
    Z = pd.read_csv(f"{D}/aim4_pheno_int.csv.gz")
    cv = pd.read_csv(f"{D}/aim4_covariates.csv.gz", dtype={"centre": str, "imaging_centre": str, "liver_protocol": str,
                                                           "spiro_qc": str, "vo2_model": str, "vo2_hr": str})
    sc = pd.read_csv(SCORE)
    assert (Z["eid"].to_numpy() == cv["eid"].to_numpy()).all()
    s_all = sc.set_index("eid").reindex(cv["eid"])["score_main"].to_numpy(float)
    assert np.isfinite(s_all).all(), "score missing for some application-set members"
    print("score file", SCORE, "| mean %.3f sd %.3f" % (s_all.mean(), s_all.std()), flush=True)
    Y_all = Z[dic["key"]].to_numpy(float)
    mi = pd.read_csv(f"{D}/aim3v04b_lifestyle_mi.csv.gz")
    LIFE = [lifestyle_covariates(mi[mi["imp"] == m].set_index("eid").loc[cv["eid"]]) for m in range(1, 6)]
    female = (cv["sex"] == "Female").to_numpy()
    chronic = {c: cv[c].to_numpy(float) for c in ("chronic_base", "chronic_scan")}

    knots = {}
    for j, r in dic.iterrows():
        age = cv["age_scan" if r["covset"] in IMAGING else "age_blood"].to_numpy(float)
        knots[j] = rcs_knots(age[np.isfinite(Y_all[:, j])])

    def run(version, sel, extra_rows=None, sex_specific=False, life=False):
        """Fit the phenotypes in sel (index into dic); extra_rows: boolean row filter; returns a list of dicts."""
        out = []
        masks = {}
        for j in sel:
            rows = np.isfinite(Y_all[:, j])
            if extra_rows is not None: rows &= extra_rows(j)
            key = (dic.at[j, "covset"], tuple(knots[j]), rows.tobytes())
            masks.setdefault(key, []).append(j)
        for (covset, kn, _), js in masks.items():
            rows = np.isfinite(Y_all[:, js[0]])
            if extra_rows is not None: rows &= extra_rows(js[0])
            if rows.sum() < 50: continue
            W = design(cv, rows, covset, np.array(kn), sex_specific)
            Ys = Y_all[np.ix_(rows, js)]; s = s_all[rows]
            if not life:
                b, se, nn = fwl(s, Ys, W[rows])
            else:
                B, V = [], []
                for L in LIFE:
                    bb, ss, nn = fwl(s, Ys, np.column_stack([W[rows], L[rows]])); B.append(bb); V.append(ss ** 2)
                B, V = np.array(B), np.array(V)
                b = B.mean(0); se = np.sqrt(V.mean(0) + (1 + 1 / len(LIFE)) * B.var(0, ddof=1))
            for t, j in enumerate(js):
                out.append(dict(version=version, key=dic.at[j, "key"], beta=b[t], se=se[t], n=int(nn)))
        return out

    allj = list(dic.index)
    res = run("main", allj); print("main", f"{time.time() - t0:.0f}s", flush=True)
    res += run("lifestyle", allj, life=True); print("lifestyle", f"{time.time() - t0:.0f}s", flush=True)
    res += run("excl_chronic", allj, extra_rows=lambda j: chronic["chronic_scan" if dic.at[j, "covset"] in IMAGING else "chronic_base"] == 0)
    res += run("excl_lipid_drug", [j for j in allj if dic.at[j, "lipid"]], extra_rows=lambda j: cv["lipid_drug"].to_numpy() == 0)
    res += run("excl_beta_blocker", list(dic.index[dic["key"] == "cr_30038"]), extra_rows=lambda j: cv["beta_blocker"].to_numpy() == 0)
    res += run("Female", allj, extra_rows=lambda j: female, sex_specific=True)
    res += run("Male", allj, extra_rows=lambda j: ~female, sex_specific=True)
    print("all versions", f"{time.time() - t0:.0f}s", flush=True)

    R = pd.DataFrame(res).merge(dic[["key", "layer", "group", "label"]], on="key")
    R["p"] = 2 * stats.norm.sf(np.abs(R["beta"] / R["se"]))
    R["q"] = R.groupby(["version", "layer"])["p"].transform(bh)
    # log10 P and log10 q without underflow (P < 1e-300 for the strongest blood associations), for plotting
    R["log10_p"] = (stats.norm.logsf(np.abs(R["beta"] / R["se"])) + np.log(2)) / np.log(10)
    R["log10_q"] = R.groupby(["version", "layer"])["log10_p"].transform(log10_bh)
    R["lo"], R["hi"] = R["beta"] - 1.96 * R["se"], R["beta"] + 1.96 * R["se"]
    R = R[["version", "layer", "group", "key", "label", "n", "beta", "se", "lo", "hi", "p", "q", "log10_p", "log10_q"]]
    R.to_csv(f"{OUT}/associations/score_phenotype_long.csv", index=False)

    S = R[R["version"].isin(["Female", "Male"])].pivot(index="key", columns="version", values=["beta", "se", "n"])
    S.columns = [f"{a}_{b}" for a, b in S.columns]; S = S.dropna().reset_index().merge(dic[["key", "layer", "label"]], on="key")
    S["z_diff"] = (S["beta_Female"] - S["beta_Male"]) / np.sqrt(S["se_Female"] ** 2 + S["se_Male"] ** 2)
    S["p_diff"] = 2 * stats.norm.sf(np.abs(S["z_diff"])); S["q_diff"] = S.groupby("layer")["p_diff"].transform(bh)
    S.to_csv(f"{OUT}/associations/score_phenotype_sex.csv", index=False)

    M = R[R["version"] == "main"].set_index("key")
    summ = []
    for v in ["lifestyle", "excl_chronic", "excl_lipid_drug", "excl_beta_blocker", "Female", "Male"]:
        A = R[R["version"] == v].set_index("key")
        for L in dic["layer"].unique():
            k = [x for x in A.index if x in M.index and M.at[x, "layer"] == L and M.at[x, "q"] < 0.05]
            if not k: continue
            bm, bv = M.loc[k, "beta"].to_numpy(), A.loc[k, "beta"].to_numpy()
            summ.append(dict(version=v, layer=L, n_main_sig=len(k), slope=float(bm @ bv / (bm @ bm)),
                             same_direction=float(np.mean(np.sign(bm) == np.sign(bv))), n_sig_in_version=int((A.loc[k, "q"] < .05).sum())))
    pd.DataFrame(summ).to_csv(f"{OUT}/associations/sensitivity_summary.csv", index=False)

    pd.set_option("display.width", 220)
    T = M.reset_index().groupby("layer", sort=False).agg(n_pheno=("key", "size"), n_sig=("q", lambda q: int((q < .05).sum())),
                                                          max_abs_beta=("beta", lambda b: float(np.abs(b).max())), n_median=("n", "median"))
    print(T.to_string()); print(pd.DataFrame(summ).round(3).to_string(index=False))
    print("sex differences q<0.05:", int((S["q_diff"] < .05).sum()), f"| done {time.time() - t0:.0f}s")
