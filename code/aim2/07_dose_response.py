"""Aim 2 (protocol v0.4, section 5.7.3; revision of 2026-11-30), step 7. Dose-response, sexes pooled.

Only for proteins that are M1 FDR-significant for the exposure (continuous coding; for the 13 zero-heavy
exposures, continuous or ever/never coding). Covariates as M1.
  Continuous (5 dimensions; B4, C2, C4 and the 13 occupation scales): restricted cubic spline of the main metric,
    4 knots at the 5th/35th/65th/95th percentiles of the main set (3 knots when two coincide); joint Wald test of
    the non-linear terms (Rubin-pooled covariance).
  Zero-heavy (A1-A10, B1, B2, C5): never exposed = reference; the ever exposed in tertiles of cumulative exposure
    in the main set (C5: years unemployed); group effects (joint fit) and a trend test (group score 0-3 fitted as
    one term). Not done with < 150 ever exposed.
q values: BH over the tested proteins within exposure.

Output  results/aim2/pwas/dose_response.csv.gz (protein level), results/aim2/tables/dose_response.csv
Run from the project root:  python code/aim2/07_dose_response.py
"""
import sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import Study, bh, rcs, rcs_knots

OUT, TAB = "results/aim2/pwas", "results/aim2/tables"

if __name__ == "__main__":
    cat = pd.read_csv("data/derived/aim2v04b_exposures.csv"); lab = dict(zip(cat["id"], cat["label"]))
    R = pd.read_csv(f"{OUT}/pwas_long.csv.gz")
    R = R[R["model"] == "M1"]
    long, summ = [], []
    st = Study("main"); fr = st.fr
    gi = {g: j for j, g in enumerate(st.genes)}
    for _, c in cat.iterrows():
        e = c["id"]
        h = R[(R["exposure"] == e) & (R["q"] < .05)]
        genes = sorted(set(h["gene"]))
        row = dict(exposure=e, label=lab[e], type=c["dose"], n_hits=len(genes))
        if not genes:
            summ.append(row); continue
        cols = [gi[g] for g in genes]
        if not c["zero_heavy"]:
            x = fr[f"x_{e}"].to_numpy(float)
            ok = np.isfinite(x); k = rcs_knots(x[ok])
            if len(k) < 3:
                row["note"] = "fewer than 3 distinct knots"; summ.append(row); continue
            B = np.full((len(x), len(k) - 1), np.nan); B[ok] = rcs(x[ok], k)
            nm = [f"rcs_{e}_{j}" for j in range(B.shape[1])]
            for j, v in enumerate(nm): st.add(v, B[:, j])
            r = st.fit([dict(tag="spline", expo=nm, model="M1", joint=True, wald=nm[1:])], cols=cols, label=f"spline {e}")
            w = r[r["term"] == "wald"].copy()
            w["q"] = bh(w["p"].to_numpy())
            long.append(w.assign(exposure=e, kind="nonlinearity")[["exposure", "kind", "gene", "beta", "se", "p", "q"]].rename(columns={"beta": "chi2", "se": "df"}))
            row.update(knots=len(k), n_nonlinear_fdr=int((w["q"] < .05).sum()), n_nonlinear_p05=int((w["p"] < .05).sum()),
                       nonlinear_proteins=";".join(w.loc[w["q"] < .05, "gene"]))
        else:
            ever = fr[f"ev_{e}"].to_numpy(float); cum = fr[f"cum_{e}"].to_numpy(float)
            ok = np.isfinite(ever) & np.isfinite(cum) & np.isfinite(fr[f"x_{e}"].to_numpy(float))
            nev = int((ok & (ever == 1)).sum()); row["n_ever"] = nev
            if nev < 150:
                row["note"] = "< 150 ever exposed"; summ.append(row); continue
            grp = np.full(len(ever), np.nan); grp[ok & (ever == 0)] = 0
            ie = np.where(ok & (ever == 1))[0]
            rk = pd.Series(cum[ie]).rank(method="average").to_numpy()
            grp[ie] = 1 + np.minimum((3 * (rk - 0.5) / len(ie)).astype(int), 2)
            nm = [f"grp_{e}_{t}" for t in (1, 2, 3)]
            for t, v in zip((1, 2, 3), nm): st.add(v, np.where(np.isfinite(grp), (grp == t).astype(float), np.nan))
            st.add(f"trend_{e}", grp)
            r = st.fit([dict(tag="groups", expo=nm, model="M1", joint=True), dict(tag="trend", expo=[f"trend_{e}"], model="M1")], cols=cols, label=f"groups {e}")
            sgn = np.sign(h.groupby("gene")["beta"].first())                    # sign of the M1 association
            for t, v in zip((1, 2, 3), nm):
                g = r[r["term"] == v].set_index("gene")
                row[f"median_aligned_g{t}"] = round(float((g["beta"] * sgn.reindex(g.index)).median()), 4)
                long.append(g.reset_index().assign(exposure=e, kind=f"tertile {t}", q=np.nan)[["exposure", "kind", "gene", "beta", "se", "p", "q"]])
            tr = r[r["term"] == f"trend_{e}"].copy(); tr["q"] = bh(tr["p"].to_numpy())
            long.append(tr.assign(exposure=e, kind="trend")[["exposure", "kind", "gene", "beta", "se", "p", "q"]])
            cuts = [float(np.nanmax(cum[ie][grp[ie] == t])) for t in (1, 2)]
            row.update(n_trend_fdr=int((tr["q"] < .05).sum()), group_sizes="/".join(str(int((grp == t).sum())) for t in (1, 2, 3)),
                       tertile_upper_bounds="/".join(f"{v:.3g}" for v in cuts))
        summ.append(row)
    pd.concat(long, ignore_index=True).to_csv(f"{OUT}/dose_response.csv.gz", index=False)
    S = pd.DataFrame(summ); S.to_csv(f"{TAB}/dose_response.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60); print(S.drop(columns=[c for c in ("nonlinear_proteins",) if c in S]).to_string(index=False))
