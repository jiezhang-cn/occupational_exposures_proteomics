"""Part 3 (protocol v0.4, section 6.4.2; revision of 2026-11-30), step 5b. Overlap of exposure-related and outcome-related proteins.

Sets      E_k  proteins with Part 2 M1 FDR q < 0.05 for dimension k (D1-D5); E = union; specific (one E_k) / shared
          O_j  proteins with atlas FDR q < 0.05 for outcome j;  O_c = union of O_j over the outcomes of category c
               (9 disease categories of 6.3 + death);  background = the 2,916 panel proteins (MG excluded)
Direction s = sign(beta_kp) x sign(log HR_pj) for p in E_k and O_j; s = +1 "risk-concordant"
Items     1 counts  |E_k & O_j|, share of E_k, share of O_j
          2 background  share of the other panel proteins (not in E_k) that are in O_j; odds ratio
          3 risk direction  share of risk-concordant overlap proteins (category / union level: over protein-outcome or
            dimension-protein pairs)
          4 effect correlation  Pearson r between the Part 2 M1 z values and the atlas z values over all 2,916 proteins
            (dimension x outcome only); null reference sqrt(n_train / n_atlas) x the partial correlation, in the
            training set, of the dimension with the outcome (event during the atlas follow-up from blood draw, among
            people at risk at blood draw) given the M1 covariates; test (r - r_ref) / SE_jackknife, two-sided normal P,
            BH over all dimension x outcome pairs of the version
          5 protein composition (main version): protein table, specific vs shared comparison, module distribution
CIs       delete-one-module jackknife (Part 2 modules, 5.7.5; unassigned proteins form one block; 17 blocks); log scale
          for odds ratios; no Fisher P. Risk-direction CI only with >= 10 overlap proteins. Haldane correction (+0.5)
          when a 2 x 2 cell is 0 (flagged).
Versions  main  Part 2 M1  x  atlas "main"
          gc    Part 2 M1 + general component (05a)  x  atlas "gc"; the null partial correlation also adjusts for MG
          app   Part 2 M1  x  atlas "app_main" (application set, no training-set member); null reference 0
Output    results/aim3/overlap/overlap_outcome.csv, overlap_category.csv, overlap_union.csv, overlap_proteins.csv,
          overlap_specific_shared.csv, overlap_modules.csv, general_component.csv
Run from the project root:  python code/aim3/05b_overlap.py   (after 05_atlas.py and 05a_part2_gc.py)
"""
import os, sys, warnings
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
warnings.filterwarnings("ignore", "Mean of empty slice")
sys.path.insert(0, "code/aim3"); sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from scipy import stats
from engine import rcs, rcs_knots
from common import D, PFX, A2, DIMS, CATEGORIES, SRC_CENS, load_frame, follow_up, bh, part2_m1

OUT = "results/aim3/overlap"
ATLAS = {"main": "main", "gc": "gc", "app": "app_main"}


def m1_design(d, mg=None):
    age = d["age_blood"].to_numpy(float); A = rcs(age, rcs_knots(age)); fem = d["female"].to_numpy(float)[:, None]
    def cat(s):
        v = s.astype(str).where(s.notna(), "missing"); vc = v.value_counts()
        return np.column_stack([(v == L).to_numpy(float) for L in vc.index[1:]])
    cols = [np.ones(len(d)), d[["season_sin", "season_cos", "blood_time", "fasting_h"]].to_numpy(float), cat(d["ppp_group"]),
            cat(d["olink_plate"]), A, fem, A * fem, cat(d["centre"]), cat(d["ethnic4"]), cat(d["edu_rank"]),
            d["working_at_blood"].to_numpy(float)]
    if mg is not None: cols.append(mg)
    return np.column_stack(cols)


def resid(W, y):
    b, *_ = np.linalg.lstsq(W, y, rcond=None)
    return y - W @ b


def jk(theta_full, theta_blocks):
    """Delete-one-group jackknife SE along axis 0 of theta_blocks (G x ...)."""
    G = theta_blocks.shape[0]
    m = np.nanmean(theta_blocks, 0)
    return np.sqrt((G - 1) / G * np.nansum((theta_blocks - m) ** 2, 0))


def stats_matrix(Em, Om, sB, sH, keep, Ze=None, Zo=None):
    """Item 1-4 statistics for all (k, j) on the kept proteins. Em K x P, Om J x P (bool); sB K x P, sH J x P signs."""
    Ek, Oj = Em[:, keep].astype(float), Om[:, keep].astype(float)
    P = keep.sum()
    a = Ek @ Oj.T
    nE = Ek.sum(1)[:, None]; nO = Oj.sum(1)[None, :]
    b = nE - a; c = nO - a; d = P - nE - c
    zero = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    h = np.where(zero, 0.5, 0.0)
    lor = np.log(((a + h) * (d + h)) / ((b + h) * (c + h)))
    S = (Ek * sB[:, keep]) @ (Oj * sH[:, keep]).T                     # sum of s over the overlap
    conc = np.where(a > 0, (a + S) / (2 * np.maximum(a, 1)), np.nan)
    out = dict(a=a, nE=nE + 0 * a, nO=nO + 0 * a, share_E=a / np.maximum(nE, 1), share_bg=c / np.maximum(P - nE, 1),
               share_O=np.where(nO > 0, a / np.maximum(nO, 1), np.nan), lor=lor, zero=zero, conc=conc)
    if Ze is not None:
        A = Ze[:, keep]; B = Zo[:, keep]
        A = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True); B = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
        out["r"] = A @ B.T / P
    return out


def table(Em, Om, sB, sH, blocks, rows_k, rows_j, Ze=None, Zo=None):
    full = stats_matrix(Em, Om, sB, sH, np.ones(Em.shape[1], bool), Ze, Zo)
    keys = [k for k in ("share_E", "share_bg", "share_O", "lor", "conc", "r") if k in full]
    B = {k: [] for k in keys}
    for g in np.unique(blocks):
        s = stats_matrix(Em, Om, sB, sH, blocks != g, Ze, Zo)
        for k in keys: B[k].append(s[k])
    se = {k: jk(full[k], np.array(B[k])) for k in keys}
    recs = []
    for i, kname in enumerate(rows_k):
        for j, jname in enumerate(rows_j):
            r = dict(dimension=kname, target=jname, n_E=int(full["nE"][i, j]), n_O=int(full["nO"][i, j]), n_overlap=int(full["a"][i, j]))
            small = r["n_E"] < 10
            for k in keys:
                v, s_ = full[k][i, j], se[k][i, j]
                if small and k in ("share_bg", "lor", "conc"): v = np.nan
                if k == "conc" and r["n_overlap"] < 10: s_ = np.nan
                lo, hi = v - 1.96 * s_, v + 1.96 * s_
                if k == "lor":
                    r.update(OR=np.exp(v), OR_lo=np.exp(lo), OR_hi=np.exp(hi), OR_haldane=bool(full["zero"][i, j]))
                else:
                    if k != "r": lo, hi = max(lo, 0.0), min(hi, 1.0)
                    r.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_se": s_})
            recs.append(r)
    return pd.DataFrame(recs)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fr, ev, cat = load_frame()
    genes = pd.read_csv(f"{D}/{PFX}prot_genes.csv")["gene"].to_numpy()[:-1]; P = len(genes); gi = pd.Series(np.arange(P), index=genes)
    mod = pd.read_csv(f"{D}/{A2}modules.csv"); assert (mod["gene"].to_numpy() == genes).all()
    blocks = mod["module"].to_numpy()
    at_all = pd.read_csv(os.environ.get("AIM3_ATLAS", "results/aim3/atlas/atlas_long.csv.gz"))   # override only for testing
    at_all["z"] = at_all["beta"] / at_all["se"]
    outs = [o for o in cat["outcome"] if o in set(at_all.loc[at_all["analysis"] == "main", "outcome"])]
    catg = cat.set_index("outcome")

    # ---- null-reference partial correlations (training set, atlas follow-up from blood draw) ----------------
    tr = fr[fr["training"] == 1].reset_index(drop=True); evt = ev[fr["training"] == 1].reset_index(drop=True)
    x = pd.read_csv(f"{D}/{A2}frame.csv.gz", usecols=["eid"] + [f"x_{k}" for k in DIMS]).set_index("eid").loc[tr["eid"]].to_numpy(float)
    mgt = np.load(f"{D}/{PFX}prot_training.npy", mmap_mode="r")[:, -1].astype(float)
    assert (pd.read_csv(f"{D}/{PFX}prot_training_eid.csv")["eid"].to_numpy() == tr["eid"].to_numpy()).all()
    partial = []
    for o in outs:
        oc = catg.loc[o]
        _, _, event, ok = follow_up(tr, evt[o], "date_i0", SRC_CENS[oc["source"]])
        if oc["sex"] != "both": ok &= (tr["sex"] == oc["sex"]).to_numpy()
        dd = tr[ok].reset_index(drop=True)
        for ver, mg in (("main", None), ("gc", mgt[ok][:, None])):
            W = m1_design(dd, mg)
            Rr = resid(W, np.column_stack([event[ok].astype(float), x[ok]]))
            ey = Rr[:, 0]
            for k, e in enumerate(DIMS):
                ex = Rr[:, k + 1]
                partial.append(dict(version=ver, dimension=e, outcome=o, n_train=int(ok.sum()), r_partial=float(np.corrcoef(ex, ey)[0, 1])))
    partial = pd.DataFrame(partial)

    res_o, res_c, res_u = [], [], []
    for ver in ("main", "gc", "app"):
        m1 = part2_m1("gc" if ver == "gc" else "main")
        Ze = np.vstack([m1[m1["exposure"] == e].set_index("gene").loc[genes, "z"].to_numpy() for e in DIMS])
        Em = np.vstack([(m1[m1["exposure"] == e].set_index("gene").loc[genes, "q"] < .05).to_numpy() for e in DIMS])
        sB = np.sign(np.vstack([m1[m1["exposure"] == e].set_index("gene").loc[genes, "beta"].to_numpy() for e in DIMS]))
        at = at_all[(at_all["analysis"] == ATLAS[ver]) & (at_all["gene"] != "MG")]
        ov = [o for o in outs if o in set(at["outcome"])]
        if not ov: print("no atlas results for version", ver); continue
        piv =lambda col: np.vstack([at[at["outcome"] == o].set_index("gene").loc[genes, col].to_numpy() for o in ov])
        Zo, Om, sH = piv("z"), piv("q") < .05, np.sign(piv("beta"))
        n_atlas = at.groupby("outcome")["n"].max()
        # dimension x outcome
        T = table(Em, Om, sB, sH, blocks, DIMS, ov, Ze, Zo).rename(columns={"target": "outcome"})
        T["n_atlas"] = T["outcome"].map(n_atlas)
        if ver == "app":
            T["n_train"], T["r_partial"], T["r_ref"] = np.nan, np.nan, 0.0
        else:
            T = T.merge(partial[partial["version"] == ver].drop(columns="version"), on=["dimension", "outcome"], how="left")
            T["r_ref"] = np.sqrt(T["n_train"] / T["n_atlas"]) * T["r_partial"]
        T["z_dev"] = (T["r"] - T["r_ref"]) / T["r_se"]; T["p_dev"] = 2 * stats.norm.sf(np.abs(T["z_dev"])); T["q_dev"] = bh(T["p_dev"])
        T.insert(0, "version", ver); res_o.append(T)
        # dimension x category (sets O_c; risk direction over protein-outcome pairs)
        cats = [c for c in CATEGORIES if any(catg.loc[o, "category"] == c for o in ov)]
        Oc = np.vstack([Om[[i for i, o in enumerate(ov) if catg.loc[o, "category"] == c]].any(0) for c in cats])
        C = table(Em, Oc, sB, np.ones_like(Oc, float), blocks, DIMS, cats).rename(columns={"target": "category"})
        # risk direction at category level: pairs (p, j) within the category
        conc = []
        for c in cats:
            js = [i for i, o in enumerate(ov) if catg.loc[o, "category"] == c]
            for k in range(len(DIMS)):
                S = (Em[k][None, :] & Om[js]) * (sB[k][None, :] * sH[js])
                npair = int((Em[k][None, :] & Om[js]).sum()); spos = int((S > 0).sum())
                conc.append(dict(dimension=DIMS[k], category=c, n_pairs=npair, conc_pairs=spos / npair if npair else np.nan))
        C = C.drop(columns=[c for c in C.columns if c.startswith("conc")]).merge(pd.DataFrame(conc), on=["dimension", "category"])
        C.insert(0, "version", ver); res_c.append(C)
        # union E x outcome (risk direction over dimension-protein pairs)
        Eu = Em.any(0)[None, :]
        U = table(Eu, Om, np.ones_like(Eu, float), sH, blocks, ["E"], ov).rename(columns={"target": "outcome"})
        U = U.drop(columns=[c for c in U.columns if c.startswith("conc")])
        cp = []
        for i, o in enumerate(ov):
            M_ = Em & Om[i][None, :]; S = M_ * (sB * sH[i][None, :])
            cp.append(dict(outcome=o, n_pairs=int(M_.sum()), conc_pairs=float((S > 0).sum() / M_.sum()) if M_.sum() else np.nan))
        U = U.merge(pd.DataFrame(cp), on="outcome"); U.insert(0, "version", ver); res_u.append(U)

        if ver == "main":
            # ---- item 5: protein composition ----------------------------------------------------------
            E_idx = np.where(Em.any(0))[0]
            recs = []
            for p in E_idx:
                dims_p = [DIMS[k] for k in range(5) if Em[k, p]]
                pairs = [(DIMS[k], ov[j]) for k in range(5) for j in range(len(ov)) if Em[k, p] and Om[j, p]]
                conc_n = sum(1 for (k, o) in pairs if sB[DIMS.index(k), p] * sH[ov.index(o), p] > 0)
                outs_p = sorted({o for _, o in pairs}, key=ov.index)
                r = dict(gene=genes[p], n_dims=len(dims_p), cls="specific" if len(dims_p) == 1 else "shared",
                         dims="+".join(dims_p), directions="".join("+" if sB[DIMS.index(k), p] > 0 else "-" for k in dims_p),
                         n_outcomes=len(outs_p), outcomes=";".join(catg.loc[o, "abbr"] for o in outs_p),
                         n_categories=len({catg.loc[o, "category"] for o in outs_p}), n_pairs=len(pairs),
                         n_concordant=conc_n, n_discordant=len(pairs) - conc_n, module=int(blocks[p]))
                for k in DIMS: r[f"dir_{k}"] = int(sB[DIMS.index(k), p]) if Em[DIMS.index(k), p] else 0
                for c in CATEGORIES: r[f"pairs_{c}"] = sum(1 for (_, o) in pairs if catg.loc[o, "category"] == c)
                recs.append(r)
            Pt = pd.DataFrame(recs).sort_values(["n_pairs", "n_dims", "gene"], ascending=[False, False, True]).reset_index(drop=True)
            Pt.insert(0, "rank", np.arange(1, len(Pt) + 1))
            Pt.to_csv(f"{OUT}/overlap_proteins.csv", index=False)
            spec = Pt.set_index("gene")["cls"]
            ss = []
            for ci, c in enumerate(cats):
                inO = pd.Series(Oc[ci], index=genes)
                for cl in ("specific", "shared"):
                    g_ = spec.index[spec == cl]
                    ss.append(dict(category=c, cls=cl, n=len(g_), n_in_O=int(inO.loc[g_].sum()), share=float(inO.loc[g_].mean())))
            pd.DataFrame(ss).to_csv(f"{OUT}/overlap_specific_shared.csv", index=False)
            md = []
            for ci, c in enumerate(cats):
                for k in range(5):
                    ids = np.where(Em[k] & Oc[ci])[0]
                    for m_, n_ in pd.Series(blocks[ids]).value_counts().sort_index().items():
                        md.append(dict(dimension=DIMS[k], category=c, module=int(m_), n=int(n_)))
            pd.DataFrame(md).to_csv(f"{OUT}/overlap_modules.csv", index=False)

    O = pd.concat(res_o, ignore_index=True); O.to_csv(f"{OUT}/overlap_outcome.csv", index=False)
    pd.concat(res_c, ignore_index=True).to_csv(f"{OUT}/overlap_category.csv", index=False)
    pd.concat(res_u, ignore_index=True).to_csv(f"{OUT}/overlap_union.csv", index=False)

    # ---- general component: exposure side (Part 2) and outcome side (atlas) ------------------------------
    pm = pd.read_csv("results/aim2/pwas/pwas_modules.csv.gz"); pm = pm[(pm["module"] == "MG") & (pm["model"] == "M1")]
    g_at = at_all[(at_all["gene"] == "MG") & at_all["analysis"].isin(["main", "app_main"])]
    rows = [dict(side="exposure (Part 2 M1)", target=r.exposure, analysis="M1", estimate=r.beta, se=r.se, p=r.p) for r in pm.itertuples()]
    rows += [dict(side="outcome (atlas, HR per SD)", target=r.outcome, analysis=r.analysis, estimate=np.exp(r.beta), se=r.se, p=r.p) for r in g_at.itertuples()]
    pd.DataFrame(rows).to_csv(f"{OUT}/general_component.csv", index=False)

    pd.set_option("display.width", 250)
    s = O.groupby(["version", "dimension"]).agg(n_E=("n_E", "first"), share_E=("share_E", "median"), share_bg=("share_bg", "median"),
                                                 OR=("OR", "median"), conc=("conc", "median"), r=("r", "median"), r_ref=("r_ref", "median"),
                                                 sig=("q_dev", lambda q: int((q < .05).sum())), n=("q_dev", "size"))
    print(s.to_string())
