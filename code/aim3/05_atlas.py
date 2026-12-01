"""Part 3 (protocol v0.4, sections 6.4.1, 6.4.2, 6.10; revision of 2026-11-30), step 5. Protein-outcome atlas, sexes pooled.

Model   per protein x outcome: Cox, age as the time scale (entry = age at blood draw), stratified by assessment
        centre x sex, adjusted for ethnic group and highest qualification (missing as a category); protein per SD
        (technical covariates removed beforehand, 04_proteins.py). No occupational variable. People with the
        outcome on or before the blood-draw date are excluded from that outcome. Analysed when the set has >= 100
        incident events (single-sex outcomes: in that sex; their strata reduce to centre).
q       BH over the 2,916 proteins within outcome x analysis; the general component (MG) is reported but kept out
        of the family.
Analyses
        main       atlas set, all proteins and MG
        gc         atlas set, all proteins, + MG as a covariate (overlap after removing the general component, 6.4.2)
        app_main   application set (no training-set member), all proteins and MG (sample-overlap check, 6.10)
        excl2y     atlas set, exposure-related proteins E (Part 2 M1 FDR for any of D1-D5) and MG; people with the
                   outcome within 2 years of blood draw excluded (6.10)
        lifestyle  atlas set, E and MG, + smoking status and pack-years, alcohol frequency, BMI, IPAQ group,
                   Townsend index, household income (imputed set 1, 03_impute.R; run last)
Output  results/aim3/atlas/atlas_long.csv.gz   analysis, outcome, gene, beta, se, p, q, n, events, converged
        results/aim3/tables/outcome_events.csv  events and follow-up by set x outcome (and by sex)
Run from the project root:  python code/aim3/05_atlas.py [n_workers]
"""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "code/aim3")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from cox import CoxData, wald_p
from common import (D, PFX, MIN_EVENTS, SRC_CENS, load_frame, follow_up, strata, base_covariates, lifestyle_covariates,
                    bh, prune_cols, part2_m1)

OUT, TAB = "results/aim3/atlas", "results/aim3/tables"
NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def fit_chunk(Zc, cols, entry, exit_, event, strat, ok, C, b0, Hcc):
    cd = CoxData(entry[ok], exit_[ok], event[ok], strat[ok])
    Co = C[ok]; res = []
    for t, j in enumerate(cols):
        z = Zc[ok, t].astype(float)
        r = cd.fit(np.column_stack([z, Co]), beta0=np.concatenate([[0.0], b0]), Hcc=Hcc)
        res.append((j, r["beta"][0], r["se"][0], r["n"], r["events"], r["converged"]))
    return res


def run(Z, genes, d, evd, o, cols, C, analysis, skip=0.0):
    entry, exit_, event, ok = follow_up(d, evd, "date_i0", SRC_CENS[o["source"]], skip_years=skip)
    if o["sex"] != "both": ok &= (d["sex"] == o["sex"]).to_numpy()
    st = strata(d)
    cd = CoxData(entry[ok], exit_[ok], event[ok], st[ok])
    Cp_ok = prune_cols(C[ok], event[ok])
    Cp = np.zeros((len(C), Cp_ok.shape[1])); Cp[ok] = Cp_ok
    nf = cd.fit(Cp[ok]); b0, Hcc = nf["beta"], nf["info"]
    chunks = np.array_split(np.array(cols), max(NJ * 2, 1))
    parts = Parallel(n_jobs=NJ)(delayed(fit_chunk)(Z[:, ch], ch, entry, exit_, event, st, ok, Cp, b0, Hcc) for ch in chunks if len(ch))
    r = pd.DataFrame([x for p_ in parts for x in p_], columns=["j", "beta", "se", "n", "events", "converged"])
    r["gene"] = genes[r["j"]]; r["p"] = wald_p(r["beta"], r["se"])
    r["q"] = np.nan; fam = r["gene"] != "MG"
    r.loc[fam, "q"] = bh(r.loc[fam, "p"])
    r["outcome"], r["analysis"] = o["outcome"], analysis
    return r.drop(columns="j")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    t00 = time.time()
    fr, ev, cat = load_frame()
    genes = pd.read_csv(f"{D}/{PFX}prot_genes.csv")["gene"].to_numpy()
    P = len(genes) - 1; gi = {g: j for j, g in enumerate(genes)}
    m1 = part2_m1("main")
    E = sorted(set(m1.loc[m1["q"] < .05, "gene"]))
    sens_cols = [gi[g] for g in E] + [P]
    print("exposure-related proteins (union of D1-D5 M1 FDR):", len(E), flush=True)

    # ---- event counts in every set (pooled; and by sex for the supplementary sex analysis) ----------
    counts = []
    for setname, start in (("atlas", "date_i0"), ("training", "date_tq"), ("application", "date_i0")):
        idx = np.where(fr[setname] == 1)[0]; d = fr.iloc[idx]; evs = ev.iloc[idx]
        for _, o in cat.iterrows():
            entry, exit_, event, ok = follow_up(d, evs[o["outcome"]], start, SRC_CENS[o["source"]])
            for sx in ("All", "Female", "Male"):
                k = ok.copy()
                if o["sex"] != "both": k &= (d["sex"] == o["sex"]).to_numpy()
                if sx != "All": k &= (d["sex"] == sx).to_numpy()
                if k.sum() == 0: continue
                counts.append(dict(set=setname, sex=sx, outcome=o["outcome"], n=int(k.sum()), events=int(event[k].sum()),
                                   median_fu=float(np.median((exit_ - entry)[k]))))
    cnt = pd.DataFrame(counts).merge(cat[["outcome", "abbr", "label", "category", "sex"]].rename(columns={"sex": "outcome_sex"}), on="outcome")
    cnt["analysed"] = cnt["events"] >= MIN_EVENTS
    cnt.to_csv(f"{TAB}/outcome_events.csv", index=False)
    pooled = cnt[cnt["sex"] == "All"]
    print(pooled.pivot_table(index="abbr", columns="set", values="events", sort=False).to_string(), flush=True)

    res = []
    def todo(setname):
        p_ = pooled[(pooled["set"] == setname) & pooled["analysed"]]
        return cat[cat["outcome"].isin(p_["outcome"])]

    # ---- atlas set: main, gc, excl2y ---------------------------------------------------------------
    idx = np.where(fr["atlas"] == 1)[0]; d = fr.iloc[idx].reset_index(drop=True); evs = ev.iloc[idx].reset_index(drop=True)
    assert (pd.read_csv(f"{D}/{PFX}prot_atlas_eid.csv")["eid"].to_numpy() == d["eid"].to_numpy()).all()
    Z = np.load(f"{D}/{PFX}prot_atlas.npy")
    C0 = base_covariates(d); CG = np.column_stack([C0, Z[:, P].astype(float)])
    for _, o in todo("atlas").iterrows():
        for analysis, C, cols, skip in (("main", C0, list(range(P + 1)), 0.0), ("gc", CG, list(range(P)), 0.0), ("excl2y", C0, sens_cols, 2.0)):
            r = run(Z, genes, d, evs[o["outcome"]], o, cols, C, analysis, skip)
            res.append(r)
            print(f"  {o['abbr']:<14} {analysis:<9} events {int(r['events'].max()):>5}  FDR hits {int((r['q'] < .05).sum()):>4}"
                  f"  not converged {int((~r['converged']).sum())}  {time.time() - t00:.0f}s", flush=True)
        pd.concat(res, ignore_index=True).to_csv(f"{OUT}/atlas_long_partial.csv.gz", index=False)

    # ---- application set ---------------------------------------------------------------------------
    ia = np.where(fr["application"] == 1)[0]; da = fr.iloc[ia].reset_index(drop=True); eva = ev.iloc[ia].reset_index(drop=True)
    assert (pd.read_csv(f"{D}/{PFX}prot_application_eid.csv")["eid"].to_numpy() == da["eid"].to_numpy()).all()
    Za = np.load(f"{D}/{PFX}prot_application.npy")
    Ca = base_covariates(da)
    for _, o in todo("application").iterrows():
        r = run(Za, genes, da, eva[o["outcome"]], o, list(range(P + 1)), Ca, "app_main")
        res.append(r)
        print(f"  {o['abbr']:<14} app_main  events {int(r['events'].max()):>5}  FDR hits {int((r['q'] < .05).sum()):>4}  {time.time() - t00:.0f}s", flush=True)
    del Za
    pd.concat(res, ignore_index=True).to_csv(f"{OUT}/atlas_long_partial.csv.gz", index=False)

    # ---- atlas set: lifestyle (needs 03_impute.R) ---------------------------------------------------
    mi_path = f"{D}/{PFX}lifestyle_mi.csv.gz"
    while not os.path.exists(mi_path):
        print("waiting for", mi_path, flush=True); time.sleep(60)
    time.sleep(5)
    mi = pd.read_csv(mi_path); mi = mi[mi["imp"] == 1].set_index("eid")
    CL = np.column_stack([C0, lifestyle_covariates(mi.loc[d["eid"]])])
    for _, o in todo("atlas").iterrows():
        r = run(Z, genes, d, evs[o["outcome"]], o, sens_cols, CL, "lifestyle")
        res.append(r)
        print(f"  {o['abbr']:<14} lifestyle events {int(r['events'].max()):>5}  FDR hits {int((r['q'] < .05).sum()):>4}  {time.time() - t00:.0f}s", flush=True)
    R = pd.concat(res, ignore_index=True)
    R[["analysis", "outcome", "gene", "beta", "se", "p", "q", "n", "events", "converged"]].to_csv(f"{OUT}/atlas_long.csv.gz", index=False)
    os.remove(f"{OUT}/atlas_long_partial.csv.gz")
    print(R.assign(hit=R["q"] < .05).groupby("analysis")["hit"].sum().to_string())
    print(f"done {time.time() - t00:.0f}s")
