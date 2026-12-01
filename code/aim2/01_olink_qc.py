"""Aim 2 (protocol v0.4, section 5.2.1), step 1. Sample and protein QC in all baseline Olink participants.

Done once, before and without any occupational data, following Oh et al. (2025), in this order:
  0  (added) remove the 31 samples whose participant is absent from the current phenotype release
     (no reported sex or covariates; most likely withdrawn)
  1  remove samples with > 1,000 of the 2,923 assays missing
  2  among the remaining samples, remove proteins with > 10% missing
  3  remove samples whose reported sex (field 31) differs from genetic sex (field 22001); samples without
     genetic sex cannot be checked and are kept (counted)
Panel  UKB Resource 1013 (external/olink_assay/olink_assay.dat): eight Explore 3072 sub-panels collapsed to the
       four panel families (for display only).
Reference set (imputation, modules; 5.2.2, 5.7.5) = QC-passing samples outside S2.

Output  data/derived/aim2v04b_olink_sample_qc.csv   eid, n_missing, step1_ok, sex fields, sex_discordant, qc_pass, S2, ref
        data/derived/aim2v04b_protein_qc.csv        protein_id, gene, UniProt, Panel, panel4, miss_step1, keep
        results/aim2/tables/olink_qc.csv            counts, all Olink participants and S2
Run from the project root:  python code/aim2/01_olink_qc.py   (after 01a_extract_sex.py)
"""
import os
import numpy as np
import pandas as pd

D, TAB = "data/derived", "results/aim2/tables"
MAX_MISS_SAMPLE, MAX_MISS_PROTEIN = 1000, 0.10

if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    M = np.load(f"{D}/olink_i0_npx.npy", mmap_mode="r")
    eids = pd.read_csv(f"{D}/olink_i0_eids.csv")["eid"].to_numpy()
    assert M.shape == (len(eids), 2923)
    obs = np.zeros(M.shape, bool)
    for a in range(0, len(eids), 5000):
        obs[a:a + 5000] = np.isfinite(np.asarray(M[a:a + 5000]))
    nmiss = (~obs).sum(1)
    sx = pd.read_csv(f"{D}/aim2v04b_sex_fields.csv", dtype={"sex_genetic": "Int64", "sex_reported": "Int64", "sex_aneuploidy": "Int64"})
    inrel = np.isin(eids, sx["eid"].to_numpy())
    s1 = (nmiss <= MAX_MISS_SAMPLE) & inrel
    pmiss = (~obs[s1]).mean(0)
    keep = pmiss <= MAX_MISS_PROTEIN

    prot = pd.read_csv(f"{D}/olink_proteins.csv")
    assay = pd.read_csv("external/olink_assay/olink_assay.dat", sep="\t")
    prot = prot.merge(assay.assign(key=assay["Assay"].str.upper())[["key", "UniProt", "Panel"]],
                      left_on=prot["gene"].str.upper(), right_on="key", how="left").drop(columns=["key", "key_0"], errors="ignore")
    assert len(prot) == 2923 and prot["Panel"].notna().all()
    prot["panel4"] = prot["Panel"].str.replace(" II", "", regex=False)
    prot["miss_step1"] = pmiss.round(5)
    prot["keep"] = keep.astype(int)
    prot.to_csv(f"{D}/aim2v04b_protein_qc.csv", index=False)

    s2 = set(pd.read_csv(f"{D}/aim1v04b_dimensions.csv.gz", usecols=["eid", "S2"]).query("S2 == 1")["eid"])
    assert len(s2) == 12500
    q = pd.DataFrame({"eid": eids, "n_missing": nmiss, "in_release": inrel.astype(int), "step1_ok": s1.astype(int)})
    q = q.merge(sx, on="eid", how="left")
    assert q.loc[q["in_release"] == 1, "sex_reported"].notna().all()
    q["genetic_sex_missing"] = q["sex_genetic"].isna().astype(int)
    q["sex_discordant"] = (q["sex_genetic"].notna() & (q["sex_genetic"] != q["sex_reported"])).astype(int)
    q["qc_pass"] = ((q["step1_ok"] == 1) & (q["sex_discordant"] == 0)).astype(int)
    q["S2"] = q["eid"].isin(s2).astype(int)
    assert q["S2"].sum() == 12500
    q["ref"] = ((q["qc_pass"] == 1) & (q["S2"] == 0)).astype(int)
    q["n_missing_kept"] = (~obs[:, keep]).sum(1)
    q.to_csv(f"{D}/aim2v04b_olink_sample_qc.csv", index=False)

    def cnt(m):
        return [int(m.sum()), int((m & (q["S2"] == 1).to_numpy()).sum())]
    s2m = (q["S2"] == 1).to_numpy()
    disc = (q["sex_discordant"] == 1).to_numpy(); gmis = (q["genetic_sex_missing"] == 1).to_numpy()
    ok = (q["qc_pass"] == 1).to_numpy()
    after = obs[ok][:, keep]
    rows = [("Baseline Olink samples (instance 0)", *cnt(np.ones(len(q), bool))),
            ("Excluded, step 0: participant not in the current phenotype release", *cnt(~inrel)),
            (f"Excluded, step 1: > {MAX_MISS_SAMPLE:,} of 2,923 assays missing", *cnt(inrel & ~s1)),
            ("Remaining after step 1", *cnt(s1)),
            (f"Excluded, step 2: proteins with > {100 * MAX_MISS_PROTEIN:.0f}% missing (after step 1)", int((~keep).sum()), ""),
            ("  excluded proteins", ", ".join(prot.loc[~keep, "gene"]), ""),
            ("Proteins kept", int(keep.sum()), ""),
            ("Excluded, step 3: reported sex differs from genetic sex (after step 1)", *cnt(s1 & disc)),
            ("  reported sex differs from genetic sex (all samples)", *cnt(disc)),
            ("  genetic sex missing, kept (after step 1)", *cnt(s1 & gmis)),
            ("Samples passing QC", *cnt(ok)),
            ("  reference set (passing QC, outside S2)", int((ok & ~s2m).sum()), ""),
            ("Missing values after QC, % of all cells", round(100 * (1 - after.mean()), 2), round(100 * (1 - obs[ok & s2m][:, keep].mean()), 2)),
            ("Missing per protein after QC, median %", round(100 * float(np.median(1 - after.mean(0))), 2), ""),
            ("Missing per protein after QC, max %", round(100 * float((1 - after.mean(0)).max()), 2), ""),
            ("Samples passing QC with no missing protein", int(after.all(1).sum()), int(obs[ok & s2m][:, keep].all(1).sum())),
            ("Samples excluded at step 1: median assays missing", int(np.median(nmiss[inrel & ~s1])), int(np.median(nmiss[inrel & ~s1 & s2m])))]
    T = pd.DataFrame(rows, columns=["item", "all_olink", "S2"])
    T.to_csv(f"{TAB}/olink_qc.csv", index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 120)
    print(T.to_string(index=False))
    print("aneuploidy flag (22019) among QC-passing samples:", int(q.loc[ok, "sex_aneuploidy"].notna().sum()))
