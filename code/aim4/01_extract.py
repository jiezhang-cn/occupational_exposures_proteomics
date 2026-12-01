"""Part 4 (protocol v0.4, section 7), step 1. Extract phenotype, covariate and NMR fields from the UKB main table.

One pass over the 30 GB table (read with escapechar="\\": embedded quotes are backslash-escaped), two outputs:

NMR       categories 220-222 for every participant with any NMR value, all instances, raw column names
          ("23400-0.0"), the input format ukbnmr::remove_technical_variation expects:
          biomarkers 23400-23648 and 20280-20281; processing 20282-20283, 23649-23660; biomarker QC flags 23700-23948.
          -> data/derived/aim4_nmr_raw.csv (uncompressed, 1.4 GB; only 02_nmr_qc.R reads it, can be deleted afterwards)
Others    rows = baseline Olink participants passing the Part 2 sample QC (rows of the kNN-imputed matrix):
          brain (instance 2): FreeSurfer Desikan white area / thickness / volume of 33 regions per hemisphere,
                  ASEG volumes of 8 subcortical structures per hemisphere, eTIV 26521, dMRI weighted-mean FA / MD of
                  27 tracts (25488-25541)
          heart (instance 2): 13 fields of Bai et al. 2020
          abdomen (instance 2): AMRA 22407-22409, 22435 and error indicators 23357-23364; Perspectum 40060-40063;
                  Liu et al. 21080-21083, 21090
          DXA (instance 2): 23278, 23258, 23275, 23245, 23262, 23204, 23208, 23299; QC flag 21139
          blood (instance 0): biochemistry 30600-30890 (30 assays) and dilution factor 30897; 13 blood counts
          cardiorespiratory (instance 0): spirometry 20255-20258; VO2max 30036-30038; arterial stiffness 21021, 4204
          visit: 53 (instances 0, 2), 54 (instance 2), height 50 (instance 0)
          medication and self-report (instance 0): 6153, 6177, 20003, 2443, 2453, 6150, 6152, 20001
          -> data/derived/aim4_pheno_raw.csv.gz
Run from the project root:  python code/aim4/01_extract.py
"""
import csv, os, re, time
import pandas as pd

SRC = os.environ["UKB_MAIN_CSV"]   # UKB main dataset, CSV export with columns "<field>-<instance>.<array>"
D = "data/derived"


def rng(a, b, step=1):
    return set(range(a, b + 1, step))


NMR = rng(23400, 23648) | {20280, 20281, 20282, 20283} | rng(23649, 23660) | rng(23700, 23948)
BRAIN = (rng(26558, 26565) | rng(26589, 26596) | {26521} | rng(26722, 26754) | rng(26823, 26855) | rng(26756, 26788)
         | rng(26857, 26889) | rng(26789, 26821) | rng(26890, 26922) | rng(25488, 25541))
HEART = {24100, 24103, 24105, 24181, 24157, 24106, 24109, 24110, 24113, 24114, 24118, 24120, 24123}
ABDO = {22407, 22408, 22409, 22435} | rng(23357, 23364) | rng(40060, 40063) | rng(21080, 21083) | {21090}
DXA = {23278, 23258, 23275, 23245, 23262, 23204, 23208, 23299, 21139}
I2 = BRAIN | HEART | ABDO | DXA | {53, 54}
BLOOD = rng(30600, 30890, 10) | {30897, 30000, 30120, 30130, 30140, 30150, 30160, 30010, 30250, 30020, 30040, 30070, 30080, 30100}
I0 = BLOOD | {20255, 20256, 20257, 20258, 30036, 30037, 30038, 21021, 4204, 53, 50, 6153, 6177, 20003, 2443, 2453, 6150, 6152, 20001}

if __name__ == "__main__":
    t0 = time.time()
    with open(SRC, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    nmr_cols, oth_cols = [], []
    for h in header:
        m = re.match(r"^(\d+)-(\d+)\.(\d+)$", h)
        if not m: continue
        f, i = int(m.group(1)), int(m.group(2))
        if f in NMR: nmr_cols.append(h)
        if (f in I2 and i == 2) or (f in I0 and i == 0): oth_cols.append(h)
    found = {int(h.split("-")[0]) for h in oth_cols}
    missing = sorted((I2 | I0) - found)
    print("NMR columns", len(nmr_cols), "| other columns", len(oth_cols), "| fields without a column:", missing, flush=True)
    assert not missing
    bio = [h for h in nmr_cols if 23400 <= int(h.split("-")[0]) <= 23648]
    rows = set(pd.read_csv(f"{D}/aim2v04b_proteins_imputed_rows.csv")["eid"].astype(str))
    nmr_path, oth_parts, n_nmr = f"{D}/aim4_nmr_raw.csv", [], 0
    with open(nmr_path, "w", newline="", encoding="utf-8") as out:
        for k, ch in enumerate(pd.read_csv(SRC, usecols=["eid"] + nmr_cols + oth_cols, dtype=str, escapechar="\\", chunksize=2000)):
            assert ch["eid"].str.fullmatch(r"\d+").all(), "malformed eid (column shift)"
            a = ch[["eid"] + nmr_cols]; a = a[a[bio].notna().any(axis=1)]
            a.to_csv(out, index=False, header=(k == 0)); n_nmr += len(a)
            oth_parts.append(ch.loc[ch["eid"].isin(rows), ["eid"] + oth_cols])
            if k % 50 == 0: print(f"  chunk {k}: {time.time() - t0:.0f}s", flush=True)
    oth = pd.concat(oth_parts, ignore_index=True)
    assert len(oth) == len(rows), (len(oth), len(rows))
    oth.to_csv(f"{D}/aim4_pheno_raw.csv.gz", index=False)
    print(f"NMR rows {n_nmr}; phenotype rows {len(oth)}; {time.time() - t0:.0f}s")
