"""Part 3 (protocol v0.4, section 6.3), step 1. Extract outcome fields from the UKB main table.

Fields
  First occurrences (category 1712), "Date <ICD-10> first reported", for every 3-character code used by the
          31 non-cancer outcomes of Ma et al. (2026) (field ids looked up in the RAP data dictionary).
  Cancer register: 40005 (date) and 40006 (ICD-10), all instances.
  Hospital inpatient: 41280 (dates of ICD-10 diagnoses), used only for the last record date (censoring).
Death (40000) and loss to follow-up (191) come from data/derived/baseline_v1.rds (Aim 1 extract).

The main CSV escapes embedded quotes with a backslash; it must be read with escapechar="\\".

Output  data/derived/aim3_raw_outcomes.csv.gz   eid, fo_<code>, ca_date_<i>, ca_icd_<i>, hes_last
        data/derived/aim3_fo_fields.csv          code, field
Run from the project root:  python code/aim3/01_extract.py
"""
import csv, os, re, time
import numpy as np, pandas as pd

SRC = os.environ["UKB_MAIN_CSV"]            # UKB main dataset, CSV export with columns "<field>-<instance>.<array>"
DICT = os.environ["UKB_DATA_DICTIONARY"]    # RAP data dictionary (*.dataset.data_dictionary.csv)
D = "data/derived"


def expand(spec):
    """'I20-I25' -> I20..I25; 'C39.9' kept (4-character, cancer register only)."""
    out = []
    for s in spec.split(","):
        s = s.strip()
        if "-" in s:
            a, b = s.split("-"); L = a[0]
            out += [f"{L}{k:02d}" for k in range(int(a[1:3]), int(b[1:3]) + 1)]
        else:
            out.append(s)
    return out


NONCANCER = ["E78", "G45,I21-I25,I63,I64", "I48", "I10", "I20-I25", "E10-E14", "I70-I79", "I50", "I80-I82", "I71",
             "I63,I65,I66", "I60-I62", "K21", "B15-B19,E83,E88,I85,K70,K72-K76", "K51", "M05,M06", "M32", "K50", "D51",
             "G35", "M80-M82", "H25,H26", "H40", "F32", "G20-G22", "F00-F03,G30,G31", "J45,J46", "J30", "J40-J44,J47",
             "N00-N08,N10-N19,N25-N29", "M10"]

if __name__ == "__main__":
    t0 = time.time()
    codes = sorted({c for s in NONCANCER for c in expand(s)})
    fo = {}
    pat = re.compile(r'^participant,p(\d+),date,.*,"?Date ([A-Z]\d\d) first reported')
    with open(DICT, encoding="utf-8") as fh:
        for line in fh:
            m = pat.match(line)
            if m and m.group(2) in codes: fo[m.group(2)] = m.group(1)
    missing = [c for c in codes if c not in fo]
    print(len(codes), "codes;", len(fo), "first-occurrence fields; without a field:", missing)
    pd.DataFrame({"code": list(fo), "field": list(fo.values())}).to_csv(f"{D}/aim3_fo_fields.csv", index=False)

    with open(SRC, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    want = {"eid": "eid"}
    for c, f in fo.items(): want[f"{f}-0.0"] = f"fo_{c}"
    for h in header:
        m = re.match(r"^(40005|40006|41280)-(\d+)\.(\d+)$", h)
        if m: want[h] = {"40005": "ca_date_", "40006": "ca_icd_", "41280": "hes_"}[m.group(1)] + f"{m.group(2)}_{m.group(3)}"
    absent = [k for k in want if k not in header]
    assert not absent, absent[:10]
    print("columns to read:", len(want))
    parts = []
    for i, ch in enumerate(pd.read_csv(SRC, usecols=list(want), dtype=str, escapechar="\\", chunksize=2000)):
        ch = ch.rename(columns=want)
        hes = [c for c in ch.columns if c.startswith("hes_")]
        hd = ch[hes].apply(pd.to_datetime, errors="coerce")
        ch["hes_last"] = hd.max(axis=1).dt.strftime("%Y-%m-%d")
        ch = ch.drop(columns=hes)
        ca = [c for c in ch.columns if c.startswith("ca_")]
        keep = ch[[c for c in ch.columns if c.startswith("fo_")] + ca].notna().any(axis=1) | ch["hes_last"].notna()
        parts.append(ch[keep])
        if i % 50 == 0: print(f"  chunk {i}: {time.time() - t0:.0f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    bad = pd.to_numeric(out["eid"], errors="coerce").isna().sum()
    assert bad == 0, f"{bad} malformed eids"
    out.to_csv(f"{D}/aim3_raw_outcomes.csv.gz", index=False)
    print("rows with any outcome field:", len(out), f"; {time.time() - t0:.0f}s")
