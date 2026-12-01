"""Aim 2 (protocol v0.4, section 5.2.1, step 3), step 1a. Reported and genetic sex from the UKB main table.

Fields  31 (sex, reported), 22001 (genetic sex), 22019 (sex chromosome aneuploidy; reported only).
The main CSV escapes embedded quotes with a backslash; it must be read with escapechar="\\".

Output  data/derived/aim2v04b_sex_fields.csv   eid, sex_reported, sex_genetic, sex_aneuploidy (UKB codes: 0 female, 1 male)
Run from the project root:  python code/aim2/01a_extract_sex.py
"""
import csv, os, time
import pandas as pd

SRC = os.environ["UKB_MAIN_CSV"]   # UKB main dataset, CSV export with columns "<field>-<instance>.<array>"
D = "data/derived"
WANT = {"eid": "eid", "31-0.0": "sex_reported", "22001-0.0": "sex_genetic", "22019-0.0": "sex_aneuploidy"}

if __name__ == "__main__":
    t0 = time.time()
    with open(SRC, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh, escapechar="\\"))
    absent = [k for k in WANT if k not in header]
    assert not absent, absent
    parts = []
    for i, ch in enumerate(pd.read_csv(SRC, usecols=list(WANT), dtype=str, escapechar="\\", chunksize=2000)):
        parts.append(ch.rename(columns=WANT))
        if i % 50 == 0: print(f"  chunk {i}: {time.time() - t0:.0f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    assert pd.to_numeric(out["eid"], errors="coerce").notna().all(), "malformed eids"
    assert out["sex_reported"].isin(["0", "1"]).all(), out["sex_reported"].value_counts(dropna=False)
    out.to_csv(f"{D}/aim2v04b_sex_fields.csv", index=False)
    print(len(out), "rows;", out["sex_genetic"].value_counts(dropna=False).to_dict(), f"; {time.time() - t0:.0f}s")
