"""Shared helpers for Part 3 (protocol v0.4, section 6; revision of 2026-11-30). Imported, not run.

Sexes pooled (Cox strata = assessment centre x sex), exposures D1-D5 of the 2026-11-29 Part 1, proteins from the Part 2 kNN-imputed matrix (2,916),
file prefix aim3v04b_.
"""
import numpy as np, pandas as pd
from cox import dummies

D = "data/derived"
PFX = "aim3v04b_"
A2 = "aim2v04b_"
RES = "results/aim3"
SEED = 20261130
MIN_EVENTS = 100
DIMS = ["D1", "D2", "D3", "D4", "D5"]
DIM_LABEL = {"D1": "Physical environment", "D2": "Chemical agents", "D3": "Shift work",
             "D4": "Occupational status", "D5": "Physical load"}
CATEGORIES = ["Cancer", "Cardiometabolic", "Digestive", "Immune", "Musculoskeletal", "Ophthalmic",
              "Psychiatric_neurologic", "Respiratory", "Urinary", "Death"]
CAT_LABEL = {"Cancer": "Cancer", "Cardiometabolic": "Cardiometabolic", "Digestive": "Digestive", "Immune": "Immune",
             "Musculoskeletal": "Musculoskeletal", "Ophthalmic": "Ophthalmic", "Psychiatric_neurologic": "Neuropsychiatric",
             "Respiratory": "Respiratory", "Urinary": "Renal and urinary", "Death": "Death"}
LIFE_NUM = ["pack_years", "bmi", "townsend"]
LIFE_CAT = ["smoking", "alcohol_freq", "ipaq", "hh_income"]
SRC_CENS = {"first occurrence": "cens_fo", "cancer register": "cens_ca", "death register": "cens_death"}


def load_frame():
    fr = pd.read_csv(f"{D}/{PFX}frame.csv.gz", low_memory=False, dtype={"centre": str})
    for c in ["dob", "date_i0", "date_tq", "death_date", "lost_date", "cens_fo", "cens_ca", "cens_death"]:
        fr[c] = pd.to_datetime(fr[c])
    ev = pd.read_csv(f"{D}/{PFX}events.csv.gz")
    assert (ev["eid"].to_numpy() == fr["eid"].to_numpy()).all()
    for c in ev.columns[1:]: ev[c] = pd.to_datetime(ev[c])
    cat = pd.read_csv(f"{D}/{PFX}outcome_catalogue.csv")
    return fr, ev, cat


def follow_up(d, evd, start_col, cens_col, skip_years=0.0):
    """Survival data for one outcome on frame rows d (aligned event dates evd).
    Returns entry age, exit age, event (0/1) and the eligibility mask (no prevalent case, positive follow-up).
    skip_years > 0 drops people whose event falls within that many years of the start (sensitivity)."""
    start = d[start_col]; cens = d[cens_col]
    prevalent = evd.notna() & (evd <= start)
    event = evd.notna() & (evd > start) & (evd <= cens)
    exit_d = pd.Series(np.where(event, evd, cens), index=d.index).astype("datetime64[ns]")
    entry = (start - d["dob"]).dt.days.to_numpy() / 365.25
    exit_ = (exit_d - d["dob"]).dt.days.to_numpy() / 365.25
    ok = (~prevalent).to_numpy() & (exit_ > entry + 1e-6)
    if skip_years > 0:
        early = event & ((evd - start).dt.days / 365.25 <= skip_years)
        ok &= ~early.to_numpy()
    return entry, np.maximum(exit_, entry + 1e-6), event.to_numpy().astype(int), ok


def strata(d):
    """Cox strata: assessment centre x sex (6.1). Single-sex outcomes reduce to centre automatically."""
    return (d["centre"].astype(str) + "_" + d["sex"].astype(str)).to_numpy()


def prune_cols(C, event):
    """Drop indicator columns whose level (or complement) has no events in the analysis sample: their Cox
    coefficient is infinite (monotone likelihood). Dropping merges the level into the reference category."""
    keep = []
    for j in range(C.shape[1]):
        v = C[:, j]; u = np.unique(v)
        if len(u) <= 2:
            hi = v > v.mean()
            if event[hi].sum() == 0 or event[~hi].sum() == 0 or hi.sum() < 2: continue
        keep.append(j)
    return C[:, keep]


def base_covariates(d):
    """Ethnic group and highest qualification, missing as its own category (6.2)."""
    C = np.column_stack([dummies(d["ethnic4"]), dummies(d["edu_rank"])])
    return C - C.mean(0)


def lifestyle_covariates(mi_rows):
    z = lambda v: (v - v.mean()) / v.std()
    C = np.column_stack([z(mi_rows[c].to_numpy(float)) for c in LIFE_NUM] + [dummies(mi_rows[c].astype(int)) for c in LIFE_CAT])
    return C - C.mean(0)


def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); f = np.isfinite(p)
    if f.sum() == 0: return q
    pv = p[f]; o = np.argsort(pv); m = len(pv)
    r = pv[o] * m / np.arange(1, m + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(r, 1.0); q[f] = out
    return q


def part2_m1(version="main"):
    """Part 2 M1 (continuous) results for D1-D5 over all 2,916 proteins: long table exposure, gene, beta, se, z, p, q.
    version "main": results/aim2/pwas/pwas_long.csv.gz; "gc": M1 + general component (Part 2 sensitivity 5.8,
    or this part's recomputation with the same engine when Part 2 has not written it; see 05b_overlap.py)."""
    if version == "main":
        pw = pd.read_csv("results/aim2/pwas/pwas_long.csv.gz")
        pw = pw[(pw["model"] == "M1") & (pw["coding"] == "continuous") & pw["exposure"].isin(DIMS)]
    else:
        pw = pd.read_csv(f"{D}/{PFX}part2_m1_gc.csv.gz")
    return pw[["exposure", "gene", "beta", "se", "z", "p", "q"]].reset_index(drop=True)
