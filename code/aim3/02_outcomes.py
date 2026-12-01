"""Part 3 (protocol v0.4, sections 6.2-6.3; revision of 2026-11-30), step 2. Outcomes, censoring dates, analysis sets.

Outcomes  the 42 common diseases of Ma et al. (2026, Supplementary Data 1; external/ma2026_suppl) plus all-cause
          death; the outcome catalogue of the 2026-11-28 run (data/derived/aim3_outcome_catalogue.csv, read from the
          same supplement) is reused unchanged. Non-cancer outcomes: earliest first-occurrence date over the
          outcome's 3-character codes. Cancers: earliest cancer-register date whose ICD-10 code starts with one of
          the outcome's codes (C39.9 matched as C399). First-occurrence placeholder dates (1900-01-01, 1901-01-01,
          1902-02-02, 1903-03-03, 1909-09-09, 2037-07-07) mean "before baseline / date unknown" -> prevalent.
Censoring earliest of death (40000), loss to follow-up (191) and the data cut-off of the outcome's source:
          hospital inpatient last record date by country of the assessment centre for first occurrences;
          cancer-register last date by country for cancers; death-register last date for death.
Sets      atlas        baseline Olink participants passing the Part 2 sample QC (5.2.1 steps 1 and 3), i.e. the
                       rows of the kNN-imputed protein matrix
          training     Part 2 main analysis set (5.2.3); follow-up from the questionnaire date T_q (field 22500)
          application  atlas members outside S2 = the Part 2 imputation reference set (5.2.2)
Output    data/derived/aim3v04b_frame.csv.gz, aim3v04b_events.csv.gz, aim3v04b_outcome_catalogue.csv
          results/aim3/tables/censoring_dates.csv
Inputs    data/derived/aim3_raw_outcomes.csv.gz (01_extract.py of the 2026-11-28 run; all UKB participants with
          any outcome record, so people missing from it have no event), baseline_olink_i0.csv.gz,
          ukb_baseline_core.csv, ukb_cat130_wide.csv, aim2v04b_proteins_imputed_rows.csv, aim2v04b_frame.csv.gz
Run from the project root:  python code/aim3/02_outcomes.py
"""
import os, sys
sys.path.insert(0, "code/aim3")
import numpy as np, pandas as pd
from common import D, PFX, A2

TAB = "results/aim3/tables"
PLACEHOLDER = {"1900-01-01", "1901-01-01", "1902-02-02", "1903-03-03", "1909-09-09", "2037-07-07"}
SCOT, WALES = {"11004", "11005"}, {"11003", "11022", "11023"}


def expand(spec):
    out = []
    for s in spec.split(","):
        s = s.strip().replace(".", "")
        if "-" in s:
            a, b = s.split("-"); L = a[0]
            out += [f"{L}{k:02d}" for k in range(int(a[1:3]), int(b[1:3]) + 1)]
        elif s:
            out.append(s)
    return out


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    cat = pd.read_csv(f"{D}/aim3_outcome_catalogue.csv")
    cat.to_csv(f"{D}/{PFX}outcome_catalogue.csv", index=False)

    # ---- people -----------------------------------------------------------------------------------
    info = pd.read_csv(f"{D}/{A2}proteins_imputed_rows.csv")
    b = pd.read_csv(f"{D}/baseline_olink_i0.csv.gz", low_memory=False, dtype={"centre": str})
    b = b[b["eid"].isin(info["eid"])]
    assert len(b) == len(info)
    a2 = pd.read_csv(f"{D}/{A2}frame.csv.gz", usecols=["eid", "main", "working_at_blood"])
    core = pd.read_csv(f"{D}/ukb_baseline_core.csv", usecols=["eid", "22032-0.0", "20277-0.0"], dtype=str)
    core = core.rename(columns={"22032-0.0": "ipaq", "20277-0.0": "job_code_base"})
    core["eid"] = core["eid"].astype(int); core["ipaq"] = pd.to_numeric(core["ipaq"], errors="coerce")
    tq = pd.read_csv(f"{D}/ukb_cat130_wide.csv", usecols=["eid", "22500-0.0"], dtype=str).rename(columns={"22500-0.0": "date_tq"})
    tq["eid"] = tq["eid"].astype(int)
    f = (b.merge(info[["eid", "ref"]], on="eid").merge(core, on="eid", how="left").merge(tq, on="eid", how="left")
          .merge(a2, on="eid", how="left"))
    assert f["age_blood"].notna().all() and f["sex"].notna().all() and f["date_i0"].notna().all()
    f["atlas"] = 1
    f["training"] = (f["main"] == 1).astype(int)
    f["application"] = (f["ref"] == 1).astype(int)
    assert ((f["application"] == 1) == (f["S2"] != 1)).all()
    f["country"] = np.where(f["centre"].isin(SCOT), "Scotland", np.where(f["centre"].isin(WALES), "Wales", "England"))
    for c in ["date_i0", "dob", "death_date", "lost_date", "date_tq"]:
        f[c] = pd.to_datetime(f[c], errors="coerce")
    assert f.loc[f["training"] == 1, "date_tq"].notna().all()

    # ---- events -----------------------------------------------------------------------------------
    raw = pd.read_csv(f"{D}/aim3_raw_outcomes.csv.gz", dtype=str)
    raw["eid"] = raw["eid"].astype(int)
    raw = raw[raw["eid"].isin(f["eid"])].set_index("eid").reindex(f["eid"])
    fo_cols = [c for c in raw.columns if c.startswith("fo_")]
    for c in fo_cols:
        v = raw[c].where(~raw[c].isin(PLACEHOLDER), "1900-01-01")
        raw[c] = pd.to_datetime(v, errors="coerce")
    ca_i = sorted({c.split("_", 2)[2] for c in raw.columns if c.startswith("ca_date_")})
    ca_d = np.column_stack([pd.to_datetime(raw[f"ca_date_{i}"], errors="coerce").to_numpy("datetime64[ns]") for i in ca_i])
    ca_c = np.column_stack([raw[f"ca_icd_{i}"].fillna("").to_numpy(str) for i in ca_i])
    ev = pd.DataFrame(index=f["eid"])
    for _, o in cat.iterrows():
        if o["source"] == "first occurrence":
            cols = [f"fo_{c}" for c in expand(o["codes"]) if f"fo_{c}" in raw.columns]
            absent = [c for c in expand(o["codes"]) if f"fo_{c}" not in raw.columns]
            assert set(absent) <= {"I75", "I76"}, (o["abbr"], absent)   # not ICD-10 categories (no field)
            ev[o["outcome"]] = raw[cols].min(axis=1).to_numpy()
        elif o["source"] == "cancer register":
            hit = np.zeros(ca_c.shape, bool)
            for p in expand(o["codes"]): hit |= np.char.startswith(ca_c, p)
            ev[o["outcome"]] = pd.DataFrame(np.where(hit, ca_d, np.datetime64("NaT"))).min(axis=1).to_numpy()
        else:
            ev[o["outcome"]] = f.set_index("eid")["death_date"].to_numpy()
    ev = ev.reset_index()

    # ---- censoring dates (whole cohort, by country) -----------------------------------------------
    full = pd.read_csv(f"{D}/aim3_raw_outcomes.csv.gz", usecols=["eid", "hes_last"] + [f"ca_date_{i}" for i in ca_i], dtype=str)
    full["eid"] = full["eid"].astype(int)
    cen = pd.read_csv(f"{D}/ukb_baseline_core.csv", usecols=["eid", "54-0.0", "40000-0.0"], dtype=str)
    cen["eid"] = cen["eid"].astype(int)
    full = full.merge(cen, on="eid", how="right")
    full["country"] = np.where(full["54-0.0"].isin(SCOT), "Scotland", np.where(full["54-0.0"].isin(WALES), "Wales", "England"))
    full["hes_last"] = pd.to_datetime(full["hes_last"], errors="coerce")
    full["ca_last"] = full[[f"ca_date_{i}" for i in ca_i]].apply(pd.to_datetime, errors="coerce").max(axis=1)
    full["death"] = pd.to_datetime(full["40000-0.0"], errors="coerce")
    rows = []
    for k, g in full.groupby("country"):
        h = g["hes_last"].dropna(); cmax = g["ca_last"].dropna()
        rows.append(dict(country=k, n=len(g), hes_end=h.max().date(), cancer_end=cmax.max().date()))
    death_end = full["death"].max()
    C = pd.DataFrame(rows); C["death_end"] = death_end.date()
    C.to_csv(f"{TAB}/censoring_dates.csv", index=False)
    print(C.to_string(index=False))
    he = dict(zip(C["country"], pd.to_datetime(C["hes_end"]))); ce = dict(zip(C["country"], pd.to_datetime(C["cancer_end"])))
    stop = pd.concat([f["death_date"], f["lost_date"]], axis=1).min(axis=1)
    f["cens_fo"] = pd.concat([f["country"].map(he), stop], axis=1).min(axis=1)
    f["cens_ca"] = pd.concat([f["country"].map(ce), stop], axis=1).min(axis=1)
    f["cens_death"] = pd.concat([pd.Series(death_end, index=f.index), f["lost_date"]], axis=1).min(axis=1)

    # ---- covariates -------------------------------------------------------------------------------
    f["ethnic4"] = np.where(f["ethnic"].isna(), np.nan, np.where(f["ethnic"].isin(["White", "Asian", "Black"]), f["ethnic"], "Other"))
    f["female"] = (f["sex"] == "Female").astype(int)
    f["blood_time"] = (f["date_i0"] - pd.Timestamp("2006-01-01")).dt.days / 365.25
    doy = f["date_i0"].dt.day_of_year
    f["season_sin"], f["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["fasting_h"] = f["fasting_time"].fillna(f["fasting_time"].median()).clip(upper=24)
    f["ppp_group"] = np.where(f["olink_consortium"] == 1, "consortium", np.where((f["olink_i2"] == 1) | (f["olink_i3"] == 1), "covid_imaging", "random"))
    f.loc[(f["smoking"] == 0) & f["pack_years"].isna(), "pack_years"] = 0.0
    keep = ["eid", "sex", "female", "dob", "date_i0", "date_tq", "age_blood", "centre", "country", "ethnic4", "edu_rank", "blood_time",
            "season_sin", "season_cos", "fasting_h", "ppp_group", "olink_plate", "smoking", "pack_years", "alcohol_freq", "bmi", "ipaq",
            "townsend", "hh_income", "emp_paid", "job_code_base", "job_hours_base", "job_walkstand", "job_heavy", "job_shift", "job_night",
            "noisy_work_base", "working_at_blood", "death_date", "lost_date", "cens_fo", "cens_ca", "cens_death", "atlas", "training",
            "application", "S2"]
    out = f[keep].sort_values("eid").reset_index(drop=True)
    out.to_csv(f"{D}/{PFX}frame.csv.gz", index=False)
    ev = ev.set_index("eid").reindex(out["eid"]).reset_index()
    ev.to_csv(f"{D}/{PFX}events.csv.gz", index=False)
    for s in ("atlas", "training", "application"):
        g = out[out[s] == 1]
        print(s, len(g), g.groupby("sex").size().to_dict())
    print("S2 in atlas but not training:", int(((out["S2"] == 1) & (out["training"] == 0)).sum()))
