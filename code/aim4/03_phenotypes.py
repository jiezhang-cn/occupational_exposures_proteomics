"""Part 4 (protocol v0.4, sections 7.2-7.3), step 3. Phenotypes, their QC and transformation, covariates, analysis flags.

Sample   application set of Part 3 (6.2): atlas members outside S2 (data/derived/aim3v04b_frame.csv.gz, application == 1).
Layers   (7.2.1) brain 268, heart 13, abdomen 11, body composition and bone 5, NMR metabolome 158, biochemistry 28,
         blood counts 13, cardiorespiratory function and arterial stiffness 5 = 501 phenotypes.
QC       (7.2.2) AMRA: a value is set missing when its error indicator is recorded (VAT 23357, ASAT 23358; thigh
         muscle volume and muscle fat infiltration: any of the four thigh indicators 23359-23362). DXA: QC flag 21139
         (any recorded value other than the "no problem" code, see the log). NMR: ukbnmr (02_nmr_qc.R). Spirometry:
         z-scores only exist for blows that 20255 grades as usable. Arterial stiffness: reading set missing when the
         notch is absent (4204 = 1). Derived phenotypes need all their parts (kidney volume = left + right;
         appendicular lean mass = arms + legs; android / gynoid fat ratio); femoral neck BMD = mean of the two sides,
         or the one available.
Transform rank-based inverse normal transform in the application set (people with the value), both sexes together;
         testosterone within sex.
Covariates (7.4) age at the measurement (scan age for imaging, age at blood draw otherwise), sex, ethnic group,
         highest qualification, baseline assessment centre; imaging: blood-to-scan interval, imaging centre, eTIV
         (26521, cortical and subcortical morphometry), baseline height (50; heart, abdomen, DXA), liver acquisition
         protocol (40063; liver PDFF, iron, cT1); blood: fasting time, time of day of the draw, season; biochemistry
         also the dilution factor 30897; cardiorespiratory: height, spirometry QC grade (20255), VO2max model (30037)
         and heart-rate source (30036). Categorical missing values are their own level; continuous technical
         covariates get the median plus a missing indicator (7.3).
Flags    (7.7) major chronic disease before the measurement date (self-report at baseline: 2443, 6150 = 1/2/3, 6152 = 6,
         cancer 2453 / 20001 other than non-melanoma skin cancer; first occurrences I20-I23, I60-I64, E10-E14,
         J41-J43; cancer register C00-C97 except C44), for baseline and for imaging dates; lipid-lowering medication
         (6153 / 6177 = 1); systemic beta blockers (20003; ophthalmic preparations not counted, list written out).
Output   data/derived/aim4_pheno_int.csv.gz (eid + transformed phenotypes), aim4_pheno_qc.csv.gz (QC'd raw values),
         aim4_covariates.csv.gz; results/aim4/tables/phenotype_dictionary.csv, layer_counts.csv, qc_counts.csv,
         beta_blocker_codes.csv
Run from the project root:  python code/aim4/03_phenotypes.py
"""
import os, re, sys, glob
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import int_transform

D, TAB = "data/derived", "results/aim4/tables"
DICT = os.environ["UKB_DATA_DICTIONARY"]   # RAP data dictionary (*.dataset.data_dictionary.csv)
CODINGS = os.environ["UKB_CODINGS"]        # RAP codings table (*.codings.csv)
PLACEHOLDER = {"1900-01-01", "1901-01-01", "1902-02-02", "1903-03-03", "1909-09-09", "2037-07-07"}
LAYERS = ["Brain", "Heart", "Abdomen", "Body composition and bone", "NMR metabolome", "Biochemistry", "Blood counts",
          "Cardiorespiratory and arterial stiffness"]
NMR_LIPID_GROUPS = {"Cholesterol", "Cholesteryl esters", "Free cholesterol", "Lipoprotein particle concentrations",
                    "Lipoprotein particle sizes", "Lipoprotein subclasses", "Other lipids", "Phospholipids", "Total lipids",
                    "Triglycerides", "Apolipoproteins", "Fatty acids"}
BIOCHEM_LIPID = {30630, 30640, 30690, 30760, 30780, 30790, 30870}
BB_PATTERN = (r"olol|alol|ilol|tenoretic|tenormin|tenif|beta-adalat|co-tenidone|kalten|inderal|betaloc|lopresor|cardicor|emcor|"
              r"monocor|nebilet|sectral|trandate|trasicor|visken|corgard|betim|bedranol|beta-prograne|syprol|eucardic|totaretic|"
              r"viskaldix|inderetic|inderex|tolerzide|lopresoretic|co-betaloc|moducren|prestim|secadrex|spiroprop|trasidrex|"
              r"betadur|beta-cardone|sotacor|celectol|slow-pren|metoros|totamol|kerlone|atenix|corgaretic|antipressan|vasaten|"
              r"propanix|probeta|tenben|soloc|angilol|apsolol|berkolol|sloprolol|tilolec|beta-blocker")
# not beta blockers, or ophthalmic beta blockers (generic timolol, betaxolol, carteolol, levobunolol and metipranolol are
# eye preparations in UK practice; oral betaxolol and timolol appear under the brand names Kerlone and Betim)
BB_EXCLUDE = {"1140868618": "stanozolol", "1140884298": "ethambutol", "1140875808": "metipranolol (eye)",
              "1140875840": "timolol eye drops", "1140877994": "metipranolol eye drops", "1140879758": "betaxolol (eye)",
              "1140879822": "carteolol (eye)", "1140879826": "levobunolol (eye)", "1140879866": "timolol (eye)",
              "1141169516": "dorzolamide+timolol (eye)", "1141184722": "latanoprost+timolol (eye)"}

HEART = [(24100, "LV end-diastolic volume", "mL"), (24103, "LV ejection fraction", "%"), (24105, "LV myocardial mass", "g"),
         (24181, "LV global longitudinal strain", "%"), (24157, "LV global circumferential strain", "%"),
         (24106, "RV end-diastolic volume", "mL"), (24109, "RV ejection fraction", "%"), (24110, "LA maximum volume", "mL"),
         (24113, "LA ejection fraction", "%"), (24114, "RA maximum volume", "mL"), (24118, "Ascending aorta maximum area", "mm2"),
         (24120, "Ascending aorta distensibility", "10^-3/mmHg"), (24123, "Descending aorta distensibility", "10^-3/mmHg")]
BLOODCOUNT = [(30000, "White blood cell count"), (30120, "Lymphocyte count"), (30130, "Monocyte count"), (30140, "Neutrophil count"),
              (30150, "Eosinophil count"), (30160, "Basophil count"), (30010, "Red blood cell count"), (30250, "Reticulocyte count"),
              (30020, "Haemoglobin"), (30040, "Mean corpuscular volume"), (30070, "Red cell distribution width"),
              (30080, "Platelet count"), (30100, "Mean platelet volume")]
BIOCHEM = {30600: "Albumin", 30610: "Alkaline phosphatase", 30620: "Alanine aminotransferase", 30630: "Apolipoprotein A",
           30640: "Apolipoprotein B", 30650: "Aspartate aminotransferase", 30660: "Direct bilirubin", 30670: "Urea", 30680: "Calcium",
           30690: "Total cholesterol", 30700: "Creatinine", 30710: "C-reactive protein", 30720: "Cystatin C",
           30730: "Gamma-glutamyltransferase", 30740: "Glucose", 30750: "HbA1c", 30760: "HDL cholesterol", 30770: "IGF-1",
           30780: "LDL cholesterol (direct)", 30790: "Lipoprotein(a)", 30810: "Phosphate", 30830: "SHBG", 30840: "Total bilirubin",
           30850: "Testosterone", 30860: "Total protein", 30870: "Triglycerides", 30880: "Urate", 30890: "Vitamin D"}


def num(s): return pd.to_numeric(s, errors="coerce")


def sentence(s):
    """'Cholesteryl Esters in Very Large HDL' -> 'Cholesteryl esters in very large HDL' (acronyms kept)."""
    w = str(s).split(" ")
    return " ".join(t if re.search(r"[A-Z]{2,}", t) or i == 0 else t.lower() for i, t in enumerate(w))   # 'Non-HDL' kept


def years(a, b): return (a - b).dt.days / 365.25


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    fr = pd.read_csv(f"{D}/aim3v04b_frame.csv.gz", low_memory=False, dtype={"centre": str})
    app = fr[fr["application"] == 1].sort_values("eid").reset_index(drop=True)
    for c in ("dob", "date_i0"): app[c] = pd.to_datetime(app[c])
    n = len(app); print("application set", n, app["sex"].value_counts().to_dict())
    raw = pd.read_csv(f"{D}/aim4_pheno_raw.csv.gz", dtype=str).astype({"eid": int}).set_index("eid").reindex(app["eid"])
    assert raw.index.notna().all()
    R = lambda f, i: np.array(num(raw[f"{f}-{i}.0"]), dtype=float)        # writable copy (pandas copy-on-write)
    dct = pd.read_csv(DICT, dtype=str, usecols=["name", "title"])
    dct = dct[dct["name"].str.match(r"^p\d+_i2$")]
    title = dict(zip(dct["name"].str.extract(r"^p(\d+)")[0].astype(int), dct["title"].str.replace(r" \| Instance 2$", "", regex=True)))

    P, rows, qc = {}, [], []
    gg = pd.read_csv("external/ggseg_dk/dk_polygons.csv", usecols=["label", "region"]).dropna().drop_duplicates("label")
    READ = {l[3:]: r[0].upper() + r[1:] for l, r in zip(gg["label"], gg["region"])}           # 'superiortemporal' -> 'Superior temporal'
    SUBREAD = {"Thalamus": "Thalamus", "Caudate": "Caudate", "Putamen": "Putamen", "Pallidum": "Pallidum", "Hippocampus": "Hippocampus",
               "Amygdala": "Amygdala", "Accumbens": "Nucleus accumbens", "VentralDC": "Ventral diencephalon"}

    def add(key, v, layer, group, label, fields, pipeline, unit, covset, instance, extra=None):
        P[key] = np.asarray(v, float)
        rows.append(dict(key=key, layer=layer, group=group, label=label, fields=fields, pipeline=pipeline, unit=unit,
                         covset=covset, instance=instance, **(extra or {})))

    # ---- brain (instance 2) --------------------------------------------------------------------------------
    for meas, (lo_l, lo_r), unit in (("Thickness", (26756, 26857), "mm"), ("Area", (26722, 26823), "mm2"), ("Volume", (26789, 26890), "mm3")):
        for side, lo in (("left", lo_l), ("right", lo_r)):
            for f in range(lo, lo + 33):
                m = re.match(r"^(?:Mean thickness|Area|Volume) of (\w+) \((left|right) hemisphere\)$", title[f]); assert m and m.group(2) == side, title[f]
                reg = m.group(1); hemi = "lh" if side == "left" else "rh"
                add(f"ctx_{meas.lower()}_{hemi}_{reg}", R(f, 2), "Brain", f"Cortical {meas.lower()}", f"{READ[reg]} ({side})", str(f),
                    "FreeSurfer Desikan (white)", unit, "brain_morph", 2, dict(region=reg, hemi=hemi, measure=meas))
    for side, lo in (("left", 26558), ("right", 26589)):
        for f in range(lo, lo + 8):
            m = re.match(r"^Volume of ([\w-]+) \((left|right) hemisphere\)$", title[f]); assert m and m.group(2) == side
            reg = m.group(1).replace("-Proper", "").replace("-area", "")
            add(f"sub_{reg.lower()}_{side[0]}", R(f, 2), "Brain", "Subcortical volume", f"{SUBREAD[reg]} ({side})", str(f), "FreeSurfer ASEG",
                "mm3", "brain_morph", 2, dict(region=reg, hemi=side, measure="Volume"))
    for meas, lo in (("FA", 25488), ("MD", 25515)):
        for f in range(lo, lo + 27):
            m = re.match(rf"^Weighted-mean {meas} in tract (.+?)(?: \((left|right)\))?$", title[f]); assert m, title[f]
            tr, side = m.group(1), m.group(2) or ""
            add(f"dti_{meas.lower()}_{re.sub(r'[^a-z]+', '_', tr)}{'_' + side[0] if side else ''}", R(f, 2), "Brain", f"White matter {meas}",
                f"{tr[0].upper() + tr[1:]}{' (' + side + ')' if side else ''}", str(f), "dMRI weighted means (probabilistic tractography, AutoPtx)", "AU",
                "brain_dti", 2, dict(region=tr, hemi=side, measure=meas))
    # ---- heart ------------------------------------------------------------------------------------------------
    for f, lab, u in HEART:
        add(f"heart_{f}", R(f, 2), "Heart", "Heart", lab, str(f), "Bai et al. 2020", u, "imaging_height", 2)
    # ---- abdomen ----------------------------------------------------------------------------------------------
    err = lambda fs: np.column_stack([np.isfinite(R(f, 2)) for f in fs]).any(1)
    for f, lab, u, ef in ((22407, "Visceral adipose tissue", "L", [23357]), (22408, "Abdominal subcutaneous adipose tissue", "L", [23358]),
                          (22409, "Thigh fat-free muscle volume", "L", [23359, 23360, 23361, 23362]),
                          (22435, "Muscle fat infiltration", "%", [23359, 23360, 23361, 23362])):
        v = R(f, 2); e = err(ef) & np.isfinite(v); qc.append(dict(phenotype=lab, rule=f"AMRA error indicator {ef}", n_before=int(np.isfinite(v).sum()), n_set_missing=int(e.sum())))
        v[e] = np.nan; add(f"abd_{f}", v, "Abdomen", "AMRA", lab, str(f), "AMRA (West et al. 2016)", u, "imaging_height", 2)
    for f, lab, u in ((40061, "Liver PDFF", "%"), (40060, "Liver iron", "mg/g"), (40062, "Liver cT1", "ms")):
        add(f"abd_{f}", R(f, 2), "Abdomen", "Perspectum", lab, str(f), "Perspectum (Wilman et al. 2017)", u, "liver", 2)
    for f, lab in ((21090, "Pancreas PDFF"), (21080, "Liver volume"), (21083, "Spleen volume")):
        add(f"abd_{f}", R(f, 2), "Abdomen", "Liu et al.", lab, str(f), "Liu et al. 2021", "%" if f == 21090 else "L", "imaging_height", 2)
    add("abd_kidney", R(21081, 2) + R(21082, 2), "Abdomen", "Liu et al.", "Kidney volume (left + right)", "21081+21082", "Liu et al. 2021", "L", "imaging_height", 2)
    # ---- DXA --------------------------------------------------------------------------------------------------
    dq = R(21139, 2); vals = pd.Series(dq[np.isfinite(dq)]).value_counts().sort_index()
    print("DXA QC flag 21139 values:", vals.to_dict())
    dxa_bad = np.isfinite(dq)                      # the flag is recorded (value 1) only for flagged scans; empty otherwise
    def dxa(v, lab):
        v = np.asarray(v, float).copy(); e = dxa_bad & np.isfinite(v)
        qc.append(dict(phenotype=lab, rule="DXA QC flag 21139 recorded", n_before=int(np.isfinite(v).sum()), n_set_missing=int(e.sum()))); v[e] = np.nan; return v
    fnr, fnl = R(23208, 2), R(23299, 2)
    fn = np.where(np.isfinite(fnr) & np.isfinite(fnl), (fnr + fnl) / 2, np.where(np.isfinite(fnr), fnr, fnl))
    gy = R(23262, 2); ratio = np.where(gy > 0, R(23245, 2) / gy, np.nan)
    for key, v, lab, fs, u in (("dxa_fat", R(23278, 2), "Total fat mass", "23278", "g"),
                               ("dxa_alm", R(23258, 2) + R(23275, 2), "Appendicular lean mass", "23258+23275", "g"),
                               ("dxa_agr", ratio, "Android/gynoid fat ratio", "23245/23262", "ratio"),
                               ("dxa_bmd_spine", R(23204, 2), "Lumbar spine (L1-L4) BMD", "23204", "g/cm2"),
                               ("dxa_bmd_fn", fn, "Femoral neck BMD", "23208, 23299", "g/cm2")):
        add(key, dxa(v, lab), "Body composition and bone", "DXA", lab, fs, "DXA (iDXA)", u, "imaging_height", 2)
    # ---- NMR --------------------------------------------------------------------------------------------------
    nmr = pd.read_csv(f"{D}/aim4_nmr_adjusted.csv.gz").set_index("eid").reindex(app["eid"])
    info = pd.read_csv(f"{TAB}/nmr_biomarker_info.csv")
    assert len(info) == 158
    for _, r in info.iterrows():
        add(f"nmr_{r['Biomarker']}", nmr[r["Biomarker"]].to_numpy(float), "NMR metabolome", r["Group"], sentence(r["Description"]),
            str(r["UKB.Field.ID"]), "Nightingale NMR, ukbnmr v3", r["Units"], "blood", 0,
            dict(lipid=r["Group"] in NMR_LIPID_GROUPS, nmr_biomarker=r["Biomarker"]))
    # ---- biochemistry and blood counts ------------------------------------------------------------------------
    for f, lab in BIOCHEM.items():
        add(f"bio_{f}", R(f, 0), "Biochemistry", "Biochemistry", lab, str(f), "UKB blood biochemistry", "", "biochem", 0,
            dict(lipid=f in BIOCHEM_LIPID, within_sex=(f == 30850)))
    for f, lab in BLOODCOUNT:
        add(f"cbc_{f}", R(f, 0), "Blood counts", "Blood counts", lab, str(f), "UKB haematology", "", "blood", 0)
    # ---- cardiorespiratory ------------------------------------------------------------------------------------
    sq = R(20255, 0)
    for f, lab in ((20256, "FEV1 z-score"), (20257, "FVC z-score"), (20258, "FEV1/FVC z-score")):
        v = R(f, 0); e = np.isfinite(v) & ~np.isin(sq, [1, 2, 3])
        qc.append(dict(phenotype=lab, rule="20255 not in usable grades 1-3", n_before=int(np.isfinite(v).sum()), n_set_missing=int(e.sum())))
        v[e] = np.nan; add(f"cr_{f}", v, "Cardiorespiratory and arterial stiffness", "Spirometry", lab, str(f), "UKB spirometry z-scores", "z", "spiro", 0)
    add("cr_30038", R(30038, 0), "Cardiorespiratory and arterial stiffness", "Exercise test", "VO2max per kg (estimated)", "30038",
        "Gonzales et al. 2021", "mL/kg/min", "vo2", 0)
    v = R(21021, 0); e = np.isfinite(v) & (R(4204, 0) == 1)
    qc.append(dict(phenotype="Arterial stiffness index", rule="4204 = 1 (no notch)", n_before=int(np.isfinite(v).sum()), n_set_missing=int(e.sum())))
    v[e] = np.nan
    add("cr_21021", v, "Cardiorespiratory and arterial stiffness", "Pulse wave", "Arterial stiffness index", "21021", "PulseTrace PCA2", "m/s", "asi", 0)

    dic = pd.DataFrame(rows)
    for c in ("lipid", "within_sex"): dic[c] = dic[c].fillna(False).astype(bool)
    cnt = dic.groupby("layer", sort=False).size(); print(cnt.to_dict(), "total", len(dic))
    assert cnt.to_dict() == {"Brain": 268, "Heart": 13, "Abdomen": 11, "Body composition and bone": 5, "NMR metabolome": 158,
                             "Biochemistry": 28, "Blood counts": 13, "Cardiorespiratory and arterial stiffness": 5}

    # ---- transformation ---------------------------------------------------------------------------------------
    Y = np.column_stack([P[k] for k in dic["key"]])
    Y[~np.isfinite(Y)] = np.nan
    Z = int_transform(Y)
    j = np.where(dic["within_sex"])[0]
    for sx in ("Female", "Male"):
        m = (app["sex"] == sx).to_numpy(); Z[np.ix_(m, j)] = int_transform(Y[np.ix_(m, j)])
    dic["n"] = np.isfinite(Y).sum(0)
    pd.concat([app[["eid"]], pd.DataFrame(Z, columns=dic["key"])], axis=1).to_csv(f"{D}/aim4_pheno_int.csv.gz", index=False, float_format="%.5g")
    pd.concat([app[["eid"]], pd.DataFrame(Y, columns=dic["key"])], axis=1).to_csv(f"{D}/aim4_pheno_qc.csv.gz", index=False, float_format="%.6g")

    # ---- covariates -------------------------------------------------------------------------------------------
    bl = pd.read_csv(f"{D}/baseline_olink_i0.csv.gz", usecols=["eid", "fasting_time", "draw_hour"]).set_index("eid").reindex(app["eid"])
    cv = app[["eid", "sex", "female", "age_blood", "centre", "ethnic4", "edu_rank", "season_sin", "season_cos"]].copy()
    d2 = pd.to_datetime(raw["53-2.0"], errors="coerce").to_numpy()
    cv["date_scan"] = d2
    cv["age_scan"] = years(cv["date_scan"], app["dob"]).to_numpy()
    cv["interval"] = years(cv["date_scan"], app["date_i0"]).to_numpy()
    cv["imaging_centre"] = raw["54-2.0"].to_numpy()
    cv["fasting"] = bl["fasting_time"].to_numpy(float); cv["draw_hour"] = bl["draw_hour"].to_numpy(float)
    cv["dilution"] = R(30897, 0); cv["height"] = R(50, 0); cv["etiv"] = R(26521, 2); cv["liver_protocol"] = raw["40063-2.0"].to_numpy()
    cv["spiro_qc"] = raw["20255-0.0"].to_numpy(); cv["vo2_model"] = raw["30037-0.0"].to_numpy(); cv["vo2_hr"] = raw["30036-0.0"].to_numpy()
    # multi-select fields hold all answers of an instance in one cell, separated by "|" (e.g. "1|2")
    def tokens(f):
        cols = [c for c in raw.columns if c.startswith(f"{f}-0.")]
        return raw[cols].apply(lambda r: {t for x in r if isinstance(x, str) for t in x.split("|")}, axis=1).to_numpy()
    has = lambda f, codes: np.array([bool(t & {str(c) for c in codes}) for t in tokens(f)])
    cv["lipid_drug"] = (has(6153, [1]) | has(6177, [1])).astype(int)
    cod = pd.read_csv(CODINGS, dtype=str)
    cod = cod[cod["coding_name"] == "data_coding_4"]
    bbc = cod[cod["meaning"].str.contains(BB_PATTERN, case=False, regex=True) & ~cod["code"].isin(BB_EXCLUDE)][["code", "meaning"]]
    bbc.to_csv(f"{TAB}/beta_blocker_codes.csv", index=False)
    pd.DataFrame({"code": list(BB_EXCLUDE), "meaning": list(BB_EXCLUDE.values())}).to_csv(f"{TAB}/beta_blocker_codes_not_counted.csv", index=False)
    cv["beta_blocker"] = has(20003, bbc["code"]).astype(int)
    # chronic disease before the measurement date
    sr_cancer_codes = tokens(20001)
    nmsc = {"1060", "1061", "1062"}
    sr_cancer_other = np.array([bool(t - nmsc) for t in sr_cancer_codes])
    sr_cancer_any = np.array([bool(t) for t in sr_cancer_codes])
    sr_cancer = sr_cancer_other | ((num(raw["2453-0.0"]) == 1).to_numpy() & ~sr_cancer_any)
    sr = (num(raw["2443-0.0"]) == 1).to_numpy() | has(6150, [1, 2, 3]) | has(6152, [6]) | sr_cancer
    ro = pd.read_csv(f"{D}/aim3_raw_outcomes.csv.gz", dtype=str)
    ro["eid"] = ro["eid"].astype(int); ro = ro.set_index("eid").reindex(app["eid"])
    fo_codes = ["I20", "I21", "I22", "I23", "I60", "I61", "I62", "I63", "I64", "E10", "E11", "E12", "E13", "E14", "J41", "J42", "J43"]
    fo = pd.concat([pd.to_datetime(ro[f"fo_{c}"].where(~ro[f"fo_{c}"].isin(PLACEHOLDER), "1900-01-01"), errors="coerce") for c in fo_codes], axis=1).min(axis=1)
    ca_i = sorted({c.split("_", 2)[2] for c in ro.columns if c.startswith("ca_date_")})
    cad = np.column_stack([pd.to_datetime(ro[f"ca_date_{i}"], errors="coerce").to_numpy("datetime64[ns]") for i in ca_i])
    cac = np.column_stack([ro[f"ca_icd_{i}"].fillna("").to_numpy(str) for i in ca_i])
    hit = np.char.startswith(cac, "C") & ~np.char.startswith(cac, "C44")
    ca_first = pd.DataFrame(np.where(hit, cad, np.datetime64("NaT"))).min(axis=1)
    first_dx = pd.concat([fo.reset_index(drop=True), ca_first.reset_index(drop=True)], axis=1).min(axis=1)
    cv["chronic_base"] = (sr | (first_dx <= app["date_i0"]).to_numpy()).astype(int)
    cv["chronic_scan"] = (sr | (first_dx.to_numpy() <= cv["date_scan"].to_numpy())).astype(int)
    cv.loc[cv["date_scan"].isna(), "chronic_scan"] = np.nan
    cv.to_csv(f"{D}/aim4_covariates.csv.gz", index=False)

    dic.to_csv(f"{TAB}/phenotype_dictionary.csv", index=False)
    pd.DataFrame(qc).to_csv(f"{TAB}/qc_counts.csv", index=False)
    lc = []
    for L in LAYERS:
        g = dic[dic["layer"] == L]; ok = np.isfinite(Y[:, g.index]).any(1)
        lc.append(dict(layer=L, n_phenotypes=len(g), n_any=int(ok.sum()), n_min=int(g["n"].min()), n_median=int(g["n"].median()), n_max=int(g["n"].max()),
                       women=int((ok & (app["sex"] == "Female").to_numpy()).sum()), men=int((ok & (app["sex"] == "Male").to_numpy()).sum())))
    LC = pd.DataFrame(lc); LC.to_csv(f"{TAB}/layer_counts.csv", index=False)
    pd.set_option("display.width", 200)
    print(LC.to_string(index=False)); print(pd.DataFrame(qc).to_string(index=False))
    iv = cv["interval"].dropna(); print("blood-to-scan interval: median %.1f (IQR %.1f-%.1f, range %.1f-%.1f)" % (iv.median(), iv.quantile(.25), iv.quantile(.75), iv.min(), iv.max()))
    print("flags:", {c: int(np.nansum(cv[c])) for c in ("lipid_drug", "beta_blocker", "chronic_base", "chronic_scan")}, "| beta-blocker codes", len(bbc))
