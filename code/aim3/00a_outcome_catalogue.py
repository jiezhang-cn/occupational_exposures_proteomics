"""Part 3 (protocol v0.4, section 6.3), step 0a. Outcome catalogue: the 42 common diseases of Ma et al. (2026) + death.

Source  Ma et al. (2026), Supplementary Data 1 (external/ma2026_suppl/MOESM3_ESM.xlsx): disease label, abbreviation,
        category and ICD-10 codes. Cancers are taken from the cancer register, the other diseases from the
        first-occurrence fields; breast, uterine and ovarian cancer are analysed in women only, prostate cancer in men
        only. All-cause death is added as outcome 43.
Output  data/derived/aim3_outcome_catalogue.csv   outcome, abbr, label, category, codes, source, sex
Run from the project root:  python code/aim3/00a_outcome_catalogue.py   (Rscript with readxl on the PATH)
"""
import io, subprocess
import numpy as np, pandas as pd

D = "data/derived"


def catalogue():
    # Supplementary Data 1 is read through R/readxl
    code = ("x <- readxl::read_excel('external/ma2026_suppl/MOESM3_ESM.xlsx', skip = 2); "
            "names(x) <- c('label','abbr','category','codes'); write.csv(x, stdout(), row.names = FALSE)")
    txt = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, check=True).stdout
    c = pd.read_csv(io.StringIO(txt))
    c["codes"] = c["codes"].str.replace(" ", "")
    c["source"] = np.where(c["category"] == "Cancer", "cancer register", "first occurrence")
    c["sex"] = "both"
    c.loc[c["abbr"].isin(["Breast Ca", "Uterus Ca", "Ovary Ca"]), "sex"] = "Female"
    c.loc[c["abbr"] == "Prostate Ca", "sex"] = "Male"
    c = pd.concat([c, pd.DataFrame([dict(label="All-cause death", abbr="Death", category="Death", codes="", source="death register", sex="both")])],
                  ignore_index=True)
    c["outcome"] = ["o%02d" % (i + 1) for i in range(len(c))]
    return c[["outcome", "abbr", "label", "category", "codes", "source", "sex"]]


if __name__ == "__main__":
    cat = catalogue()
    cat.to_csv(f"{D}/aim3_outcome_catalogue.csv", index=False)
    print(cat[["outcome", "abbr", "category", "source", "sex"]].to_string(index=False))
