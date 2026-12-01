"""Aim 2 (protocol v0.4, section 5.7.5), step 9c. Module eigengenes and their associations, sexes pooled.

Main set: proteins on the INT scale of the main analysis (kNN-imputed, no missing value); general component
MG = sum of proteins x derivation weights; module eigengene = sum of the module's proteins after removing MG, with
the derivation weights; each score standardised in the main set. Associations with the five dimensions: M1 (one at
a time) and M2 (joint). q values: BH over the scores (modules and MG) within exposure x model.

Output  data/derived/aim2v04b_module_eigengenes.csv.gz   eid, MG, M1 ...
        results/aim2/pwas/pwas_modules.csv.gz
Run from the project root:  python code/aim2/09c_module_pwas.py
"""
import sys
sys.path.insert(0, "code/aim2")
import numpy as np, pandas as pd
from engine import Study, bh

D, OUT = "data/derived", "results/aim2/pwas"

if __name__ == "__main__":
    mod = pd.read_csv(f"{D}/aim2v04b_modules.csv")
    ks = sorted(k for k in mod["module"].unique() if k > 0)
    names = np.array(["MG"] + [f"M{k}" for k in ks])
    prim = [f"x_D{k}" for k in range(1, 6)]
    st = Study("main")
    assert (mod["gene"].to_numpy() == st.genes).all() and np.isfinite(st.Y).all()
    Z = st.Y
    v1 = mod["general_weight"].to_numpy()
    g = Z @ v1; Z1 = Z - np.outer(g, v1)
    E = np.full((st.n, len(ks) + 1), np.nan); E[:, 0] = (g - g.mean()) / g.std()
    for c, k in enumerate(ks):
        i = np.where(mod["module"].to_numpy() == k)[0]; w = mod["weight"].to_numpy()[i]
        s = Z1[:, i] @ w
        E[:, c + 1] = (s - s.mean()) / s.std()
    e = pd.DataFrame(E, columns=names); e.insert(0, "eid", st.fr["eid"].to_numpy())
    e.to_csv(f"{D}/aim2v04b_module_eigengenes.csv.gz", index=False)
    st.Y, st.genes = E, names
    r = st.fit([dict(tag="M1", expo=prim, model="M1"), dict(tag="M2", expo=prim, model="M1", joint=True)], n_jobs=1, label="modules")
    r["exposure"] = r["term"].str.replace("x_", "", regex=False); r["model"] = r["tag"]
    R = r.rename(columns={"gene": "module"})[["exposure", "model", "module", "beta", "se", "n", "z", "p"]]
    R["q"] = R.groupby(["exposure", "model"])["p"].transform(bh)
    R.to_csv(f"{OUT}/pwas_modules.csv.gz", index=False)
    pd.set_option("display.width", 250)
    print(R.assign(hit=R["q"] < .05).pivot_table(index="exposure", columns="model", values="hit", aggfunc="sum").to_string())
    print(R[(R["q"] < .05) & (R["model"] == "M1")].sort_values("p")[["exposure", "module", "beta", "p", "q"]].to_string(index=False))
    print(R[(R["module"] == "MG")][["exposure", "model", "beta", "p", "q"]].to_string(index=False))
