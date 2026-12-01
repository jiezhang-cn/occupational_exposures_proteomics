"""Part 3 (protocol v0.4, sections 6.6.3-6.6.4; revision of 2026-11-30), step 7d. Out-of-fold performance and choice of the main score.

Performance  out-of-fold (OOF) Pearson r and R^2 of each algorithm's score with T over the whole training set (each
             person's T and prediction come from the outer fold that held the person out); 95% CIs from 1,000
             person-level bootstrap resamples (seed 20261130).
Choice       the algorithm with the highest OOF r. If it is not the elastic net, the paired bootstrap (the same 1,000
             resamples for all algorithms) gives the 95% CI of r(best) - r(elastic net); when it includes 0 the main
             score is the elastic net (6.6.4 rule 3). No outcome is used. Threshold: main-score OOF r >= 0.10 (rule 5).
By sex       main-score OOF r in women and in men (supplementary, 6.6.5).
Output       results/aim3/score/performance.csv, decision.csv, performance_by_sex.csv
Run from the project root:  python code/aim3/07d_score_select.py   (after 07b and 07c main)
"""
import sys, json
sys.path.insert(0, "code/aim3")
import numpy as np, pandas as pd
from common import D, PFX, SEED

OUT = "results/aim3/score"
NAME = {"en": "Elastic net", "lgbm": "LightGBM", "rf": "Random forest", "svr": "SVR"}

if __name__ == "__main__":
    en = pd.read_csv(f"{OUT}/en_oof.csv")[["eid", "fold", "T", "score_main"]].rename(columns={"score_main": "score_en"})
    ml = pd.read_csv(f"{OUT}/ml_oof_main.csv")
    O = en.merge(ml, on=["eid", "fold"], how="inner"); assert len(O) == len(en)
    algs = ["en"] + [a for a in ("lgbm", "rf", "svr") if f"score_{a}" in O]
    T = O["T"].to_numpy(); S = {a: O[f"score_{a}"].to_numpy() for a in algs}
    n = len(O); rng = np.random.default_rng(SEED)
    B = [rng.integers(0, n, n) for _ in range(1000)]
    r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    r2 = lambda x, y: float(1 - np.sum((y - x) ** 2) / np.sum((y - y.mean()) ** 2))
    perf, boot = [], {}
    for a in algs:
        boot[a] = np.array([r(S[a][b], T[b]) for b in B])
        r2b = np.array([r2(S[a][b], T[b]) for b in B])
        perf.append(dict(algorithm=NAME[a], key=a, r=r(S[a], T), r_lo=np.percentile(boot[a], 2.5), r_hi=np.percentile(boot[a], 97.5),
                         R2=r2(S[a], T), R2_lo=np.percentile(r2b, 2.5), R2_hi=np.percentile(r2b, 97.5)))
    Pf = pd.DataFrame(perf)
    for a in algs:
        dlt = boot[a] - boot["en"]
        Pf.loc[Pf["key"] == a, ["diff_vs_en", "diff_lo", "diff_hi"]] = [Pf.loc[Pf["key"] == a, "r"].iloc[0] - Pf.loc[Pf["key"] == "en", "r"].iloc[0],
                                                                          np.percentile(dlt, 2.5), np.percentile(dlt, 97.5)]
    Pf.to_csv(f"{OUT}/performance.csv", index=False)
    best = Pf.sort_values("r", ascending=False)["key"].iloc[0]
    if best == "en":
        main, why = "en", "elastic net has the highest OOF r"
    else:
        lo, hi = Pf.loc[Pf["key"] == best, ["diff_lo", "diff_hi"]].iloc[0]
        if lo <= 0 <= hi:
            main, why = "en", f"{NAME[best]} has the highest OOF r but the 95% CI of its difference from the elastic net ({lo:.3f} to {hi:.3f}) includes 0"
        else:
            main, why = best, f"{NAME[best]} has the highest OOF r and the 95% CI of its difference from the elastic net ({lo:.3f} to {hi:.3f}) excludes 0"
    r_main = float(Pf.loc[Pf["key"] == main, "r"].iloc[0])
    dec = pd.DataFrame([dict(best_by_r=best, main=main, main_name=NAME[main], r_main=r_main, passes_threshold=r_main >= 0.10, reason=why)])
    dec.to_csv(f"{OUT}/decision.csv", index=False)
    fr = pd.read_csv(f"{D}/{PFX}frame.csv.gz", usecols=["eid", "sex"])
    Os = O.merge(fr, on="eid")
    bys = []
    for sx, g in Os.groupby("sex"):
        bb = [rng.integers(0, len(g), len(g)) for _ in range(1000)]
        x, y = g[f"score_{main}"].to_numpy(), g["T"].to_numpy(); rb = [r(x[b], y[b]) for b in bb]
        bys.append(dict(sex=sx, n=len(g), algorithm=NAME[main], r=r(x, y), r_lo=np.percentile(rb, 2.5), r_hi=np.percentile(rb, 97.5)))
    pd.DataFrame(bys).to_csv(f"{OUT}/performance_by_sex.csv", index=False)
    pd.set_option("display.width", 200)
    print(Pf.to_string(index=False)); print(dec.to_string(index=False)); print(pd.DataFrame(bys).to_string(index=False))
