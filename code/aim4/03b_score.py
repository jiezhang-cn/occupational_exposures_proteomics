"""Part 4 (protocol v0.4, section 7.4), step 3b. The Part 3 main score in the application set, computed directly.

Part 4 needs only the application-set main score, which Part 3 writes in 08_score_outcomes.py together with the whole
score-outcome analysis. To start Part 4 as soon as the main score is chosen (07d_score_select.py, decision.csv), this
step computes the same score with Part 3's own code: the Scorer class of 08_score_outcomes.py (final model of the main
algorithm, fold 0 of 07b/07c), applied to the application-set protein matrix of 07a (data/derived/aim3v04b_score/
app_X.f32), standardised in the application set. When 08 has written results/aim3/score/score_application.csv.gz,
the two are compared (Pearson r and maximum absolute difference; written to the log and to score_check.csv).
Preconditions (checked): decision.csv exists, performance.csv has all four algorithms, the final model file exists.
Output  data/derived/aim4_score_application.csv.gz (eid, score_main), results/aim4/tables/score_source.csv
Run from the project root:  python code/aim4/03b_score.py            (compute)
                            python code/aim4/03b_score.py check      (compare with Part 3's file)
"""
import os, sys, importlib.util
import numpy as np, pandas as pd

D, S3, TAB = "data/derived", "results/aim3/score", "results/aim4/tables"
OUT = f"{D}/aim4_score_application.csv.gz"


def part3_scorer():
    argv = sys.argv; sys.argv = [argv[0]]                    # 08 reads sys.argv[1] as n_jobs at import
    spec = importlib.util.spec_from_file_location("s08", "code/aim3/08_score_outcomes.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.argv = argv
    return m.Scorer, m.zs


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        a = pd.read_csv(OUT); b = pd.read_csv(f"{S3}/score_application.csv.gz")[["eid", "score_main"]]
        m = a.merge(b, on="eid", suffixes=("_aim4", "_aim3")); assert len(m) == len(a) == len(b)
        r = float(np.corrcoef(m["score_main_aim4"], m["score_main_aim3"])[0, 1])
        d = float(np.abs(m["score_main_aim4"] - m["score_main_aim3"]).max())
        pd.DataFrame([dict(n=len(m), pearson_r=r, max_abs_diff=d)]).to_csv(f"{TAB}/score_check.csv", index=False)
        print(f"check vs Part 3 score_application: n {len(m)}, r {r:.10f}, max |diff| {d:.2e}")
        sys.exit(0 if d < 1e-6 else 1)
    dec = pd.read_csv(f"{S3}/decision.csv").iloc[0]
    perf = pd.read_csv(f"{S3}/performance.csv")
    assert set(perf["key"]) == {"en", "lgbm", "rf", "svr"}, f"performance.csv has {sorted(perf['key'])}; waiting for all four algorithms"
    assert bool(dec["passes_threshold"]), "main score OOF r < 0.10: Part 4 is not run (rule 6.6.4.5)"
    main = dec["main"]
    if main != "en": assert os.path.exists(f"{S3}/final_{main}_main.joblib"), f"final model of {main} missing"
    Scorer, zs = part3_scorer()
    genes = pd.read_csv(f"{D}/aim3v04b_prot_genes.csv")["gene"].to_numpy()[:-1]; P = len(genes)
    eid = pd.read_csv(f"{D}/aim3v04b_score/app_eid.csv")["eid"]
    X = np.fromfile(f"{D}/aim3v04b_score/app_X.f32", dtype="float32").reshape(P, len(eid)).T.astype("float64")
    s = zs(Scorer(main, "main", genes).predict(X))
    pd.DataFrame({"eid": eid, "score_main": s}).to_csv(OUT, index=False)
    pd.DataFrame([dict(main=main, main_name=dec["main_name"], r_main=dec["r_main"], reason=dec["reason"], n=len(eid),
                       computed_by="code/aim4/03b_score.py (Part 3 Scorer, final model)")]).to_csv(f"{TAB}/score_source.csv", index=False)
    print("main score:", dec["main_name"], "| OOF r %.3f" % dec["r_main"], "| application n", len(eid), "| written", OUT)
