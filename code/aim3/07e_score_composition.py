"""Part 3 (protocol v0.4, sections 6.6.2, 6.6.5; revision of 2026-11-30), step 7e. What the score represents.

Dimensions  v of the final model and of the 10 outer training folds, Tucker congruence of each fold's v with the final v
            (sign-free: |congruence|), folds with congruence < 0.90; eigenvalue shares of C (6.6.2).
            Out-of-fold score vs D1-D5: Pearson r with the residualised dimensions of each person's test fold (07a);
            R^2 of the score on D1-D5 jointly and its Shapley decomposition (exact, 32 subsets).
Secondary   Spearman correlation of the out-of-fold main score with the 29 secondary exposures (Part 2 frame, x_ columns).
Proteins    permutation importance (6.6.5) of every algorithm: mean over the 10 outer test folds of the increase in squared
            error when the protein is permuted (0 in folds where it was not screened); elastic net computed here from the
            fold weights with the same permutations as 07c (seed 20261130 + fold); direction = sign of the Spearman
            correlation of the protein (fold-0 matrix) with the algorithm's out-of-fold score.
            Score proteins: non-zero weights of the final elastic net (linear main score) or the N proteins of highest
            importance (non-linear main score), N = number of non-zero elastic-net weights.
            Stability: selection frequency over 100 50% subsamples (07b; elastic net). For a non-linear main score the
            subsampling of 07g is used when it exists.
            Links with steps 1-2: score protein in E (Part 2 M1 FDR for any of D1-D5), an overlap protein (05b, >= 1
            dimension-outcome pair) or a significant mediator (06, q < 0.05); filled when those files exist.
Output      results/aim3/score/composition_v.csv, score_dimension_corr.csv, shapley.csv, secondary_corr.csv, importance.csv,
            score_proteins.csv
Run from the project root:  python code/aim3/07e_score_composition.py   (after 07d; rerun after 05b and 06 for the links)
"""
import os, sys, itertools
sys.path.insert(0, "code/aim3")
import numpy as np, pandas as pd
from scipy import stats
from common import D, PFX, A2, SEED, DIMS, part2_m1

OUT, SD_ = "results/aim3/score", f"{D}/{PFX}score"
NAME = {"en": "Elastic net", "lgbm": "LightGBM", "rf": "Random forest", "svr": "SVR"}


def r2(y, X):
    X1 = np.column_stack([np.ones(len(y)), X]); b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return 1 - np.sum((y - X1 @ b) ** 2) / np.sum((y - y.mean()) ** 2)


if __name__ == "__main__":
    dec = pd.read_csv(f"{OUT}/decision.csv").iloc[0]; main = dec["main"]
    P = int(open(f"{SD_}/dims.txt").read()); genes = pd.read_csv(f"{D}/{PFX}prot_genes.csv")["gene"].to_numpy()[:P]
    fo = pd.read_csv(f"{SD_}/folds.csv"); n = len(fo); fold = fo["fold"].to_numpy()

    # ---- v -----------------------------------------------------------------------------------------
    V = pd.read_csv(f"{OUT}/en_v.csv"); F = pd.read_csv(f"{OUT}/en_folds.csv"); F = F[F["version"] == "main"]
    v0 = V.loc[V["fold"] == 0, DIMS].to_numpy().ravel()
    V["congruence"] = [abs(float(np.dot(r, v0) / np.linalg.norm(r) / np.linalg.norm(v0))) for r in V[DIMS].to_numpy()]
    V = V.merge(F[["fold", "eig1", "eig2"]], on="fold")
    V.to_csv(f"{OUT}/composition_v.csv", index=False)
    print(V.round(3).to_string(index=False)); print("folds with congruence < 0.90:", int((V.loc[V["fold"] > 0, "congruence"] < .90).sum()))

    # ---- out-of-fold scores and residualised dimensions ---------------------------------------------
    en = pd.read_csv(f"{OUT}/en_oof.csv")[["eid", "T", "score_main"]].rename(columns={"score_main": "score_en"})
    ml = pd.read_csv(f"{OUT}/ml_oof_main.csv").drop(columns="fold")
    O = fo.merge(en, on="eid").merge(ml, on="eid", how="left"); assert (O["eid"].to_numpy() == fo["eid"].to_numpy()).all()
    Dres = np.full((n, 5), np.nan)
    for k in range(1, 11):
        Dk = pd.read_csv(f"{SD_}/f{k}_D.csv")[DIMS].to_numpy(); te = fold == k; Dres[te] = Dk[te]
    algs = [a for a in NAME if f"score_{a}" in O]
    rows = []
    for a in algs:
        s = O[f"score_{a}"].to_numpy()
        for j, e in enumerate(DIMS):
            r, p = stats.pearsonr(s, Dres[:, j]); rows.append(dict(algorithm=NAME[a], dimension=e, r=r, p=p))
        rows.append(dict(algorithm=NAME[a], dimension="T", r=stats.pearsonr(s, O["T"])[0], p=stats.pearsonr(s, O["T"])[1]))
    pd.DataFrame(rows).to_csv(f"{OUT}/score_dimension_corr.csv", index=False)
    s = O[f"score_{main}"].to_numpy(); full = r2(s, Dres); sh = np.zeros(5)
    from math import factorial
    for j in range(5):
        others = [i for i in range(5) if i != j]
        for k in range(5):
            for S in itertools.combinations(others, k):
                wgt = factorial(k) * factorial(4 - k) / factorial(5)
                sh[j] += wgt * (r2(s, Dres[:, list(S) + [j]]) - (r2(s, Dres[:, list(S)]) if S else 0.0))
    pd.DataFrame({"dimension": DIMS, "shapley_R2": sh, "share": sh / full, "R2_total": full}).to_csv(f"{OUT}/shapley.csv", index=False)
    print("score ~ D1-D5 R2", round(full, 4), "Shapley shares", dict(zip(DIMS, np.round(sh / full, 3))))

    # ---- secondary exposures ------------------------------------------------------------------------
    ex = pd.read_csv(f"{D}/{A2}exposures.csv")
    xf = pd.read_csv(f"{D}/{A2}frame.csv.gz", usecols=["eid"] + [f"x_{i}" for i in ex["id"]]).set_index("eid").loc[fo["eid"]]
    sec = []
    for _, e in ex.iterrows():
        v = xf[f"x_{e['id']}"].to_numpy(float); f = np.isfinite(v)
        rho, p = stats.spearmanr(s[f], v[f]); sec.append(dict(id=e["id"], label=e["label"], level=e["level"], n=int(f.sum()), rho=rho, p=p))
    pd.DataFrame(sec).to_csv(f"{OUT}/secondary_corr.csv", index=False)

    # ---- permutation importance ---------------------------------------------------------------------
    FW = pd.read_csv(f"{OUT}/en_fold_weights.csv"); FW = FW[FW["version"] == "main"]
    gi = pd.Series(np.arange(P), index=genes)
    imp_rows = []
    for k in range(1, 11):
        X = np.fromfile(f"{SD_}/f{k}_X.f32", dtype="float32").reshape(P, n).T
        T = pd.read_csv(f"{SD_}/f{k}_T.csv")["T"].to_numpy()
        sel = np.atleast_1d(np.loadtxt(f"{SD_}/f{k}_sel_main.txt", dtype=int)) - 1
        te = np.where(fold == k)[0]; Xte = X[np.ix_(te, sel)].astype(float); yte = T[te]
        w = FW[FW["fold"] == k].set_index("gene")["weight"]
        wv = np.array([w.get(g, 0.0) for g in genes[sel]]); b0 = w.get("(Intercept)", 0.0)
        pred = b0 + Xte @ wv; base = np.mean((pred - yte) ** 2)
        r = np.random.default_rng(SEED + k); perms = [r.permutation(len(te)) for _ in range(len(sel))]
        imp = np.array([np.mean((pred + wv[j] * (Xte[perms[j], j] - Xte[:, j]) - yte) ** 2) - base for j in range(len(sel))])
        imp_rows.append(pd.DataFrame({"algorithm": "en", "fold": k, "gene": genes[sel], "imp": imp}))
    I = pd.concat(imp_rows + ([pd.read_csv(f"{OUT}/ml_importance_main.csv.gz")] if os.path.exists(f"{OUT}/ml_importance_main.csv.gz") else []))
    I = I.groupby(["algorithm", "gene"])["imp"].sum().div(10).rename("importance").reset_index()
    X0 = np.fromfile(f"{SD_}/f0_X.f32", dtype="float32").reshape(P, n).T
    for a in I["algorithm"].unique():
        sa = O[f"score_{a}"].to_numpy(); g = I["algorithm"] == a
        I.loc[g, "direction"] = [("positive" if stats.spearmanr(X0[:, gi[x]], sa)[0] > 0 else "negative") for x in I.loc[g, "gene"]]
    I["rank"] = I.groupby("algorithm")["importance"].rank(ascending=False, method="first").astype(int)
    I["algorithm_name"] = I["algorithm"].map(NAME)
    I.sort_values(["algorithm", "rank"]).to_csv(f"{OUT}/importance.csv", index=False)

    # ---- score proteins -----------------------------------------------------------------------------
    W = pd.read_csv(f"{OUT}/en_weights.csv"); W = W[(W["version"] == "main") & (W["gene"] != "(Intercept)")]
    nz = W[W["weight"] != 0]; N = len(nz)
    Im = I[I["algorithm"] == main].set_index("gene")
    if main == "en":
        S = pd.DataFrame({"gene": genes}).merge(W[["gene", "weight"]], on="gene", how="left")
        S["is_score_protein"] = S["weight"].fillna(0) != 0
        S["direction"] = np.where(S["weight"] > 0, "positive", np.where(S["weight"] < 0, "negative", ""))
        fq = pd.read_csv(f"{OUT}/en_selection_freq.csv").set_index("gene")["freq"]
    else:
        S = pd.DataFrame({"gene": genes}); S["importance"] = S["gene"].map(Im["importance"]); S["rank"] = S["gene"].map(Im["rank"])
        S["is_score_protein"] = S["rank"] <= N; S["direction"] = np.where(S["is_score_protein"], S["gene"].map(Im["direction"]), "")
        S["en_weight"] = S["gene"].map(W.set_index("gene")["weight"])
        fpath = f"{OUT}/{main}_selection_freq.csv"
        fq = pd.read_csv(fpath).set_index("gene")["freq"] if os.path.exists(fpath) else pd.Series(dtype=float)
    S["importance_main"] = S["gene"].map(Im["importance"]); S["selection_freq"] = S["gene"].map(fq)
    E = set(part2_m1("main").query("q < 0.05")["gene"]); S["in_E"] = S["gene"].isin(E)
    if os.path.exists("results/aim3/overlap/overlap_proteins.csv"):
        ovp = pd.read_csv("results/aim3/overlap/overlap_proteins.csv"); S["is_overlap"] = S["gene"].isin(ovp.loc[ovp["n_pairs"] > 0, "gene"])
    if os.path.exists("results/aim3/mediation/mediation_long.csv.gz"):
        md = pd.read_csv("results/aim3/mediation/mediation_long.csv.gz"); S["is_mediator"] = S["gene"].isin(md.loc[md["ab_q"] < .05, "gene"])
    S.to_csv(f"{OUT}/score_proteins.csv", index=False)
    sp = S[S["is_score_protein"]]
    print("score proteins:", len(sp), "| positive", int((sp["direction"] == "positive").sum()), "| in E", int(sp["in_E"].sum()),
          "| overlap", int(sp["is_overlap"].sum()) if "is_overlap" in sp else "n/a", "| mediators", int(sp["is_mediator"].sum()) if "is_mediator" in sp else "n/a",
          "| selection freq >= 0.8:", int((sp["selection_freq"] >= 0.8).sum()))
