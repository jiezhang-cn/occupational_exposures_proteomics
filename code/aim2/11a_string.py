"""Aim 2 (protocol v0.4, section 5.7.7), step 11a. STRING interactions among the dimension proteins.

STRING v12.0 (fixed local files, external/annotation/), combined score >= 700. Assays map to STRING proteins
through the symbol map of 10_enrichment.R (every gene of a multi-gene assay) and STRING's alias table; the genes
of one assay are merged into one node, so an assay counts once.
Nodes       union of the five dimensions' M1 FDR proteins; edges = interactions between nodes.
Interaction enrichment  number of interactions among each dimension's significant proteins and among the union,
            against 1,000 random sets of the same size drawn from the 2,916 panel proteins;
            P = (1 + random sets with at least as many) / 1,001. Sets with < 10 proteins: not tested.
Hub test    for node i: k_i = neighbours among the significant proteins (union, n proteins), K_i = neighbours among
            all 2,916 panel proteins. If the other significant proteins were a random draw from the panel, k_i would
            be hypergeometric (population 2,915, K_i successes, n - 1 draws); one-sided P(X >= k_i), BH over nodes
            with K_i >= 1; hub = q < 0.05 and k_i >= 3. Spearman correlation of P with K_i reported.

Output  results/aim2/supplementary_data/network_nodes.csv, network_edges.csv, string_panel_degree.csv
        results/aim2/tables/string_interactions.csv
Run from the project root:  python code/aim2/11a_string.py   (after 06 and 10)
"""
import gzip
import numpy as np, pandas as pd
from scipy import stats

ANN, OUT, TAB, SUP, D = "external/annotation", "results/aim2/pwas", "results/aim2/tables", "results/aim2/supplementary_data", "data/derived"
rng = np.random.default_rng(20261130)


def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); f = np.isfinite(p)
    pv = p[f]; o = np.argsort(pv); m = len(pv)
    r = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(r, 1); q[f] = out
    return q


if __name__ == "__main__":
    mp = pd.read_csv(f"{SUP}/protein_symbol_map.csv")
    assays = sorted(mp["assay"].unique()); a_idx = {a: i for i, a in enumerate(assays)}
    assert len(assays) == 2916
    mp = mp.dropna(subset=["symbol"])
    info = pd.read_csv(f"{ANN}/9606.protein.info.v12.0.txt.gz", sep="\t", usecols=[0, 1]); info.columns = ["sid", "name"]
    al = pd.read_csv(f"{ANN}/9606.protein.aliases.v12.0.txt.gz", sep="\t"); al.columns = ["sid", "alias", "source"]
    sym2sid = dict(zip(info["name"].str.upper(), info["sid"]))
    extra = al[al["source"].str.contains("HGNC", na=False)].drop_duplicates("alias")
    for a, s in zip(extra["alias"].str.upper(), extra["sid"]):
        sym2sid.setdefault(a, s)
    mp["sid"] = mp["symbol"].str.upper().map(sym2sid)
    sid_to_assays = mp.dropna(subset=["sid"]).groupby("sid")["assay"].apply(lambda s: sorted(set(s))).to_dict()
    n_mapped = mp.dropna(subset=["sid"])["assay"].nunique()
    with gzip.open(f"{ANN}/9606.protein.links.v12.0.txt.gz", "rt") as f:
        lk = pd.read_csv(f, sep=" ")
    lk = lk[(lk["combined_score"] >= 700) & lk["protein1"].isin(sid_to_assays) & lk["protein2"].isin(sid_to_assays)]
    A = np.zeros((len(assays), len(assays)), bool); W = np.zeros((len(assays), len(assays)), np.int16)
    for p1, p2, sc in zip(lk["protein1"], lk["protein2"], lk["combined_score"]):
        for a in sid_to_assays[p1]:
            for b in sid_to_assays[p2]:
                if a != b:
                    i, j = a_idx[a], a_idx[b]
                    A[i, j] = A[j, i] = True; W[i, j] = W[j, i] = max(W[i, j], sc)
    K = A.sum(1)
    print(f"panel assays {len(assays)}; with a STRING protein {n_mapped}; interactions (score >= 700) {int(A.sum() // 2):,}; "
          f"assays with >= 1 partner {(K > 0).sum()}")
    pd.DataFrame({"gene": assays, "panel_degree": K}).to_csv(f"{SUP}/string_panel_degree.csv", index=False)

    cat = pd.read_csv(f"{D}/aim2v04b_exposures.csv"); prim = list(cat.loc[cat["level"] == "primary", "id"]); lab = dict(zip(cat["id"], cat["label"]))
    R = pd.read_csv(f"{OUT}/pwas_long.csv.gz")
    R = R[(R["model"] == "M1") & (R["coding"] == "continuous") & R["exposure"].isin(prim) & (R["q"] < .05)]
    sets = {e: sorted(R.loc[R["exposure"] == e, "gene"]) for e in prim}
    union = sorted(set(R["gene"])); sets["union"] = union
    universe = np.arange(len(assays))
    rows = []
    for e, genes in sets.items():
        idx = np.array([a_idx[g] for g in genes], int); k = len(idx)
        row = dict(set=e, label=lab.get(e, "Union of the five dimensions"), n_proteins=k)
        if k >= 10:
            obs = int(A[np.ix_(idx, idx)].sum() // 2)
            null = np.array([A[np.ix_(s, s)].sum() // 2 for s in (rng.choice(universe, k, replace=False) for _ in range(1000))])
            row.update(interactions=obs, expected=round(float(null.mean()), 1), fold=round(obs / null.mean(), 2) if null.mean() > 0 else np.nan,
                       p=(1 + int((null >= obs).sum())) / 1001)
        rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(f"{TAB}/string_interactions.csv", index=False)
    print(T.to_string(index=False))

    # hub test on the union network
    PC = pd.read_csv(f"{SUP}/protein_dimension_classes.csv").set_index("gene")
    mods = pd.read_csv(f"{D}/aim2v04b_modules.csv").set_index("gene")
    ui = np.array([a_idx[g] for g in union]); n = len(ui)
    ki = A[np.ix_(ui, ui)].sum(1); Ki = K[ui]
    exp_ = Ki * (n - 1) / (len(assays) - 1)
    p = np.where(Ki > 0, stats.hypergeom.sf(ki - 1, len(assays) - 1, Ki, n - 1), np.nan)
    q = bh(p)
    N = pd.DataFrame({"gene": union, "dims_M1": PC.loc[union, "dims_M1"].to_numpy(), "directions_M1": PC.loc[union, "directions_M1"].to_numpy(),
                      "class": PC.loc[union, "class"].to_numpy(), "k": ki, "K": Ki, "expected": exp_.round(3),
                      "ratio": np.where(exp_ > 0, ki / np.where(exp_ > 0, exp_, 1), np.nan).round(3), "p": p, "q": q,
                      "in_string": [g in set(mp.dropna(subset=["sid"])["assay"]) for g in union]})
    N["hub"] = ((N["q"] < .05) & (N["k"] >= 3)).astype(int)
    N["module"] = mods.loc[union, "module"].to_numpy(); N["kME_rank"] = mods.loc[union, "kME_rank"].to_numpy()
    N["module_size"] = N["module"].map(mods["module"].value_counts()).where(N["module"] > 0)
    N.to_csv(f"{SUP}/network_nodes.csv", index=False)
    ei, ej = np.where(np.triu(A[np.ix_(ui, ui)], 1))
    E = pd.DataFrame({"gene1": np.array(union)[ei], "gene2": np.array(union)[ej], "score": W[np.ix_(ui, ui)][ei, ej]})
    E.to_csv(f"{SUP}/network_edges.csv", index=False)
    rho = stats.spearmanr(N.loc[N["K"] > 0, "p"], N.loc[N["K"] > 0, "K"])
    print(f"nodes {n}; edges {len(E)}; nodes with an edge {(ki > 0).sum()}; hubs {N['hub'].sum()}; "
          f"Spearman(P, K) = {rho.statistic:.3f} (P {rho.pvalue:.1e}); top-degree panel proteins among hubs: "
          f"{N.loc[N['hub'] == 1].sort_values('K', ascending=False)['gene'].head(8).tolist()}")
    print(N[N["hub"] == 1].sort_values("p")[["gene", "dims_M1", "k", "K", "expected", "ratio", "p", "q", "module", "kME_rank"]].head(30).to_string(index=False))
    print("highest-degree nodes by k:", N.sort_values("k", ascending=False)[["gene", "k", "K", "q"]].head(10).to_string(index=False))
