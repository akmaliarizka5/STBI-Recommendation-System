"""
Step 2 - Offline evaluation with a temporal split (for the report, not for the website).

  train = papers with year <= T          (models are fitted on this only)
  test  = papers with year in (T, T+N]   (ground truth)

Ground truth for author a = people a co-authored with for the FIRST time in the test window
(both already in the training universe). Each model ranks all authors; we check whether those
new collaborators appear in the top K. Existing co-authors are never counted.

Primary metric: Recall@10. Also reported: NDCG@10, HitRate@10, Recall@20, MRR, per bucket:
  cold   = 0 co-authors in training      sparse = 1-4      warm = 5+

Significance (eval_meta.json -> "significance"): hybrid_rw vs graph_rw / graph / cf on the SAME query
authors,
paired Wilcoxon signed-rank test on per-author Recall@10 plus a 95% bootstrap confidence interval of the
mean difference. A gain counts as real when p < 0.05 and the interval does not contain 0.

Outputs: reports/metrics.csv, reports/eval_meta.json

Usage:
  python src/evaluate.py                    # T = last year - TEST_YEARS
  python src/evaluate.py --T 2022 --n-queries 3000
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from models import author_paper_matrix, build_adjacency, fit_all

EVAL_METHODS = ("content", "cf", "graph", "graph_rw", "hybrid_rw", "popularity")
NEW_METHODS = ("hybrid_rw",)                      # compared against the earlier methods below
BASELINES = ("graph_rw", "graph", "cf")


def bucket(deg):
    return "cold" if deg == 0 else ("sparse" if deg < 5 else "warm")


def ranking_metrics(ranked, relevant, ks):
    out = {}
    hits = np.array([c in relevant for c in ranked], dtype=float)
    for k in ks:
        h = hits[:k]
        out[f"recall@{k}"] = h.sum() / len(relevant)
        out[f"hit@{k}"] = float(h.any())
        dcg = (h / np.log2(np.arange(2, len(h) + 2))).sum()
        idcg = (1 / np.log2(np.arange(2, min(len(relevant), k) + 2))).sum()
        out[f"ndcg@{k}"] = dcg / idcg
    first = np.flatnonzero(hits)
    out["mrr"] = 1.0 / (first[0] + 1) if len(first) else 0.0
    return out


def paired_test(df, a, b, metric="recall@10", n_boot=10_000, seed=C.SEED):
    """Is method a better than method b on the same queries? Wilcoxon signed-rank + bootstrap 95% CI."""
    from scipy.stats import wilcoxon
    x = df.loc[df["method"] == a, metric].to_numpy()
    y = df.loc[df["method"] == b, metric].to_numpy()
    d = x - y
    rng = np.random.default_rng(seed)
    boot = np.concatenate([rng.choice(d, (1000, len(d)), replace=True).mean(axis=1)
                           for _ in range(n_boot // 1000)])                 # in chunks: low memory
    p = float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0
    return {"metric": metric, "a": a, "b": b, "mean_a": round(float(x.mean()), 4),
            "mean_b": round(float(y.mean()), 4), "mean_diff": round(float(d.mean()), 4),
            "relative_gain_pct": round(100 * float(d.mean()) / max(float(y.mean()), 1e-12), 1),
            "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
            "wilcoxon_p": p, "authors_better": int((d > 0).sum()), "authors_worse": int((d < 0).sum()),
            "authors_tied": int((d == 0).sum())}


def main(T=None, test_years=C.TEST_YEARS, min_papers=C.MIN_AUTHOR_PAPERS, n_queries=C.N_QUERIES,
         data_dir=C.DATA_DIR, report_dir=C.REPORT_DIR, ks=C.KS):
    t0 = time.time()
    papers = pd.read_parquet(Path(data_dir) / "papers.parquet")
    au = pd.read_parquet(Path(data_dir) / "authorship.parquet")
    T = T or int(au["year"].max()) - test_years
    print(f"Train: year <= {T} | Test: {T + 1}-{T + test_years}")

    train_au = au[au["year"] <= T]
    test_au = au[(au["year"] > T) & (au["year"] <= T + test_years)]
    authors, rec, parts = fit_all(papers, train_au, min_papers, C)
    aidx, A = parts["aidx"], parts["A"]

    # ---- ground truth: new co-author pairs in the test window
    te = test_au[test_au["author_id"].isin(aidx)]
    tp = {p: i for i, p in enumerate(te["paper_id"].unique())}
    At = build_adjacency(author_paper_matrix(te, aidx, tp))
    At.data[:] = 1.0
    Ab = A.copy(); Ab.data[:] = 1.0
    new = (At - At.multiply(Ab)).tocsr()
    new.eliminate_zeros()

    has_truth = np.flatnonzero(np.diff(new.indptr) > 0)
    rng = np.random.default_rng(C.SEED)
    queries = has_truth if len(has_truth) <= n_queries else rng.choice(has_truth, n_queries, replace=False)
    print(f"  authors with new co-authors in test: {len(has_truth):,} | evaluated: {len(queries):,}")
    if len(queries) == 0:
        sys.exit("No new co-author pairs in the test window. Use an earlier --T or a lower --min-papers.")

    rows = []
    kmax = max(ks)
    active = rec.active_mask().astype(bool)
    kept, total = 0, 0
    for i in queries:
        relevant = set(new.indices[new.indptr[i]:new.indptr[i + 1]])
        kept += int(active[list(relevant)].sum()); total += len(relevant)
        b = bucket(int(rec.degree[i]))
        for m in EVAL_METHODS:
            top, _ = rec.recommend(i, m, kmax)
            rows.append({"method": m, "bucket": b, **ranking_metrics(list(top), relevant, ks)})
    df = pd.DataFrame(rows)
    sig = [paired_test(df, a, m, metric) for a in NEW_METHODS for m in BASELINES
           for metric in ("recall@10", "ndcg@10")]

    metric_cols = [c for c in df.columns if c not in ("method", "bucket")]
    overall = df.groupby("method")[metric_cols].mean().assign(bucket="all")
    overall["n"] = df.groupby("method").size()
    by_b = df.groupby(["method", "bucket"])[metric_cols].mean().reset_index(level="bucket")
    by_b["n"] = df.groupby(["method", "bucket"]).size().values
    result = pd.concat([overall, by_b]).reset_index().round(4)
    order = {"all": 0, "cold": 1, "sparse": 2, "warm": 3}
    result = result.sort_values(["bucket", "method"], key=lambda s: s.map(order) if s.name == "bucket" else s)

    report_dir = Path(report_dir); report_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(report_dir / "metrics.csv", index=False)
    meta = {"train_until": T, "test_years": [T + 1, T + test_years], "min_author_papers": min_papers,
            "universe_authors": len(authors), "train_edges": int(A.nnz // 2),
            "authors_with_truth": int(len(has_truth)), "queries": int(len(queries)),
            "buckets": df[df["method"] == "content"]["bucket"].value_counts().to_dict(),
            "hybrid_rw": {"beta": C.HY_BETA, "seeds": C.HY_SEEDS, "deg0": C.HY_DEG0,
                          "half_life": C.TIME_HALF_LIFE, "active_years": C.ACTIVE_YEARS,
                          "active_authors_share": round(float(active.mean()), 4),
                          # share of the real new co-authors that the activity filter keeps (should be ~1)
                          "true_new_coauthors_kept_by_filter": round(kept / max(total, 1), 4)},
            "significance": sig,
            "minutes": round((time.time() - t0) / 60, 1)}
    (report_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2))

    show = result.pivot(index="method", columns="bucket", values="recall@10")
    print("\nRecall@10 by method and bucket:\n" + show.to_string())
    print(f"\nhybrid_rw activity filter: {active.mean():.1%} of authors are active and "
          f"{kept / max(total, 1):.1%} of the true new co-authors are kept")
    print("\nNew methods vs earlier methods (paired over the same authors):")
    for t in sig:
        print(f"  {t['a']:<9} {t['metric']:<10} vs {t['b']:<9} {t['mean_a']:.4f} vs {t['mean_b']:.4f} "
              f"({t['relative_gain_pct']:+.1f}%)  95% CI of diff {t['ci95']}  Wilcoxon p={t['wilcoxon_p']:.2g}")
    print(f"\nSaved {report_dir / 'metrics.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T", type=int, default=None, help="last training year (default: last year - test years)")
    ap.add_argument("--test-years", type=int, default=C.TEST_YEARS)
    ap.add_argument("--min-papers", type=int, default=C.MIN_AUTHOR_PAPERS)
    ap.add_argument("--n-queries", type=int, default=C.N_QUERIES)
    ap.add_argument("--data", default=str(C.DATA_DIR), help="folder with prep output")
    a = ap.parse_args()
    main(a.T, a.test_years, a.min_papers, a.n_queries, data_dir=a.data)