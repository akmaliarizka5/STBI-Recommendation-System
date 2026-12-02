"""
Step 2 - Offline evaluation with a temporal split (for the report, not for the website).

  train = papers with year <= T          (models are fitted on this only)
  test  = papers with year in (T, T+N]   (ground truth)

Ground truth for author a = people a co-authored with for the FIRST time in the test window
(both already in the training universe). Each model ranks all authors; we check whether those
new collaborators appear in the top K. Existing co-authors are never counted.

Primary metric: Recall@10. Also reported: NDCG@10, HitRate@10, Recall@20, MRR, per bucket:
  cold   = 0 co-authors in training      sparse = 1-4      warm = 5+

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

EVAL_METHODS = ("content", "cf", "graph", "graph_rw", "popularity")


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
    for i in queries:
        relevant = set(new.indices[new.indptr[i]:new.indptr[i + 1]])
        b = bucket(int(rec.degree[i]))
        for m in EVAL_METHODS:
            top, _ = rec.recommend(i, m, kmax)
            rows.append({"method": m, "bucket": b, **ranking_metrics(list(top), relevant, ks)})
    df = pd.DataFrame(rows)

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
            "minutes": round((time.time() - t0) / 60, 1)}
    (report_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2))

    show = result.pivot(index="method", columns="bucket", values="recall@10")
    print("\nRecall@10 by method and bucket:\n" + show.to_string())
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