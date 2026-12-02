"""
Tune the random walk graph method (graph_rw) on a VALIDATION split and compare it with Adamic-Adar (graph).
Copy the best values into config.py, then run evaluate.py for the final numbers.

Why a separate split: choosing settings on the same test years that evaluate.py reports would make the
reported score too optimistic. So by default everything is shifted one window earlier:

  evaluate.py (final report):  train <= T            test T+1 .. T+N
  tune_graph.py (tuning):      train <= T-N          valid T-N+1 .. T     (final test years never used)

Only the graph is built here (no TF-IDF), so it is fast. Random walk is slower than Adamic-Adar
(about 10 sparse matrix-vector products per author), so the default is 1000 query authors.

Output: reports/graph_tuning.csv (one row per setting, best first)

Usage:
  python src/tune_graph.py --data /content/drive/MyDrive/.../coauthor-data
  python src/tune_graph.py --data ... --alphas 0.15 0.3 0.5 --norms 0 0.5 --n-queries 500
"""
import argparse, sys, time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from evaluate import bucket, ranking_metrics
from models import Recommender, author_paper_matrix, build_adjacency, select_authors


def main(data_dir, T=None, test_years=C.TEST_YEARS, min_papers=C.MIN_AUTHOR_PAPERS, n_queries=1000,
         alphas=(0.15, 0.3, 0.5), weighted=(False, True), norms=(0.0, 0.5), steps=C.RW_STEPS,
         report_dir=C.REPORT_DIR, k=10):
    au = pd.read_parquet(Path(data_dir) / "authorship.parquet")
    final_T = int(au["year"].max()) - test_years
    T = T or final_T - test_years
    print(f"Tuning split -> train: year <= {T} | valid: {T + 1}-{T + test_years} "
          f"(final test years {final_T + 1}-{final_T + test_years} are not used)")

    train = au[au["year"] <= T]
    valid = au[(au["year"] > T) & (au["year"] <= T + test_years)]
    authors = select_authors(train, min_papers)
    aidx = {a: i for i, a in enumerate(authors)}
    tr = train[train["author_id"].isin(aidx)]
    A = build_adjacency(author_paper_matrix(tr, aidx, {p: i for i, p in enumerate(tr["paper_id"].unique())}))

    va = valid[valid["author_id"].isin(aidx)]
    At = build_adjacency(author_paper_matrix(va, aidx, {p: i for i, p in enumerate(va["paper_id"].unique())}))
    At.data[:] = 1.0
    Ab = A.copy(); Ab.data[:] = 1.0
    new = (At - At.multiply(Ab)).tocsr()
    new.eliminate_zeros()

    has_truth = np.flatnonzero(np.diff(new.indptr) > 0)
    rng = np.random.default_rng(C.SEED)
    queries = has_truth if len(has_truth) <= n_queries else rng.choice(has_truth, n_queries, replace=False)
    print(f"  {len(authors):,} authors, {A.nnz // 2:,} edges, {len(queries):,} query authors")
    if len(queries) == 0:
        sys.exit("No new co-author pairs in the validation window. Use more data or an earlier --T.")

    n = len(authors)
    rec = Recommender(A, np.zeros((n, 1)), np.zeros(n), rw_steps=steps)
    settings = [("graph", None, None, None)] + [("graph_rw", a, w, d) for a, w, d in product(alphas, weighted, norms)]

    rows = []
    for method, alpha, w, d in settings:
        t0 = time.time()
        if method == "graph_rw":
            rec.rw_alpha, rec.rw_weighted, rec.rw_degree_norm = alpha, w, d
        per = []
        for i in queries:
            relevant = set(new.indices[new.indptr[i]:new.indptr[i + 1]])
            top, _ = rec.recommend(i, method, max(C.KS))
            per.append({"bucket": bucket(int(rec.degree[i])), **ranking_metrics(list(top), relevant, C.KS)})
        df = pd.DataFrame(per)
        row = {"method": method, "alpha": alpha, "weighted": w, "degree_norm": d,
               **df.drop(columns="bucket").mean()}
        for b, g in df.groupby("bucket"):
            row[f"recall@{k}_{b}"] = g[f"recall@{k}"].mean()
        rows.append(row)
        print(f"  {method:8s} alpha={str(alpha):4s} weighted={str(w):5s} degree_norm={str(d):4s} -> "
              f"recall@{k}={row[f'recall@{k}']:.4f}  recall@20={row['recall@20']:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows).sort_values(f"recall@{k}", ascending=False).round(4)
    report_dir = Path(report_dir); report_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(report_dir / "graph_tuning.csv", index=False)
    best = out[out["method"] == "graph_rw"].iloc[0]
    aa = out[out["method"] == "graph"][f"recall@{k}"].iloc[0]
    print(f"\nBest random walk: RW_ALPHA = {best['alpha']}, RW_WEIGHTED = {bool(best['weighted'])}, "
          f"RW_DEGREE_NORM = {best['degree_norm']}  ->  recall@{k} {best[f'recall@{k}']:.4f} "
          f"(Adamic-Adar: {aa:.4f})")
    print("-> put these values in src/config.py, then run evaluate.py for the final numbers.")
    print(f"Saved {report_dir / 'graph_tuning.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(C.DATA_DIR), help="folder with prep output")
    ap.add_argument("--T", type=int, default=None, help="last TRAINING year of the tuning split")
    ap.add_argument("--test-years", type=int, default=C.TEST_YEARS)
    ap.add_argument("--min-papers", type=int, default=C.MIN_AUTHOR_PAPERS)
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.15, 0.3, 0.5])
    ap.add_argument("--norms", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--steps", type=int, default=C.RW_STEPS)
    a = ap.parse_args()
    main(a.data, a.T, a.test_years, a.min_papers, a.n_queries, tuple(a.alphas),
         norms=tuple(a.norms), steps=a.steps)
