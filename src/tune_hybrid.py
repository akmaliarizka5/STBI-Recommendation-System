"""
Tune Hybrid RWR (hybrid_rw) on a VALIDATION split: how much restart mass goes to text-similar authors
(HY_BETA), to how many of them (HY_SEEDS), and up to how many co-authors an author gets the full
beta before it fades as HY_DEG0 / degree (HY_DEG0). The random walk itself keeps the graph_rw settings from
config.py (RW_ALPHA, RW_STEPS, RW_WEIGHTED, RW_DEGREE_NORM), so the ONLY difference from graph_rw is the
content-seeded restart. beta = 0 is exactly graph_rw and is reported as the reference row.

Same split as tune_graph.py, so the final test years of evaluate.py are never used for tuning:
  evaluate.py (final report):  train <= T            test T+1 .. T+N
  tune_hybrid.py (tuning):     train <= T-N          valid T-N+1 .. T

Output: reports/hybrid_tuning.csv (one row per setting, best first). reports/graph_tuning.csv is not touched.

Usage:
  python src/tune_hybrid.py --data /content/drive/MyDrive/.../coauthor-data
  python src/tune_hybrid.py --data ... --betas 0.1 0.2 0.3 0.5 --seeds 10 20 --deg0s 4 10 1000
"""
import argparse, sys, time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from evaluate import bucket, ranking_metrics
from models import author_paper_matrix, build_adjacency, fit_all


def main(data_dir, T=None, test_years=C.TEST_YEARS, min_papers=C.MIN_AUTHOR_PAPERS, n_queries=1000,
         betas=(0.05, 0.1, 0.2, 0.3, 0.5), seeds=(10, 20), deg0s=(4, 10, 10_000), report_dir=C.REPORT_DIR, k=10):
    papers = pd.read_parquet(Path(data_dir) / "papers.parquet")
    au = pd.read_parquet(Path(data_dir) / "authorship.parquet")
    final_T = int(au["year"].max()) - test_years
    T = T or final_T - test_years
    print(f"Tuning split -> train: year <= {T} | valid: {T + 1}-{T + test_years} "
          f"(final test years {final_T + 1}-{final_T + test_years} are not used)")

    train = au[au["year"] <= T]
    valid = au[(au["year"] > T) & (au["year"] <= T + test_years)]
    _, rec, parts = fit_all(papers, train, min_papers, C)
    aidx, A = parts["aidx"], parts["A"]

    va = valid[valid["author_id"].isin(aidx)]
    At = build_adjacency(author_paper_matrix(va, aidx, {p: i for i, p in enumerate(va["paper_id"].unique())}))
    At.data[:] = 1.0
    Ab = A.copy(); Ab.data[:] = 1.0
    new = (At - At.multiply(Ab)).tocsr()
    new.eliminate_zeros()

    has_truth = np.flatnonzero(np.diff(new.indptr) > 0)
    rng = np.random.default_rng(C.SEED)
    queries = has_truth if len(has_truth) <= n_queries else rng.choice(has_truth, n_queries, replace=False)
    print(f"  {len(queries):,} query authors")
    if len(queries) == 0:
        sys.exit("No new co-author pairs in the validation window. Use more data or an earlier --T.")

    rows = []
    settings = [("graph_rw", 0.0, None, None)] + [("hybrid_rw", b, s, d) for b, s, d in product(betas, seeds, deg0s)]
    for method, beta, n_seeds, deg0 in settings:
        t0 = time.time()
        rec.hy_beta, rec.hy_seeds, rec.hy_deg0 = beta, (n_seeds or C.HY_SEEDS), (deg0 or C.HY_DEG0)
        per = []
        for i in queries:
            relevant = set(new.indices[new.indptr[i]:new.indptr[i + 1]])
            top, _ = rec.recommend(i, method, max(C.KS))
            per.append({"bucket": bucket(int(rec.degree[i])), **ranking_metrics(list(top), relevant, C.KS)})
        df = pd.DataFrame(per)
        row = {"method": method, "beta": beta, "seeds": n_seeds, "deg0": deg0, **df.drop(columns="bucket").mean()}
        for b, g in df.groupby("bucket"):
            row[f"recall@{k}_{b}"] = g[f"recall@{k}"].mean()
        rows.append(row)
        print(f"  {method:9s} beta={beta:<4} seeds={str(n_seeds):4s} deg0={str(deg0):5s} -> recall@{k}={row[f'recall@{k}']:.4f}  "
              f"recall@20={row['recall@20']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows).sort_values(f"recall@{k}", ascending=False).round(4)
    report_dir = Path(report_dir); report_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(report_dir / "hybrid_tuning.csv", index=False)
    best = out[out["method"] == "hybrid_rw"].iloc[0]
    ref = out[out["method"] == "graph_rw"][f"recall@{k}"].iloc[0]
    print(f"\nBest Hybrid RWR: HY_BETA = {best['beta']}, HY_SEEDS = {int(best['seeds'])}, HY_DEG0 = {int(best['deg0'])}  ->  "
          f"recall@{k} {best[f'recall@{k}']:.4f} (graph_rw: {ref:.4f})")
    print("-> put these values in src/config.py, then run evaluate.py for the final numbers.")
    print(f"Saved {report_dir / 'hybrid_tuning.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(C.DATA_DIR), help="folder with prep output")
    ap.add_argument("--T", type=int, default=None, help="last TRAINING year of the tuning split")
    ap.add_argument("--test-years", type=int, default=C.TEST_YEARS)
    ap.add_argument("--min-papers", type=int, default=C.MIN_AUTHOR_PAPERS)
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--deg0s", type=int, nargs="+", default=[4, 10, 10_000], help="10000 = same beta for everyone")
    a = ap.parse_args()
    main(a.data, a.T, a.test_years, a.min_papers, a.n_queries, tuple(a.betas), tuple(a.seeds), tuple(a.deg0s))
