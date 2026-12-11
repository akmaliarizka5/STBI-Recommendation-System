"""
Tune Hybrid RWR (hybrid_rw) on a VALIDATION split. Hybrid RWR = graph_rw (same RW_ALPHA / RW_STEPS from
config.py) plus three changes, tuned one after the other so the effect of each one is visible:

  stage 1  time-decayed edges   TIME_HALF_LIFE   (None = plain shared-paper counts, as graph_rw)
  stage 2  activity filter      ACTIVE_YEARS     (None = every author can be recommended, as graph_rw)
  stage 3  content seeds        HY_BETA, HY_SEEDS, HY_DEG0   (beta = 0 = no content, as graph_rw)

Each stage keeps the best value of the stages before it. The first row is graph_rw itself (reference),
so the table reads as an ablation: how much each change adds on top of plain RWR. If a change does not
help, its "off" value (None / beta 0) wins and Hybrid RWR simply does not use it.

Same split as tune_graph.py, so the final test years of evaluate.py are never used for tuning:
  evaluate.py (final report):  train <= T            test T+1 .. T+N
  tune_hybrid.py (tuning):     train <= T-N          valid T-N+1 .. T

Output: reports/hybrid_tuning.csv (one row per setting, in the order tried). graph_tuning.csv is not touched.
With --write-config the best values are also written into src/config.py (used by the Colab notebook).

Usage:
  python src/tune_hybrid.py --data /content/drive/MyDrive/.../coauthor-data
  python src/tune_hybrid.py --data ... --half-lives 2 4 8 --active 2 3 5 --betas 0.05 0.1 0.2 --n-queries 500
  python src/tune_hybrid.py --data ... --write-config     # also put the best values into src/config.py
"""
import argparse, re, sys, time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from evaluate import bucket, ranking_metrics
from models import author_paper_matrix, build_adjacency, fit_all, time_weighted_adjacency

OFF = 0   # on the command line, 0 means "off" (None) for --half-lives and --active


def write_config(values, path=Path(__file__).resolve().parent / "config.py"):
    """Replace the value of NAME = ... lines in config.py, keeping each line's comment."""
    text = path.read_text(encoding="utf-8")
    for name, value in values.items():
        pattern = re.compile(rf"^({name}\s*=\s*)(\S+)", re.M)
        assert len(pattern.findall(text)) == 1, f"{name} not found exactly once in {path}"
        text = pattern.sub(lambda m: m.group(1) + repr(value), text)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote the best values into {path}")


def main(data_dir, T=None, test_years=C.TEST_YEARS, min_papers=C.MIN_AUTHOR_PAPERS, n_queries=1000,
         half_lives=(None, 2.0, 4.0, 8.0), actives=(None, 2, 3, 5), betas=(0.0, 0.05, 0.1, 0.2),
         seeds=(20,), deg0s=(4, 10_000), report_dir=C.REPORT_DIR, k=10, update_config=False):
    papers = pd.read_parquet(Path(data_dir) / "papers.parquet")
    au = pd.read_parquet(Path(data_dir) / "authorship.parquet")
    final_T = int(au["year"].max()) - test_years
    T = T or final_T - test_years
    print(f"Tuning split -> train: year <= {T} | valid: {T + 1}-{T + test_years} "
          f"(final test years {final_T + 1}-{final_T + test_years} are not used)")

    train = au[au["year"] <= T]
    valid = au[(au["year"] > T) & (au["year"] <= T + test_years)]
    _, rec, parts = fit_all(papers, train, min_papers, C)
    aidx, A, X = parts["aidx"], parts["A"], parts["X"]
    years = parts["papers"]["year"].to_numpy()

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

    rows, edges = [], {}

    def run(stage, method, hl, active, beta, n_seeds, deg0):
        t0 = time.time()
        if hl and hl not in edges:
            edges.clear()                                    # keep one decayed matrix in memory
            edges[hl] = time_weighted_adjacency(X, years, parts["ref_year"], hl)
        rec.set_time_edges(edges[hl] if hl else None)
        rec.active_years = active
        rec.hy_beta, rec.hy_seeds, rec.hy_deg0 = beta, n_seeds, deg0
        per = []
        for i in queries:
            relevant = set(new.indices[new.indptr[i]:new.indptr[i + 1]])
            top, _ = rec.recommend(i, method, max(C.KS))
            per.append({"bucket": bucket(int(rec.degree[i])), **ranking_metrics(list(top), relevant, C.KS)})
        df = pd.DataFrame(per)
        row = {"stage": stage, "method": method, "half_life": hl, "active_years": active, "beta": beta,
               "seeds": n_seeds, "deg0": deg0, **df.drop(columns="bucket").mean()}
        for b, g in df.groupby("bucket"):
            row[f"recall@{k}_{b}"] = g[f"recall@{k}"].mean()
        rows.append(row)
        print(f"  [{stage}] {method:9s} half_life={str(hl):4s} active={str(active):4s} beta={beta:<4} "
              f"seeds={n_seeds} deg0={deg0:<5} -> recall@{k}={row[f'recall@{k}']:.4f}  "
              f"recall@20={row['recall@20']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        return row[f"recall@{k}"]

    def best_of(results):
        return max(results, key=results.get)

    run("reference", "graph_rw", None, None, 0.0, C.HY_SEEDS, C.HY_DEG0)
    hl = best_of({h: run("1 time decay", "hybrid_rw", h, None, 0.0, C.HY_SEEDS, C.HY_DEG0) for h in half_lives})
    act = best_of({a: run("2 activity", "hybrid_rw", hl, a, 0.0, C.HY_SEEDS, C.HY_DEG0) for a in actives})
    content = {(b, s, d): run("3 content", "hybrid_rw", hl, act, b, s, d)
               for b, s, d in product(betas, seeds, deg0s) if b > 0 or (s, d) == (seeds[0], deg0s[0])}
    beta, n_seeds, deg0 = best_of(content)

    out = pd.DataFrame(rows).round(4)
    report_dir = Path(report_dir); report_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(report_dir / "hybrid_tuning.csv", index=False)
    ref = out[f"recall@{k}"].iloc[0]
    best = content[(beta, n_seeds, deg0)]
    print(f"\nBest Hybrid RWR: TIME_HALF_LIFE = {hl}, ACTIVE_YEARS = {act}, HY_BETA = {beta}, "
          f"HY_SEEDS = {n_seeds}, HY_DEG0 = {deg0}  ->  recall@{k} {best:.4f} (graph_rw: {ref:.4f})")
    if update_config:
        write_config({"TIME_HALF_LIFE": None if hl is None else float(hl),
                      "ACTIVE_YEARS": None if act is None else int(act), "HY_BETA": float(beta),
                      "HY_SEEDS": int(n_seeds), "HY_DEG0": int(deg0)})
    else:
        print("-> put these values in src/config.py (or rerun with --write-config), then run evaluate.py.")
    print(f"Saved {report_dir / 'hybrid_tuning.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(C.DATA_DIR), help="folder with prep output")
    ap.add_argument("--T", type=int, default=None, help="last TRAINING year of the tuning split")
    ap.add_argument("--test-years", type=int, default=C.TEST_YEARS)
    ap.add_argument("--min-papers", type=int, default=C.MIN_AUTHOR_PAPERS)
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--half-lives", type=float, nargs="+", default=[OFF, 2.0, 4.0, 8.0], help="0 = off")
    ap.add_argument("--active", type=int, nargs="+", default=[OFF, 2, 3, 5], help="0 = off")
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[20])
    ap.add_argument("--deg0s", type=int, nargs="+", default=[4, 10_000], help="10000 = same beta for everyone")
    ap.add_argument("--write-config", action="store_true", help="write the best values into src/config.py")
    a = ap.parse_args()
    main(a.data, a.T, a.test_years, a.min_papers, a.n_queries,
         tuple(h or None for h in a.half_lives), tuple(x or None for x in a.active),
         tuple(a.betas), tuple(a.seeds), tuple(a.deg0s), update_config=a.write_config)
