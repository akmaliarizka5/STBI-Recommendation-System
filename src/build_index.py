"""
Step 3 - Fit all models on ALL data (no split) and export what the website needs.

Outputs (artifacts/):
  authors.parquet        idx, author_id, display_name, n_papers, first_year, last_year, top_cats
  recent_papers.parquet  idx, paper_id, year               (3 latest papers per author)
  paper_text.parquet     paper_id, title, abstract         (abstract shortened, each paper once)
  adjacency.npz          author x author co-authorship (sparse, weight = shared papers)
  adjacency_time.npz     author x author time-decayed co-authorship (Hybrid RWR; only if TIME_HALF_LIFE is set)
  content_emb.npy        author vectors, content-based   (float16)
  meta.json

Usage:
  python src/build_index.py
  python src/build_index.py --min-papers 5      # smaller files if GitHub / Streamlit limits are hit
"""
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from models import fit_all

ABSTRACT_CHARS = 300   # abstract preview length on the website


def main(min_papers=C.MIN_AUTHOR_PAPERS, data_dir=C.DATA_DIR, art_dir=C.ART_DIR):
    t0 = time.time()
    data_dir, art_dir = Path(data_dir), Path(art_dir)
    papers = pd.read_parquet(data_dir / "papers.parquet")
    au = pd.read_parquet(data_dir / "authorship.parquet")
    names = pd.read_parquet(data_dir / "author_names.parquet").set_index("author_id")["display_name"]

    authors, rec, parts = fit_all(papers, au, min_papers, C)
    aidx = parts["aidx"]

    au_u = au[au["author_id"].isin(aidx)].merge(
        papers[["paper_id", "primary_cat"]], on="paper_id", how="left")
    au_u["idx"] = au_u["author_id"].map(aidx)

    stats = au_u.groupby("idx").agg(n_papers=("paper_id", "nunique"),
                                    first_year=("year", "min"), last_year=("year", "max"))
    top_cats = au_u.groupby("idx")["primary_cat"].agg(
        lambda s: ", ".join(s.value_counts().index[:3]))
    adf = pd.DataFrame({"idx": np.arange(len(authors)), "author_id": authors})
    adf["display_name"] = adf["author_id"].map(names).fillna(adf["author_id"])
    adf = adf.join(stats, on="idx").join(top_cats.rename("top_cats"), on="idx")

    recent = (au_u.sort_values(["idx", "year"], ascending=[True, False])
              .groupby("idx").head(3)[["idx", "paper_id", "year"]])
    # each paper's text stored once (shared by its co-authors); abstract cut to keep files < 100 MB
    text = papers.loc[papers["paper_id"].isin(set(recent["paper_id"])), ["paper_id", "title", "abstract"]].copy()
    long = text["abstract"].str.len() > ABSTRACT_CHARS
    text["abstract"] = text["abstract"].str.slice(0, ABSTRACT_CHARS).where(~long, lambda s: s.str.rsplit(" ", n=1).str[0] + " …")

    art_dir.mkdir(parents=True, exist_ok=True)
    adf.to_parquet(art_dir / "authors.parquet", index=False)
    recent.to_parquet(art_dir / "recent_papers.parquet", index=False)
    text.to_parquet(art_dir / "paper_text.parquet", index=False)
    sp.save_npz(art_dir / "adjacency.npz", parts["A"].astype(np.float32), compressed=True)
    if parts["Wt"] is not None:
        sp.save_npz(art_dir / "adjacency_time.npz", parts["Wt"].astype(np.float32), compressed=True)
    elif (art_dir / "adjacency_time.npz").exists():
        (art_dir / "adjacency_time.npz").unlink()              # time decay switched off: do not load a stale one
    np.save(art_dir / "content_emb.npy", parts["E"].astype(np.float16))
    meta = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "n_authors": len(authors), "n_papers": int(len(parts["papers"])),
            "n_edges": int(parts["A"].nnz // 2), "min_author_papers": min_papers,
            "years": [int(au["year"].min()), int(au["year"].max())],
            "content_dim": int(parts["E"].shape[1]), "cf_neighbors": C.CF_NEIGHBORS,
            "ref_year": int(parts["ref_year"]), "time_half_life": C.TIME_HALF_LIFE,
            "active_years": C.ACTIVE_YEARS}
    (art_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print("\nArtifact sizes:")
    total, too_big = 0, []
    for f in sorted(art_dir.iterdir()):
        mb = f.stat().st_size / 1e6
        total += mb
        flag = "  <-- over GitHub limit!" if mb > C.GITHUB_FILE_LIMIT_MB else ""
        if flag:
            too_big.append(f.name)
        print(f"  {f.name:<24}{mb:8.1f} MB{flag}")
    print(f"  {'total':<24}{total:8.1f} MB")
    if too_big:
        print("\nSome files exceed GitHub's 100 MB limit -> rerun with a higher --min-papers.")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-papers", type=int, default=C.MIN_AUTHOR_PAPERS)
    ap.add_argument("--data", default=str(C.DATA_DIR), help="folder with prep output")
    a = ap.parse_args()
    main(a.min_papers, data_dir=a.data)