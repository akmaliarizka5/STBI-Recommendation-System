"""
Step 1 - Stream the arXiv snapshot and keep only Computer Science papers.

Reads only: id, title, abstract, categories, versions, authors_parsed (see config.FIELDS_USED).

Outputs (data/):
  papers.parquet        paper_id, title, abstract, categories, primary_cat, year, n_authors
  authorship.parquet    paper_id, author_id, year
  author_names.parquet  author_id, display_name

Usage:
  python src/prep.py --src /content/archive.zip
  python src/prep.py --src /content/archive.zip --max-papers 20000     # quick test run
"""
import argparse, io, json, re, sys, unicodedata, zipfile
from collections import Counter, defaultdict
from datetime import datetime

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


def open_snapshot(path):
    """Open the JSON Lines snapshot: raw .json, or the .json inside archive.zip (no extraction)."""
    path = str(path)
    if path.endswith(".zip"):
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.lower().endswith(".json"))
        return io.TextIOWrapper(zf.open(name), encoding="utf-8")
    return open(path, encoding="utf-8")


def _ascii(s):
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c))


def author_key(parsed):
    """authors_parsed entry -> id. ['Wang', 'Yi', ''] -> 'wang_yi' (last name + first given name).
    Heuristic: two people with the same name are merged (no true author disambiguation)."""
    if not parsed:
        return None
    last = re.sub(r"[^a-z]", "", _ascii(parsed[0]).lower())
    first = re.sub(r"[^a-z ]", " ", _ascii(parsed[1] if len(parsed) > 1 else "").lower()).split()
    if not last:
        return None
    return f"{last}_{first[0]}" if first else last


def display_name(parsed):
    first = (parsed[1] if len(parsed) > 1 else "").strip()
    return f"{first} {parsed[0].strip()}".strip()


def v1_year(versions):
    """Year of the first version, e.g. 'Mon, 2 Apr 2007 19:18:42 GMT' -> 2007."""
    try:
        return datetime.strptime(versions[0]["created"], "%a, %d %b %Y %H:%M:%S %Z").year
    except Exception:
        return None


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


def main(src, out=C.DATA_DIR, prefixes=C.CATEGORY_PREFIX, max_papers=None):
    papers, authorship = [], []
    names = defaultdict(Counter)
    seen = kept = 0
    with open_snapshot(src) as f:
        for line in f:
            seen += 1
            raw = json.loads(line)
            p = {k: raw.get(k) for k in C.FIELDS_USED}          # drop every field we do not use
            categories = (p["categories"] or "").split()
            if not categories or not categories[0].startswith(tuple(prefixes)):
                continue
            parsed = p["authors_parsed"] or []
            keys = list(dict.fromkeys(k for k in (author_key(a) for a in parsed) if k))
            abstract = clean(p["abstract"])
            year = v1_year(p["versions"] or [])
            if (not keys or len(keys) > C.MAX_AUTHORS_PER_PAPER or year is None
                    or len(abstract.split()) < C.MIN_ABSTRACT_WORDS):
                continue
            pid = p["id"]
            papers.append({"paper_id": pid, "title": clean(p["title"]), "abstract": abstract,
                           "categories": " ".join(categories), "primary_cat": categories[0],
                           "year": year, "n_authors": len(keys)})
            for a in parsed:
                k = author_key(a)
                if k:
                    names[k][display_name(a)] += 1
            authorship.extend({"paper_id": pid, "author_id": k, "year": year} for k in keys)
            kept += 1
            if kept % 100_000 == 0:
                print(f"  kept {kept:,} CS papers (read {seen:,} lines)", flush=True)
            if max_papers and kept >= max_papers:
                break

    out = __import__("pathlib").Path(out)
    out.mkdir(parents=True, exist_ok=True)
    papers = pd.DataFrame(papers)
    authorship = pd.DataFrame(authorship)
    author_names = pd.DataFrame({"author_id": list(names),
                                 "display_name": [c.most_common(1)[0][0] for c in names.values()]})
    papers.to_parquet(out / "papers.parquet", index=False)
    authorship.to_parquet(out / "authorship.parquet", index=False)
    author_names.to_parquet(out / "author_names.parquet", index=False)

    print(f"\nRead {seen:,} lines -> kept {len(papers):,} CS papers, "
          f"{authorship['author_id'].nunique():,} authors, {len(authorship):,} authorship rows")
    print("Papers per year:\n" + papers["year"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="archive.zip or arxiv-metadata-oai-snapshot.json")
    ap.add_argument("--out", default=str(C.DATA_DIR))
    ap.add_argument("--prefixes", nargs="+", default=list(C.CATEGORY_PREFIX))
    ap.add_argument("--max-papers", type=int, default=None, help="stop early (for testing)")
    a = ap.parse_args()
    main(a.src, a.out, a.prefixes, a.max_papers)
