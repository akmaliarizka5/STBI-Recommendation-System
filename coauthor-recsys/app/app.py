"""
Streamlit website - CS co-author recommender.
Run locally:   streamlit run app/app.py
Deploy:        Streamlit Community Cloud, main file = app/app.py
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import Recommender  # noqa: E402

ART, REPORTS = ROOT / "artifacts", ROOT / "reports"
METHODS = {
    "Content-based (baseline)": ("content", "Similar research text: cosine similarity of TF-IDF/SVD vectors "
                                            "built from titles and abstracts."),
    "Collaborative filtering": ("cf", "Similar collaboration patterns: PureSVD latent factors of the "
                                      "co-authorship matrix."),
    "Graph-based": ("graph", "Shared co-authors: Adamic-Adar score, where rarely-connected shared "
                             "co-authors count more."),
}

st.set_page_config(page_title="CS Co-author Recommender", page_icon="🤝", layout="wide")


@st.cache_resource(show_spinner="Loading the recommender ...")
def load():
    authors = pd.read_parquet(ART / "authors.parquet")
    recent = pd.read_parquet(ART / "recent_papers.parquet")
    rec = Recommender(sp.load_npz(ART / "adjacency.npz"),
                      np.load(ART / "content_emb.npy").astype(np.float32),
                      np.load(ART / "cf_factors.npy").astype(np.float32),
                      authors["n_papers"].to_numpy())
    authors["search"] = (authors["display_name"] + " " + authors["author_id"]).str.lower()
    meta = json.loads((ART / "meta.json").read_text())
    return authors, recent, rec, meta


def explain(rec, authors, i, j, method):
    shared = rec.shared_coauthors(i, j)
    if method == "graph" or (method == "cf" and len(shared)):
        names = authors["display_name"].to_numpy()[shared[:3]]
        more = f" (+{len(shared) - 3})" if len(shared) > 3 else ""
        return f"Shared co-authors: {', '.join(names)}{more}"
    if method == "cf":
        return "Works with people who collaborate like your network"
    cats = set(str(authors.at[i, "top_cats"]).split(", ")) & set(str(authors.at[j, "top_cats"]).split(", "))
    return f"Shared topics: {', '.join(sorted(cats))}" if cats else "Similar title/abstract vocabulary"


def rec_table(rec, authors, i, method, k):
    top, sc = rec.recommend(i, method, k)
    return pd.DataFrame({
        "Rank": np.arange(1, len(top) + 1),
        "Author": authors["display_name"].to_numpy()[top],
        "Score": np.round(sc, 4),
        "Papers": authors["n_papers"].to_numpy()[top],
        "Topics": authors["top_cats"].to_numpy()[top],
        "Why": [explain(rec, authors, i, j, method) for j in top],
    }), top


if not (ART / "meta.json").exists():
    st.error("No model files found in `artifacts/`. Run `python src/build_index.py` first and commit the folder.")
    st.stop()

authors, recent, rec, meta = load()

# ------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About")
    st.write("Recommends **new collaborators** for Computer Science authors on arXiv, "
             "using three different signals.")
    for label, (_, desc) in METHODS.items():
        st.markdown(f"**{label}**  \n{desc}")
    k = st.slider("Number of recommendations", 5, 20, 10)
    st.caption(f"{meta['n_authors']:,} authors · {meta['n_papers']:,} papers · "
               f"{meta['years'][0]}-{meta['years'][1]} · authors with ≥{meta['min_author_papers']} papers · "
               f"built {meta['built_at']}")

st.title("🤝 CS Co-author Recommender")
st.caption("Find researchers you have not worked with yet, based on arXiv Computer Science papers.")

query = st.text_input("Search an author by name", placeholder="e.g. Christopher Manning")
if not query.strip():
    st.info("Type a name to start. Tip: search by last name if the full name gives no match.")
    st.stop()

matches = authors[authors["search"].str.contains(query.strip().lower(), regex=False)]
if matches.empty:
    st.warning("No author found. Only authors with "
               f"{meta['min_author_papers']}+ CS papers are included.")
    st.stop()
matches = matches.nlargest(50, "n_papers")
i = st.selectbox(f"{len(matches)} match(es), pick one", matches["idx"].tolist(),
                 format_func=lambda x: f"{authors.at[x, 'display_name']}  ·  "
                                       f"{authors.at[x, 'n_papers']} papers  ·  {authors.at[x, 'top_cats']}")

# ------------------------------------------------------------------------------------ profile
a = authors.loc[i]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Papers", int(a["n_papers"]))
c2.metric("Co-authors", int(rec.degree[i]))
c3.metric("Active", f"{int(a['first_year'])}-{int(a['last_year'])}")
c4.metric("Main topics", a["top_cats"].split(", ")[0])
with st.expander("Recent papers"):
    for _, p in recent[recent["idx"] == i].iterrows():
        st.markdown(f"- [{p['title']}](https://arxiv.org/abs/{p['paper_id']}) ({p['year']})")

# ------------------------------------------------------------------------------------ results
tabs = st.tabs(list(METHODS) + ["Compare", "Evaluation"])
tops = {}
for tab, (label, (method, desc)) in zip(tabs, METHODS.items()):
    with tab:
        st.caption(desc)
        table, top = rec_table(rec, authors, i, method, k)
        tops[label] = top
        if table.empty:
            st.info("No recommendation: this method has no evidence for this author "
                    "(e.g. graph-based needs at least one co-author).")
        else:
            st.dataframe(table, hide_index=True)

with tabs[3]:
    st.caption("How much do the three methods agree for this author?")
    labels = list(METHODS)
    union = pd.unique(np.concatenate([tops[l] for l in labels])) if any(len(tops[l]) for l in labels) else []
    if len(union):
        cmp = pd.DataFrame({"Author": authors["display_name"].to_numpy()[union]})
        for l in labels:
            cmp[l.split(" (")[0]] = ["✅" if j in set(tops[l]) else "" for j in union]
        cmp["Methods agreeing"] = (cmp.iloc[:, 1:] == "✅").sum(axis=1)
        st.dataframe(cmp.sort_values("Methods agreeing", ascending=False), hide_index=True)
    else:
        st.info("No recommendations to compare.")

with tabs[4]:
    f = REPORTS / "metrics.csv"
    if f.exists():
        m = pd.read_csv(f)
        ev = json.loads((REPORTS / "eval_meta.json").read_text()) if (REPORTS / "eval_meta.json").exists() else {}
        if ev:
            st.caption(f"Temporal split: trained on papers up to {ev['train_until']}, tested on new "
                       f"collaborations in {ev['test_years'][0]}-{ev['test_years'][1]} "
                       f"({ev['queries']:,} query authors).")
        st.subheader("Recall@10 (primary metric)")
        st.bar_chart(m.pivot(index="bucket", columns="method", values="recall@10"))
        st.dataframe(m, hide_index=True)
        st.caption("Recall@10 = share of an author's real new collaborators that appear in the top 10. "
                   "cold = no co-authors in training, sparse = 1-4, warm = 5+.")
    else:
        st.info("Run `python src/evaluate.py` and commit `reports/` to show results here.")
