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
import config as C  # noqa: E402

ART, REPORTS = ROOT / "artifacts", ROOT / "reports"
MIN_REL_SCORE = 0.05   # hide candidates scoring below 5% of the author's best match (near-zero noise)
METHODS = {
    "Content-based (baseline)": ("content", "Similar research text: cosine similarity of TF-IDF/SVD vectors "
                                            "built from titles and abstracts."),
    "Collaborative filtering": ("cf", "Authors like you work with them: user-based kNN, finding the "
                                      "50 authors whose co-author lists are most similar to yours."),
    "Graph-based": ("graph", "Shared co-authors: Adamic-Adar score, where rarely-connected shared "
                             "co-authors count more."),
    "Graph-based (random walk)": ("graph_rw", "Random walk with restart: a walker starts at you, moves along "
                                              "co-authorship links and often jumps back to you; authors it visits "
                                              "most are recommended. Reaches people 3+ steps away."),
}

# arXiv only stores the codes; names from the official arXiv Computer Science taxonomy
CS_CATEGORIES = {
    "cs.AI": "Artificial Intelligence", "cs.AR": "Hardware Architecture", "cs.CC": "Computational Complexity",
    "cs.CE": "Computational Engineering, Finance, and Science", "cs.CG": "Computational Geometry",
    "cs.CL": "Computation and Language", "cs.CR": "Cryptography and Security",
    "cs.CV": "Computer Vision and Pattern Recognition", "cs.CY": "Computers and Society", "cs.DB": "Databases",
    "cs.DC": "Distributed, Parallel, and Cluster Computing", "cs.DL": "Digital Libraries",
    "cs.DM": "Discrete Mathematics", "cs.DS": "Data Structures and Algorithms", "cs.ET": "Emerging Technologies",
    "cs.FL": "Formal Languages and Automata Theory", "cs.GL": "General Literature", "cs.GR": "Graphics",
    "cs.GT": "Computer Science and Game Theory", "cs.HC": "Human-Computer Interaction",
    "cs.IR": "Information Retrieval", "cs.IT": "Information Theory", "cs.LG": "Machine Learning",
    "cs.LO": "Logic in Computer Science", "cs.MA": "Multiagent Systems", "cs.MM": "Multimedia",
    "cs.MS": "Mathematical Software", "cs.NA": "Numerical Analysis", "cs.NE": "Neural and Evolutionary Computing",
    "cs.NI": "Networking and Internet Architecture", "cs.OH": "Other Computer Science",
    "cs.OS": "Operating Systems", "cs.PF": "Performance", "cs.PL": "Programming Languages", "cs.RO": "Robotics",
    "cs.SC": "Symbolic Computation", "cs.SD": "Sound", "cs.SE": "Software Engineering",
    "cs.SI": "Social and Information Networks", "cs.SY": "Systems and Control",
}


def topic_names(codes):
    return ", ".join(CS_CATEGORIES.get(c, c) for c in str(codes).split(", "))


st.set_page_config(page_title="CS Co-author Recommender", page_icon="🤝", layout="wide")


@st.cache_resource(show_spinner="Loading the recommender ...")
def load():
    authors = pd.read_parquet(ART / "authors.parquet")
    recent = pd.read_parquet(ART / "recent_papers.parquet")
    if (ART / "paper_text.parquet").exists():
        recent = recent.merge(pd.read_parquet(ART / "paper_text.parquet"), on="paper_id", how="left")
    recent["abstract"] = recent["abstract"] if "abstract" in recent else ""   # artifacts built before abstracts
    meta = json.loads((ART / "meta.json").read_text())
    rec = Recommender(sp.load_npz(ART / "adjacency.npz"),
                      np.load(ART / "content_emb.npy").astype(np.float32),
                      authors["n_papers"].to_numpy(), meta.get("cf_neighbors", 50),
                      C.RW_ALPHA, C.RW_STEPS, C.RW_WEIGHTED, C.RW_DEGREE_NORM)
    authors["search"] = (authors["display_name"] + " " + authors["author_id"]).str.lower()
    return authors, recent, rec, meta


def explain(rec, authors, i, j, method):
    shared = rec.shared_coauthors(i, j)
    if method == "graph_rw" and not len(shared):
        return "Reached through longer paths in the co-author network (3+ steps)"
    if method in ("graph", "graph_rw") or (method == "cf" and len(shared)):
        names = authors["display_name"].to_numpy()[shared[:3]]
        more = f" (+{len(shared) - 3})" if len(shared) > 3 else ""
        return f"Shared co-authors: {', '.join(names)}{more}"
    if method == "cf":
        return "Co-author of authors whose collaborators overlap with yours"
    cats = set(str(authors.at[i, "top_cats"]).split(", ")) & set(str(authors.at[j, "top_cats"]).split(", "))
    return f"Shared topics: {topic_names(', '.join(sorted(cats)))}" if cats else "Similar title/abstract vocabulary"


def _q(text):
    return str(text).replace('"', "'")


def path_to(rec, i, j):
    """One short path from author i to candidate j: [i, z, j] (shared co-author) or [i, z, y, j] (3 steps)."""
    shared = rec.shared_coauthors(i, j)
    if len(shared):
        return [i, shared[np.argmax(rec.aa_w[shared])], j]          # the most informative shared co-author
    nb_i = rec.neighbors(i)
    for y in rec.neighbors(j):
        z = np.intersect1d(nb_i, rec.neighbors(y), assume_unique=True)
        if len(z):
            return [i, z[0], y, j]
    return [i, j]


def network_dot(rec, authors, i, top, method, n_show=5):
    """Graphviz picture: you (purple) -> co-authors on the way (amber) -> recommended authors (green)."""
    names = authors["display_name"].to_numpy()
    lines = ["graph G {", 'rankdir=LR; bgcolor="transparent"; nodesep=0.25;',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#B4B2A9"];',
             'edge [color="#888780"];',
             f'"n{i}" [label="{_q(names[i])}\\n(you)", fillcolor="#CECBF6"];']
    seen, edges = {i}, set()
    for j in top[:n_show]:
        if method == "graph":
            hops = [[i, z, j] for z in rec.shared_coauthors(i, j)[:3]]
        else:
            hops = [path_to(rec, i, j)]
        for path in hops:
            for v in path[1:]:
                if v in seen:
                    continue
                seen.add(v)
                if v == j or v in top[:n_show]:
                    lines.append(f'"n{v}" [label="{_q(names[v])}", fillcolor="#9FE1CB"];')
                else:
                    lines.append(f'"n{v}" [label="{_q(names[v])}\\n{int(rec.degree[v])} co-authors", '
                                 f'fillcolor="#FAC775"];')
            for a, b in zip(path, path[1:]):
                if (a, b) not in edges:
                    edges.add((a, b))
                    lines.append(f'"n{a}" -- "n{b}";')
    lines.append("}")
    return "\n".join(lines)


def show_papers(recent, j):
    for _, p in recent[recent["idx"] == j].iterrows():
        st.markdown(f"**[{p['title']}](https://arxiv.org/abs/{p['paper_id']})** ({p['year']})")
        if pd.notna(p["abstract"]) and p["abstract"]:
            st.caption(p["abstract"])


def rec_table(rec, authors, i, method, k):
    top, sc = rec.recommend(i, method, k, min_rel=MIN_REL_SCORE)
    return pd.DataFrame({
        "Rank": np.arange(1, len(top) + 1),
        "Author": authors["display_name"].to_numpy()[top],
        "Score": np.round(sc, 4),
        "Papers": authors["n_papers"].to_numpy()[top],
        "Topics": [topic_names(c) for c in authors["top_cats"].to_numpy()[top]],
        "Why": [explain(rec, authors, i, j, method) for j in top],
    }), top


if not (ART / "meta.json").exists():
    st.error("No model files found in `artifacts/`. Run `python src/build_index.py` first and commit the folder.")
    st.stop()

authors, recent, rec, meta = load()

# ------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    page = st.radio("Menu", ["Recommender", "About"])
    if page == "Recommender":
        k = st.slider("Number of recommendations", 5, 20, 10)

if page == "About":
    st.title("About")
    st.write("This website recommends **new collaborators** for Computer Science authors on arXiv: "
             "people an author has not published with yet. Three methods use three different signals.")
    for label, (_, desc) in METHODS.items():
        st.markdown(f"**{label}**: {desc}")
    st.subheader("Data")
    st.write(f"arXiv dataset (Cornell University, Kaggle), primary category `cs.*` only: "
             f"{meta['n_authors']:,} authors with at least {meta['min_author_papers']} papers, "
             f"{meta['n_papers']:,} papers, {meta['years'][0]}-{meta['years'][1]}. Built {meta['built_at']}.")
    st.write("Ranking uses titles, abstracts and author lists. Categories, submission dates and arXiv IDs "
             "are used for filtering, display and the evaluation split.")
    st.subheader("arXiv Computer Science categories")
    st.dataframe(pd.DataFrame(CS_CATEGORIES.items(), columns=["Code", "Category"]), hide_index=True)
    st.stop()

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
                                       f"{authors.at[x, 'n_papers']} papers  ·  {topic_names(authors.at[x, 'top_cats'])}")

# ------------------------------------------------------------------------------------ profile
a = authors.loc[i]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Papers", int(a["n_papers"]))
c2.metric("Co-authors", int(rec.degree[i]))
c3.metric("Active", f"{int(a['first_year'])}-{int(a['last_year'])}")
c4.metric("Main topic", a["top_cats"].split(", ")[0])
st.caption(f"Topics: {topic_names(a['top_cats'])}")
with st.expander("Recent papers"):
    show_papers(recent, i)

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
            if len(top) < k:
                st.caption(f"Showing {len(top)} of {k}: the other candidates scored below "
                           f"{MIN_REL_SCORE:.0%} of the best match, so they are hidden as weak evidence.")
            j = st.selectbox("Preview a recommended author's recent papers", top, key=f"preview_{method}",
                             format_func=lambda x: f"{authors.at[x, 'display_name']}  ·  {topic_names(authors.at[x, 'top_cats'])}")
            show_papers(recent, j)
            if method in ("graph", "graph_rw"):
                with st.expander("Show the co-author network behind the top 5", expanded=True):
                    st.caption("Purple = you · Amber = co-authors on the way (fewer co-authors = stronger "
                               "signal) · Green = recommended authors."
                               + (" Each green author is linked through up to 3 shared co-authors."
                                  if method == "graph" else
                                  " One shortest path is shown per recommendation; 3-step paths are the ones "
                                  "Adamic-Adar cannot find."))
                    st.graphviz_chart(network_dot(rec, authors, i, top, method))

with tabs[len(METHODS)]:
    st.caption("How much do the methods agree for this author?")
    labels = list(METHODS)
    union = pd.unique(np.concatenate([tops[l] for l in labels])) if any(len(tops[l]) for l in labels) else []
    if len(union):
        cmp = pd.DataFrame({"Author": authors["display_name"].to_numpy()[union]})
        for l in labels:
            cmp[l.replace(" (baseline)", "")] = ["✅" if j in set(tops[l]) else "" for j in union]
        cmp["Methods agreeing"] = (cmp.iloc[:, 1:] == "✅").sum(axis=1)
        st.dataframe(cmp.sort_values("Methods agreeing", ascending=False), hide_index=True)
    else:
        st.info("No recommendations to compare.")

with tabs[len(METHODS) + 1]:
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