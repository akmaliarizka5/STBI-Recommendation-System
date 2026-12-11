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
MERGED_NAME_HINT = 300   # a "co-author" with more links than this is probably several people sharing one name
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
    "Hybrid RWR (content + graph)": ("hybrid_rw", "The same random walk with three changes: (1) when the walker "
                                                  "jumps back it sometimes lands on authors who write about the same "
                                                  "topics as you, so authors with few co-authors also explore the "
                                                  "networks of topically similar researchers; (2) recent "
                                                  "collaborations weigh more than old ones; (3) only authors who "
                                                  "published recently are recommended."),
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
    W_time = sp.load_npz(ART / "adjacency_time.npz") if (ART / "adjacency_time.npz").exists() else None
    rec = Recommender(sp.load_npz(ART / "adjacency.npz"),
                      np.load(ART / "content_emb.npy").astype(np.float32),
                      authors["n_papers"].to_numpy(), meta.get("cf_neighbors", 50),
                      C.RW_ALPHA, C.RW_STEPS, C.RW_WEIGHTED, C.RW_DEGREE_NORM, C.HY_BETA, C.HY_SEEDS, C.HY_DEG0,
                      W_time, authors["last_year"].to_numpy(), meta.get("ref_year", meta["years"][1]),
                      meta.get("active_years", C.ACTIVE_YEARS))
    authors["search"] = (authors["display_name"] + " " + authors["author_id"]).str.lower()
    return authors, recent, rec, meta


def explain_hybrid(rec, authors, i, j, seeds):
    """Why Hybrid RWR found j: a shared co-author, a topic match, or a co-author of a topic match."""
    names = authors["display_name"].to_numpy()
    shared = rec.shared_coauthors(i, j)
    if len(shared):
        more = f" (+{len(shared) - 3})" if len(shared) > 3 else ""
        return f"Shared co-authors: {', '.join(names[shared[:3]])}{more}"
    if j in set(seeds):
        return "Writes about very similar topics (text match)"
    via = np.intersect1d(seeds, rec.neighbors(j), assume_unique=True)
    if len(via):
        return f"Co-author of {names[via[0]]}, who writes about similar topics"
    return "Reached through longer paths in the co-author network"


def explain(rec, authors, i, j, method, seeds=None):
    if method == "hybrid_rw":
        return explain_hybrid(rec, authors, i, j, seeds if seeds is not None else rec.content_seeds(i)[0])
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


def aa_breakdown(rec, authors, i, j):
    """Adamic-Adar score of candidate j, split into the points each shared co-author contributes."""
    shared = np.asarray(rec.shared_coauthors(i, j))
    deg = rec.degree[shared].astype(int)
    pts = rec.aa_w[shared]
    order = np.argsort(-pts)
    return pd.DataFrame({
        "Shared co-author": authors["display_name"].to_numpy()[shared][order],
        "Their co-authors": deg[order],
        "Points = 1 / ln(co-authors)": np.round(pts[order], 4),
        "Note": ["very many co-authors: may be several people with the same name" if d > MERGED_NAME_HINT else ""
                 for d in deg[order]],
    })


def show_aa_details(rec, authors, i, j, table, top):
    """Explain where the Adamic-Adar score of the selected recommendation comes from."""
    bd = aa_breakdown(rec, authors, i, j)
    me, them = authors.at[i, "display_name"], authors.at[j, "display_name"]
    total = bd["Points = 1 / ln(co-authors)"].sum()
    st.markdown(f"**{them}** is linked to **{me}** through **{len(bd)} shared co-author(s)**. "
                f"Each one adds `1 / ln(number of their co-authors)` points, so a shared co-author who works with "
                f"few people adds more than a very well-connected one. Total: **{total:.4f}** = the score in the table.")
    st.dataframe(bd, hide_index=True, column_config={
        "Points = 1 / ln(co-authors)": st.column_config.ProgressColumn(
            format="%.4f", min_value=0.0, max_value=float(max(bd["Points = 1 / ln(co-authors)"].max(), 1e-9))),
    })
    st.caption("Reference: 2 co-authors → 1.44 points · 5 → 0.62 · 10 → 0.43 · 100 → 0.22 · 1,000 → 0.14")

    st.markdown("**All recommendations at a glance**: more shared co-authors does not always mean a higher "
                "score; what counts is how *rare* those shared co-authors are.")
    rows = []
    for r, jj in enumerate(top):
        b = aa_breakdown(rec, authors, i, jj)
        n = len(b)
        rows.append({"Rank": r + 1, "Author": authors.at[jj, "display_name"], "Shared co-authors": n,
                     "Score": float(table["Score"].iloc[r]),
                     "Points per shared co-author": round(float(table["Score"].iloc[r]) / n, 4) if n else 0.0,
                     "Rarest shared co-author": (f"{b['Shared co-author'].iloc[0]} ({b['Their co-authors'].iloc[0]})"
                                                 if n else "")})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def _step_probs(rec, u, vs):
    """Probability that the random walker at u steps next to each author in vs."""
    M = rec.W if rec.rw_weighted else rec.B
    row = M.getrow(u)
    total = row.sum()
    if total <= 0 or len(vs) == 0:
        return np.zeros(len(vs))
    return np.asarray(row[:, vs].todense()).ravel() / total


def rw_by_length(rec, i):
    """Score contribution of every walk length L, for all authors at once (one pass of the walk)."""
    a, T = rec.rw_alpha, rec.rw_steps
    PT = rec._transition_T(rec.rw_weighted)
    norm = np.maximum(rec.degree, 1).astype(np.float32) ** rec.rw_degree_norm if rec.rw_degree_norm > 0 else 1.0
    q = np.zeros(rec.n, np.float32); q[i] = 1.0
    out = {}
    for L in range(1, T + 1):
        q = PT @ q
        out[L] = (1 - a) ** L * (a if L < T else 1.0) * q / norm
    return out


def rw_breakdown(rec, i, j, n_paths=5, lengths=None):
    """Split the random walk score of j by path length, and list the strongest 2- and 3-step paths.

    The score is a sum over walk lengths L: alpha * (1 - alpha)^L * P^L[i, j] (the last length gets
    (1 - alpha)^T). So each path i -> ... -> j adds alpha * (1 - alpha)^L * (product of step probabilities).
    """
    a = rec.rw_alpha
    norm = float(max(rec.degree[j], 1)) ** rec.rw_degree_norm if rec.rw_degree_norm > 0 else 1.0
    lengths = lengths if lengths is not None else rw_by_length(rec, i)
    by_len = {L: float(v[j]) for L, v in lengths.items()}
    if n_paths == 0:
        return by_len, [], 0
    nb_i, nb_j = rec.neighbors(i), rec.neighbors(j)
    p_i = dict(zip(nb_i, _step_probs(rec, i, nb_i)))
    paths = []
    for z in nb_i:                                  # 2 steps: i -> z -> j
        if z in set(nb_j):
            paths.append(([i, z, j], a * (1 - a) ** 2 * p_i[z] * _step_probs(rec, z, [j])[0] / norm))
    nb_j_set = set(nb_j)
    for z in nb_i:                                  # 3 steps: i -> z -> y -> j
        ys = [y for y in rec.neighbors(z) if y in nb_j_set and y != i]
        if not ys:
            continue
        p_zy = _step_probs(rec, z, ys)
        for y, pzy in zip(ys, p_zy):
            paths.append(([i, z, y, j], a * (1 - a) ** 3 * p_i[z] * pzy * _step_probs(rec, y, [j])[0] / norm))
    paths.sort(key=lambda t: -t[1])
    return by_len, paths[:n_paths], len(paths)


def show_rw_details(rec, authors, i, j, table, top):
    """Explain the random walk score of the selected recommendation."""
    names = authors["display_name"].to_numpy()
    lengths = rw_by_length(rec, i)
    by_len, paths, n_paths = rw_breakdown(rec, i, j, lengths=lengths)
    score = sum(by_len.values())
    steps = 2 if by_len.get(2, 0) > 0 else 3 if by_len.get(3, 0) > 0 else "4+"
    aa = rec.scores(i, "graph").copy(); aa[i] = 0; aa[rec.neighbors(i)] = 0
    aa_rank = int((aa > aa[j]).sum()) + 1 if aa[j] > 0 else None
    st.markdown(f"A walker starts at **{names[i]}**. At every step it either jumps back home "
                f"(probability {rec.rw_alpha:.0%}) or moves to a random co-author"
                + (", preferring people it has written more papers with" if rec.rw_weighted else "")
                + f". It spends **{score:.3%}** of its time at **{names[j]}**: that is the score "
                f"({score:.4f}).")
    c1, c2, c3 = st.columns(3)
    c1.metric("Steps away", steps)
    c2.metric("Shared co-authors", len(rec.shared_coauthors(i, j)))
    c3.metric("Adamic-Adar rank", f"#{aa_rank}" if aa_rank else "not found",
              help="Where Adamic-Adar ranks this author. 'not found' = no shared co-author, so only "
                   "the random walk can reach them.")
    parts = pd.DataFrame({"Path length": ["2 steps (shared co-author)", "3 steps", "4+ steps"],
                          "Share of the score": [by_len.get(2, 0), by_len.get(3, 0),
                                                 sum(v for L, v in by_len.items() if L >= 4)]})
    parts["Share of the score"] = 100 * parts["Share of the score"] / score if score > 0 else 0.0
    st.markdown("**Where the score comes from**")
    st.dataframe(parts, hide_index=True, column_config={"Share of the score": st.column_config.ProgressColumn(
        format="%.1f%%", min_value=0.0, max_value=100.0)})
    if paths:
        st.markdown(f"**Strongest paths** (top {len(paths)} of {n_paths} paths with 2-3 steps)")
        st.dataframe(pd.DataFrame({
            "Path": [" → ".join(names[v] for v in pth) for pth, _ in paths],
            "Steps": [len(pth) - 1 for pth, _ in paths],
            "Share of the score": [100 * c / score for _, c in paths],
        }), hide_index=True, column_config={"Share of the score": st.column_config.ProgressColumn(
            format="%.1f%%", min_value=0.0, max_value=100.0)})
    st.caption("Shorter paths count much more: each extra step multiplies by (1 - restart probability), "
               "and a path through someone with many co-authors is split over all of them.")

    st.markdown("**All recommendations at a glance**")
    rows = []
    for r, jj in enumerate(top):
        bl, _, _ = rw_breakdown(rec, i, jj, n_paths=0, lengths=lengths)
        tot = sum(bl.values())
        rows.append({"Rank": r + 1, "Author": names[jj], "Score": float(table["Score"].iloc[r]),
                     "Steps away": str(2 if bl.get(2, 0) > 0 else 3 if bl.get(3, 0) > 0 else "4+"),
                     "From 2-step paths": round(100 * bl.get(2, 0) / tot, 1) if tot else 0.0,
                     "Adamic-Adar rank": (f"#{int((aa > aa[jj]).sum()) + 1}" if aa[jj] > 0 else "not found")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "From 2-step paths": st.column_config.NumberColumn(format="%.1f%%")})


def rec_table(rec, authors, i, method, k):
    top, sc = rec.recommend(i, method, k, min_rel=MIN_REL_SCORE)
    seeds = rec.content_seeds(i)[0] if method == "hybrid_rw" else None
    df = pd.DataFrame({
        "Rank": np.arange(1, len(top) + 1),
        "Author": authors["display_name"].to_numpy()[top],
        "Score": np.round(sc, 4),
        "Papers": authors["n_papers"].to_numpy()[top],
        "Topics": [topic_names(c) for c in authors["top_cats"].to_numpy()[top]],
        "Why": [explain(rec, authors, i, j, method, seeds) for j in top],
    })
    if method in ("graph", "graph_rw", "hybrid_rw"):
        df.insert(3, "Shared co-authors", [len(rec.shared_coauthors(i, j)) for j in top])
    return df, top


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
c4.metric("Main topic", topic_names(a["top_cats"].split(", ")[0]))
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
            j = st.selectbox("Pick a recommended author for details", top, key=f"preview_{method}",
                             format_func=lambda x: f"{authors.at[x, 'display_name']}  ·  {topic_names(authors.at[x, 'top_cats'])}")
            if method == "graph":
                with st.expander("How is this score computed? (Adamic-Adar breakdown)", expanded=True):
                    show_aa_details(rec, authors, i, j, table, top)
            if method == "graph_rw":
                with st.expander("How is this score computed? (random walk breakdown)", expanded=True):
                    show_rw_details(rec, authors, i, j, table, top)
            with st.expander("Recent papers of this author", expanded=method not in ("graph", "graph_rw")):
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