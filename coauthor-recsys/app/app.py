"""
Streamlit website - CS co-author recommender (tampilan Bahasa Indonesia).
Run locally:   streamlit run app/app.py
Deploy:        Streamlit Community Cloud, main file = app/app.py
"""
import json, sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import Recommender  # noqa: E402

ART, REPORTS = ROOT / "artifacts", ROOT / "reports"

# label -> (method key, short signal, explanation)
METHODS = {
    "Content-based": ("content", "Kemiripan topik",
                      "Mencari penulis yang menulis tentang topik serupa (TF-IDF + SVD dari judul dan abstrak). "
                      "Ini metode baseline."),
    "Collaborative filtering": ("cf", "Pola kolaborasi",
                                "Mencari penulis yang pola kolaborasinya mirip dengan jaringanmu "
                                "(PureSVD pada matriks co-author)."),
    "Graph-based": ("graph", "Teman bersama",
                    "Mencari 'teman dari teman': penulis yang punya co-author yang sama denganmu (Adamic-Adar). "
                    "Teman bersama yang jarang berkolaborasi dengan orang lain diberi bobot lebih besar."),
}
METHOD_LABEL = {"content": "Content-based", "cf": "Collaborative filtering", "graph": "Graph-based",
                "graph_v2": "Graph-based v2", "popularity": "Popularity (patokan)"}
BUCKET_LABEL = {"all": "Semua", "cold": "Cold (0 co-author)", "sparse": "Sparse (1-4)", "warm": "Warm (5+)"}

st.set_page_config(page_title="Rekomendasi Co-author CS", page_icon="🤝", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
div[data-testid="stMetric"] {background: #EDE9DF; border-radius: 12px; padding: 12px 16px;}
.step {background: #EDE9DF; border-radius: 12px; padding: 14px 16px; height: 100%;}
.step b {color: #A8432E;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model ...")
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
    if method.startswith("graph") or (method == "cf" and len(shared)):
        if not len(shared):
            return "Terhubung lewat jaringan 3 langkah (teman dari teman dari teman)"
        names = authors["display_name"].to_numpy()[shared[:3]]
        more = f" (+{len(shared) - 3} lainnya)" if len(shared) > 3 else ""
        return f"Teman bersama: {', '.join(names)}{more}"
    if method == "cf":
        return "Bekerja dengan orang-orang yang pola kolaborasinya mirip jaringanmu"
    cats = set(str(authors.at[i, "top_cats"]).split(", ")) & set(str(authors.at[j, "top_cats"]).split(", "))
    return f"Topik sama: {', '.join(sorted(cats))}" if cats else "Kosakata judul/abstrak mirip"


def rec_table(rec, authors, i, method, k):
    top, sc = rec.recommend(i, method, k)
    return pd.DataFrame({
        "#": np.arange(1, len(top) + 1),
        "Calon kolaborator": authors["display_name"].to_numpy()[top],
        "Skor": np.round(sc, 4),
        "Jumlah paper": authors["n_papers"].to_numpy()[top],
        "Topik": authors["top_cats"].to_numpy()[top],
        "Alasan": [explain(rec, authors, i, j, method) for j in top],
    }), top


def show_table(table):
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Skor": st.column_config.ProgressColumn(
                format="%.3f", min_value=0.0, max_value=float(table["Skor"].max()) or 1.0,
                help="Makin panjang batangnya, makin kuat rekomendasinya (relatif dalam daftar ini)."),
            "Jumlah paper": st.column_config.NumberColumn(width="small"),
            "Alasan": st.column_config.TextColumn(width="large"),
        })


def _q(s):
    return str(s).replace('"', "'")


def graph_dot(rec, authors, i, top, n_show=5):
    """Mini network: you -> shared co-authors -> recommended authors."""
    names = authors["display_name"].to_numpy()
    lines = ['graph G {', 'rankdir=LR; bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#B4B2A9"];',
             'edge [color="#888780"];',
             f'"me" [label="{_q(names[i])}\\n(kamu)", fillcolor="#CECBF6"];']
    mids = set()
    for j in top[:n_show]:
        lines.append(f'"r{j}" [label="{_q(names[j])}", fillcolor="#9FE1CB"];')
        for z in rec.shared_coauthors(i, j)[:3]:
            if z not in mids:
                mids.add(z)
                w = rec.aa_w[z]
                lines.append(f'"m{z}" [label="{_q(names[z])}\\n{int(rec.degree[z])} co-author · poin {w:.2f}", '
                             f'fillcolor="#FAC775"];')
                lines.append(f'"me" -- "m{z}";')
            lines.append(f'"m{z}" -- "r{j}";')
    lines.append("}")
    return "\n".join(lines)


if not (ART / "meta.json").exists():
    st.error("Belum ada file model di `artifacts/`. Jalankan `python src/build_index.py` lalu commit foldernya.")
    st.stop()

authors, recent, rec, meta = load()
if hasattr(rec, "_graph_v2"):
    METHODS["Graph-based v2"] = ("graph_v2", "Teman bersama + 3 langkah",
                                 "Versi perbaikan graph: memperhitungkan seberapa sering kalian menulis bersama "
                                 "dan bisa menjangkau 'teman dari teman dari teman'.")

# ------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    k = st.slider("Jumlah rekomendasi", 5, 20, 10)
    st.divider()
    st.subheader("Tentang data")
    c1, c2 = st.columns(2)
    c1.metric("Penulis", f"{meta['n_authors']:,}")
    c2.metric("Paper", f"{meta['n_papers']:,}")
    st.caption(f"arXiv Computer Science, tahun {meta['years'][0]}-{meta['years'][1]}. "
               f"Hanya penulis dengan minimal {meta['min_author_papers']} paper. "
               f"Model dibuat {meta['built_at']}.")

# ------------------------------------------------------------------------------------ header
st.title("🤝 Rekomendasi Co-author Computer Science")
st.write("Temukan peneliti yang **belum pernah** menulis paper bersamamu, tetapi cocok diajak berkolaborasi.")

s1, s2, s3 = st.columns(3)
s1.markdown('<div class="step"><b>1. Cari nama</b><br>Ketik nama penulis yang ada di dataset arXiv.</div>',
            unsafe_allow_html=True)
s2.markdown('<div class="step"><b>2. Pilih penulis</b><br>Pilih orang yang tepat dari daftar hasil pencarian.'
            '</div>', unsafe_allow_html=True)
s3.markdown('<div class="step"><b>3. Lihat rekomendasi</b><br>Bandingkan hasil dari tiap metode di tab bawah.'
            '</div>', unsafe_allow_html=True)
st.write("")

query = st.text_input("🔎 Cari penulis", placeholder="contoh: Wang, Poor, Goldsmith")
if not query.strip():
    st.info("Ketik nama untuk mulai. Tips: cari dengan **nama belakang** kalau nama lengkap tidak ketemu.")
    st.stop()

matches = authors[authors["search"].str.contains(query.strip().lower(), regex=False)]
if matches.empty:
    st.warning(f"Penulis tidak ditemukan. Hanya penulis dengan minimal {meta['min_author_papers']} paper CS "
               f"di tahun {meta['years'][0]}-{meta['years'][1]} yang tersedia.")
    st.stop()
matches = matches.nlargest(50, "n_papers")
i = st.selectbox(f"Ditemukan {len(matches)} penulis, pilih satu:", matches["idx"].tolist(),
                 format_func=lambda x: f"{authors.at[x, 'display_name']}  ·  "
                                       f"{authors.at[x, 'n_papers']} paper  ·  {authors.at[x, 'top_cats']}")

# ------------------------------------------------------------------------------------ profile
a = authors.loc[i]
st.subheader(f"👤 {a['display_name']}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah paper", int(a["n_papers"]))
c2.metric("Jumlah co-author", int(rec.degree[i]))
c3.metric("Tahun aktif", f"{int(a['first_year'])}-{int(a['last_year'])}")
c4.metric("Topik utama", a["top_cats"].split(", ")[0])
with st.expander("📄 Paper terbaru"):
    for _, p in recent[recent["idx"] == i].iterrows():
        st.markdown(f"- [{p['title']}](https://arxiv.org/abs/{p['paper_id']}) ({p['year']})")

# ------------------------------------------------------------------------------------ results
st.subheader("✨ Rekomendasi")
labels = list(METHODS)
tabs = st.tabs([f"{l}" for l in labels] + ["Perbandingan", "Evaluasi model"])
tops = {}
for tab, label in zip(tabs, labels):
    method, signal, desc = METHODS[label]
    with tab:
        st.caption(f"**Sinyal: {signal}.** {desc}")
        table, top = rec_table(rec, authors, i, method, k)
        tops[label] = top
        if table.empty:
            st.info("Metode ini tidak punya rekomendasi untuk penulis ini. "
                    + ("Graph butuh minimal satu co-author, sedangkan penulis ini belum punya."
                       if method.startswith("graph") and rec.degree[i] == 0 else "Datanya belum cukup."))
            continue
        show_table(table)
        if method.startswith("graph") and rec.degree[i] > 0:
            with st.expander("🕸️ Lihat jaringannya (5 rekomendasi teratas)", expanded=True):
                st.caption("Ungu = kamu · Kuning = teman bersama (makin sedikit co-author-nya, makin besar "
                           "poinnya) · Hijau = calon kolaborator. Skor = jumlah poin dari semua teman bersama.")
                st.graphviz_chart(graph_dot(rec, authors, i, top), width="stretch")

with tabs[len(labels)]:
    st.caption("Siapa yang direkomendasikan oleh lebih dari satu metode? Makin banyak metode setuju, "
               "makin meyakinkan rekomendasinya.")
    union = pd.unique(np.concatenate([tops[l] for l in labels])) if any(len(tops[l]) for l in labels) else []
    if len(union):
        cmp = pd.DataFrame({"Calon kolaborator": authors["display_name"].to_numpy()[union]})
        for l in labels:
            cmp[l] = [j in set(tops[l]) for j in union]
        cmp["Jumlah metode setuju"] = cmp[labels].sum(axis=1)
        st.dataframe(cmp.sort_values("Jumlah metode setuju", ascending=False), hide_index=True,
                     width="stretch",
                     column_config={l: st.column_config.CheckboxColumn(l) for l in labels})
    else:
        st.info("Tidak ada rekomendasi untuk dibandingkan.")

with tabs[len(labels) + 1]:
    f = REPORTS / "metrics.csv"
    if not f.exists():
        st.info("Jalankan `python src/evaluate.py` lalu commit folder `reports/` untuk menampilkan hasil di sini.")
    else:
        m = pd.read_csv(f)
        ev = json.loads((REPORTS / "eval_meta.json").read_text()) if (REPORTS / "eval_meta.json").exists() else {}
        st.markdown("#### Seberapa sering tebakan model benar?")
        if ev:
            st.write(f"Model dilatih dengan data sampai **{ev['train_until']}**, lalu diuji: apakah orang yang "
                     f"**benar-benar** menjadi co-author baru di **{ev['test_years'][0]}-{ev['test_years'][1]}** "
                     f"muncul di 10 rekomendasi teratas? Diuji pada **{ev['queries']:,} penulis**.")
        st.caption("Recall@10 = persentase co-author baru yang berhasil ditebak di top-10. Makin tinggi makin baik.")

        d = m.copy()
        d["Metode"] = d["method"].map(METHOD_LABEL).fillna(d["method"])
        d["Kelompok"] = d["bucket"].map(BUCKET_LABEL).fillna(d["bucket"])
        order_b = [BUCKET_LABEL[b] for b in ("all", "cold", "sparse", "warm") if b in set(d["bucket"])]
        order_m = [METHOD_LABEL[x] for x in METHOD_LABEL if x in set(d["method"])]
        base = alt.Chart(d).encode(
            x=alt.X("Kelompok:N", sort=order_b, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Metode:N", sort=order_m),
            y=alt.Y("recall@10:Q", title="Recall@10", axis=alt.Axis(format="%")),
            color=alt.Color("Metode:N", sort=order_m, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Metode", "Kelompok", alt.Tooltip("recall@10:Q", format=".1%"), "n"])
        chart = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3) + \
            base.mark_text(dy=-6, fontSize=10).encode(text=alt.Text("recall@10:Q", format=".0%"))
        st.altair_chart(chart.properties(height=360), width="stretch")

        cols = st.columns(3)
        cols[0].markdown("**Cold** = belum punya co-author. Graph & CF pasti 0 di sini karena tidak ada jaringan.")
        cols[1].markdown("**Sparse** = punya 1-4 co-author. Jaringannya masih sedikit.")
        cols[2].markdown("**Warm** = punya 5+ co-author. Jaringannya kaya, graph biasanya unggul.")

        with st.expander("Tabel lengkap semua metrik"):
            tbl = d.pivot(index="Metode", columns="Kelompok", values="recall@10").reindex(order_m)[order_b]
            st.markdown("**Recall@10 per kelompok**")
            st.dataframe(tbl.style.format("{:.1%}").highlight_max(axis=0, color="#9FE1CB"),
                         width="stretch")
            st.markdown("**Semua metrik**")
            st.dataframe(m, hide_index=True, width="stretch")
            st.caption("hit@K = ada minimal satu tebakan benar di top-K · ndcg@K = tebakan benar di urutan atas "
                       "dinilai lebih tinggi · mrr = seberapa cepat tebakan benar pertama muncul · "
                       "n = jumlah penulis yang diuji.")