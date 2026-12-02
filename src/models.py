"""
The three recommenders plus a popularity reference, shared by evaluate.py, build_index.py and the app.

All models work on the same author universe (row i = one author):
  X  author x paper   binary authorship matrix
  A  author x author  co-authorship matrix (weight = number of shared papers)

  content     cosine( mean TF-IDF/SVD vector of my papers, mean vector of theirs )      [baseline]
  cf          user-based kNN (memory-based): K most similar authors by cosine of their    [collaborative]
              co-author lists; score(c) = sum over neighbours u of sim(a, u) * [u worked with c]
  graph       Adamic-Adar: sum over shared co-authors z of 1 / log(degree(z))            [graph]
  popularity  most prolific authors (evaluation reference only)
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

METHODS = ("content", "cf", "graph")
LATEX = re.compile(r"\$[^$]*\$|\\[a-zA-Z]+")


# ------------------------------------------------------------------------------- data -> matrices
def select_authors(authorship, min_papers):
    counts = authorship.groupby("author_id")["paper_id"].nunique()
    return sorted(counts[counts >= min_papers].index)


def author_paper_matrix(authorship, author_index, paper_index):
    a = authorship["author_id"].map(author_index)
    p = authorship["paper_id"].map(paper_index)
    m = a.notna() & p.notna()
    rows, cols = a[m].astype(int).to_numpy(), p[m].astype(int).to_numpy()
    X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                      shape=(len(author_index), len(paper_index)))
    X.data[:] = 1.0                       # guard against duplicate rows
    return X


def build_adjacency(X):
    A = (X @ X.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A.astype(np.float32)


# ---------------------------------------------------------------------------------- fitting
def fit_content(papers, X, dim, max_features, min_df, seed):
    """papers must be ordered like X's columns. Returns L2-normalised author vectors (N x dim)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    text = (papers["title"].fillna("") + ". " + papers["abstract"].fillna("")).str.replace(LATEX, " ", regex=True)
    tfidf = TfidfVectorizer(stop_words="english", min_df=min_df, max_df=0.5, max_features=max_features,
                            sublinear_tf=True, dtype=np.float32,
                            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b")
    T = tfidf.fit_transform(text)
    dim = max(1, min(dim, T.shape[1] - 1))
    P = TruncatedSVD(dim, random_state=seed).fit_transform(T).astype(np.float32)
    P = normalize(P)                                  # paper vectors
    return normalize(np.asarray(X @ P)).astype(np.float32)   # author = mean of own paper vectors


# ------------------------------------------------------------------------------- recommending
class Recommender:
    def __init__(self, A, content_emb, popularity, k_neighbors=50):
        self.B = A.tocsr().astype(np.float32)
        self.B.data[:] = 1.0
        deg = np.diff(self.B.indptr)
        self.degree = deg
        self.aa_w = np.zeros(len(deg), np.float32)
        self.aa_w[deg > 1] = 1.0 / np.log(deg[deg > 1])
        self.E = np.asarray(content_emb, np.float32)
        self.k_neighbors = k_neighbors
        self.pop = np.asarray(popularity, np.float32)
        self.n = self.B.shape[0]

    def neighbors(self, i):
        return self.B.indices[self.B.indptr[i]:self.B.indptr[i + 1]]

    def shared_coauthors(self, i, j):
        return np.intersect1d(self.neighbors(i), self.neighbors(j), assume_unique=True)

    def scores(self, i, method):
        if method == "content":
            return self.E @ self.E[i]
        if method == "cf":
            shared = np.asarray((self.B[i] @ self.B).todense()).ravel()      # shared co-authors with everyone
            sim = shared / np.sqrt(max(self.degree[i], 1) * np.maximum(self.degree, 1))   # cosine
            sim[i] = 0
            k = min(self.k_neighbors, self.n - 1)
            nn = np.argpartition(-sim, k - 1)[:k]
            nn = nn[sim[nn] > 0]
            return self._spread(nn, sim[nn])                                  # neighbours' co-authors
        if method == "graph":
            nb = self.neighbors(i)
            return self._spread(nb, self.aa_w[nb])
        if method == "popularity":
            return self.pop.copy()
        raise ValueError(f"unknown method {method!r}")

    def _spread(self, idx, weights):
        """sum_u weights[u] * row u of the co-authorship matrix -> score for every author"""
        row = sp.csr_matrix((weights, (np.zeros(len(idx), int), idx)), shape=(1, self.n))
        return np.asarray((row @ self.B).todense()).ravel()

    def recommend(self, i, method, k=10, min_rel=0.0):
        """Top-k candidate indices and scores; never returns the author or existing co-authors.
        min_rel > 0 also drops candidates scoring below min_rel x this author's best score (website only)."""
        s = np.array(self.scores(i, method), dtype=np.float32)
        s[i] = -np.inf
        s[self.neighbors(i)] = -np.inf
        if method != "popularity":
            s[s <= 1e-9] = -np.inf          # no evidence -> no recommendation (e.g. graph for cold authors)
        if min_rel > 0 and np.isfinite(s).any():
            s[s < min_rel * s[np.isfinite(s)].max()] = -np.inf
        k = min(k, self.n)
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        top = top[np.isfinite(s[top])]
        return top, s[top]


def fit_all(papers, authorship, min_papers, cfg):
    """Build universe + matrices + all models. Returns (authors, Recommender, parts dict)."""
    authors = select_authors(authorship, min_papers)
    aidx = {a: i for i, a in enumerate(authors)}
    au = authorship[authorship["author_id"].isin(aidx)]
    papers = papers[papers["paper_id"].isin(set(au["paper_id"]))].reset_index(drop=True)
    pidx = {p: i for i, p in enumerate(papers["paper_id"])}
    X = author_paper_matrix(au, aidx, pidx)
    A = build_adjacency(X)
    print(f"  universe: {len(authors):,} authors, {len(papers):,} papers, {A.nnz // 2:,} co-author edges")
    print("  fitting content-based (TF-IDF + SVD) ...", flush=True)
    E = fit_content(papers, X, cfg.CONTENT_DIM, cfg.TFIDF_MAX_FEATURES, cfg.TFIDF_MIN_DF, cfg.SEED)
    pop = np.asarray(X.sum(axis=1)).ravel()
    rec = Recommender(A, E, pop, cfg.CF_NEIGHBORS)                     # kNN needs no training
    return authors, rec, {"X": X, "A": A, "E": E, "papers": papers, "aidx": aidx}