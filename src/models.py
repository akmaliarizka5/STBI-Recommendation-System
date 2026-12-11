"""
The three recommenders plus a popularity reference, shared by evaluate.py, build_index.py and the app.

All models work on the same author universe (row i = one author):
  X  author x paper   binary authorship matrix
  A  author x author  co-authorship matrix (weight = number of shared papers)

  content     cosine( mean TF-IDF/SVD vector of my papers, mean vector of theirs )      [baseline]
  cf          user-based kNN (memory-based): K most similar authors by cosine of their    [collaborative]
              co-author lists; score(c) = sum over neighbours u of sim(a, u) * [u worked with c]
  graph       Adamic-Adar: sum over shared co-authors z of 1 / log(degree(z))            [graph]
  graph_rw    random walk with restart (personalized PageRank) from the author           [graph, random walk]
  hybrid_rw   Hybrid RWR: graph_rw whose restart is shared between the author (1 - beta)   [hybrid: content + graph]
              and the author's most text-similar authors (beta), i.e. topic-sensitive personalized PageRank.
              Score = probability mass that reaches a candidate by walking a co-authorship edge (teleport
              mass excluded), so text-similar authors act as starting points, not as recommendations.
              beta adapts to sparsity: full beta up to HY_DEG0 co-authors, then beta * HY_DEG0 / degree, so
              well-connected authors stay close to graph_rw; cold authors (no co-authors, where graph_rw has
              nothing) restart only at their text-similar authors.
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
    def __init__(self, A, content_emb, popularity, k_neighbors=50,
                 rw_alpha=0.3, rw_steps=10, rw_weighted=False, rw_degree_norm=0.0,
                 hy_beta=0.2, hy_seeds=20, hy_deg0=4):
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
        # random walk settings (graph_rw); can be changed after fitting, e.g. by tune_graph.py
        self.W = A.tocsr().astype(np.float32)          # weighted edges: number of shared papers
        self.rw_alpha, self.rw_steps = rw_alpha, rw_steps
        self.rw_weighted, self.rw_degree_norm = rw_weighted, rw_degree_norm
        self.hy_beta, self.hy_seeds, self.hy_deg0 = hy_beta, hy_seeds, hy_deg0  # hybrid_rw settings
        self._PT = {}                                  # cached transition matrices (transposed)

    def neighbors(self, i):
        return self.B.indices[self.B.indptr[i]:self.B.indptr[i + 1]]

    def shared_coauthors(self, i, j):
        return np.intersect1d(self.neighbors(i), self.neighbors(j), assume_unique=True)

    def content_seeds(self, i):
        """hybrid_rw: the hy_seeds authors most similar to i by text, and their share of the restart (sum 1)."""
        sim = self.E @ self.E[i]
        sim[i] = -np.inf
        k = min(self.hy_seeds, self.n - 1)
        idx = np.argpartition(-sim, k - 1)[:k]
        idx = idx[sim[idx] > 0]
        w = sim[idx].astype(np.float32)
        return idx, (w / w.sum() if len(idx) else w)

    def restart_beta(self, i):
        """Share of restart mass on text-similar authors, adapted to how sparse the author is:
          cold   (0 co-authors)          1.0   nothing to walk from, text is the only evidence
          sparse (<= hy_deg0 co-authors) hy_beta
          others                         hy_beta * hy_deg0 / degree   -> fades towards plain graph_rw
        """
        d = int(self.degree[i])
        if d == 0:
            return 1.0
        return self.hy_beta * min(1.0, self.hy_deg0 / d)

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
        if method == "graph_rw":
            return self._random_walk(i)
        if method == "hybrid_rw":
            seeds, w = self.content_seeds(i)
            beta = self.restart_beta(i) if len(seeds) else 0.0
            restart = np.zeros(self.n, np.float32)
            restart[i] = 1.0 - beta
            restart[seeds] += beta * w
            # score = mass that ARRIVES BY WALKING an edge, (1 - alpha) * P^T p = p - alpha * restart.
            # Without this, the teleport mass alone puts the text-similar seeds on top and the list collapses
            # into the content baseline; now seeds are starting points and their co-authors get recommended.
            # (For beta = 0 the subtracted mass sits on author i only, who is never recommended -> = graph_rw.)
            p = self._random_walk(i, restart)
            if self.rw_degree_norm > 0:
                restart = restart / np.maximum(self.degree, 1).astype(np.float32) ** self.rw_degree_norm
            return np.maximum(p - self.rw_alpha * restart, 0)
        if method == "popularity":
            return self.pop.copy()
        raise ValueError(f"unknown method {method!r}")

    def _transition_T(self, weighted):
        """P^T where P[u, v] = probability of stepping from u to v (row-normalised edge weights)."""
        if weighted not in self._PT:
            M = self.W.copy() if weighted else self.B.copy()
            out = np.asarray(M.sum(axis=1)).ravel()
            inv = np.divide(1.0, out, out=np.zeros_like(out), where=out > 0)
            self._PT[weighted] = (sp.diags(inv.astype(np.float32)) @ M).T.tocsr()
        return self._PT[weighted]

    def _random_walk(self, i, restart=None):
        """Random walk with restart (personalized PageRank), computed by power iteration.

        A walker starts at author i. At every step it either jumps back to i (probability alpha)
        or moves to a random co-author of where it stands (probability 1 - alpha; with rw_weighted,
        co-authors you wrote more papers with are more likely). The score of author j is how often the
        walker visits j in the long run: many short paths from i to j -> high score. Unlike Adamic-Adar
        it reaches authors 3+ steps away. Optionally divide by degree^rw_degree_norm so very well
        connected hubs, which every walk passes through, do not dominate the list.

        restart (hybrid_rw): where the walker jumps back to, a distribution over authors. None = author i
        only, which is exactly graph_rw.
        """
        PT = self._transition_T(self.rw_weighted)
        a = self.rw_alpha
        if restart is None:
            restart = np.zeros(self.n, np.float32)
            restart[i] = 1.0
        p = restart.copy()
        for _ in range(self.rw_steps):
            p = (1 - a) * (PT @ p) + a * restart
        if self.rw_degree_norm > 0:
            p = p / np.maximum(self.degree, 1).astype(np.float32) ** self.rw_degree_norm
        return p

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
    rec = Recommender(A, E, pop, cfg.CF_NEIGHBORS, cfg.RW_ALPHA, cfg.RW_STEPS, cfg.RW_WEIGHTED, cfg.RW_DEGREE_NORM,
                      cfg.HY_BETA, cfg.HY_SEEDS, cfg.HY_DEG0)                     # kNN needs no training
    return authors, rec, {"X": X, "A": A, "E": E, "papers": papers, "aidx": aidx}