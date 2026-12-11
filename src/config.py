"""Central settings. Every script reads its defaults from here; most can be overridden on the command line."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"          # prep output (large, NOT committed to git)
ART_DIR = ROOT / "artifacts"      # model files the website loads (committed)
REPORT_DIR = ROOT / "reports"     # evaluation results (committed, shown on the website)

# --- Which arXiv fields are used, and for what ---------------------------------------------
# Ranking (model input):        title, abstract, authors_parsed
# Filtering / display / tuning: categories, versions, id
# Not used:                     submitter, authors, comments, journal-ref, doi, report-no,
#                               license, update_date
FIELDS_USED = ["id", "title", "abstract", "categories", "versions", "authors_parsed"]

# --- Filtering -------------------------------------------------------------------------------
CATEGORY_PREFIX = ("cs.",)        # Computer Science only, matched on the PRIMARY (first) category
MAX_AUTHORS_PER_PAPER = 30        # very large collaborations add noise and explode the graph
MIN_ABSTRACT_WORDS = 20           # drop empty / placeholder abstracts
MIN_AUTHOR_PAPERS = 3             # authors with fewer papers are left out of the recommender

# --- Models ----------------------------------------------------------------------------------
TFIDF_MAX_FEATURES = 100_000
TFIDF_MIN_DF = 3
CONTENT_DIM = 128                 # TF-IDF -> TruncatedSVD dimensions (content-based)
CF_NEIGHBORS = 50                 # K most similar authors in user-based kNN (collaborative filtering)

# Random walk with restart (graph_rw) - tune with src/tune_graph.py, then copy the best values here
RW_ALPHA = 0.5                    # restart probability: higher = stay closer to the author
RW_STEPS = 10                     # power-iteration steps (walk length considered)
RW_WEIGHTED = True               # True = step more often to co-authors you share many papers with
RW_DEGREE_NORM = 0.0              # divide score by degree^x to push down hubs (0 = off, 0.5 / 1 = stronger)

# Hybrid RWR (hybrid_rw) = graph_rw (same alpha / steps) + content-seeded restart + time-decayed edges
#                          + activity filter. beta = 0, TIME_HALF_LIFE = None, ACTIVE_YEARS = None -> graph_rw.
# Tune with src/tune_hybrid.py (validation split), then copy the best values here.
HY_BETA = 0.1                     # share of the restart mass sent to text-similar authors (cold authors: always 1)
HY_DEG0 = 4                       # full HY_BETA up to this many co-authors (= 'sparse' bucket), then HY_BETA * HY_DEG0 / degree
HY_SEEDS = 20                     # how many most text-similar authors share that restart mass
TIME_HALF_LIFE = 2.0              # time-decayed edges: years until a shared paper counts half (None = off)
ACTIVE_YEARS = None                  # activity filter: only recommend authors with a paper in the last N years (None = off)

# --- Evaluation ------------------------------------------------------------------------------
TEST_YEARS = 2                    # last N years are the test window
N_QUERIES = 3000                  # sampled query authors for evaluation
KS = (10, 20)
SEED = 42

GITHUB_FILE_LIMIT_MB = 95         # GitHub rejects files > 100 MB