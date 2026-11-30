# CS Co-author Recommender (arXiv)

Recommends **new collaborators** for Computer Science authors on arXiv and compares three methods:

| Method | Signal | Implementation |
|---|---|---|
| Content-based (baseline) | What you write about | TF-IDF on title + abstract → TruncatedSVD → cosine similarity of author vectors |
| Collaborative filtering | How you collaborate | PureSVD on the author × author co-authorship matrix |
| Graph-based | Who you already know | Adamic-Adar over shared co-authors |

Data: [arXiv dataset (Cornell University, Kaggle)](https://www.kaggle.com/datasets/Cornell-University/arxiv), primary category `cs.*` only.

Fields used: `id`, `title`, `abstract`, `categories`, `versions`, `authors_parsed`.
Fields not used: `submitter`, `authors`, `comments`, `journal-ref`, `doi`, `report-no`, `license`, `update_date`.

## Repository layout

```
├── src/
│   ├── config.py        settings (paths, filters, model sizes)
│   ├── prep.py          step 1: arXiv JSON → data/*.parquet (CS only)
│   ├── models.py        the three recommenders (+ popularity reference)
│   ├── evaluate.py      step 2: temporal split → reports/metrics.csv
│   └── build_index.py   step 3: fit on all data → artifacts/
├── app/app.py           Streamlit website
├── artifacts/           model files for the website (generated, committed)
├── reports/             evaluation results (generated, committed)
├── notebooks/run_pipeline_colab.ipynb
└── requirements.txt
```

## Quick start (Colab)

```bash
pip install -r requirements.txt
python src/prep.py --src /content/archive.zip --out /content/drive/MyDrive/coauthor-data
python src/evaluate.py    --data /content/drive/MyDrive/coauthor-data
python src/build_index.py --data /content/drive/MyDrive/coauthor-data
git add artifacts reports && git commit -m "Update model artifacts" && git push
```

Run the website locally: `streamlit run app/app.py`
Deploy: Streamlit Community Cloud → New app → this repo → main file `app/app.py`.

## Evaluation

Temporal split: train on papers up to year T, test on **first-time** collaborations in the next two years.
Primary metric **Recall@10**, plus NDCG@10, HitRate@10, Recall@20 and MRR, reported per author bucket
(cold = 0 co-authors in training, sparse = 1–4, warm = 5+).
The website itself uses models fitted on **all** data.

## Known limitations

- Author identity = last name + first given name, so different people with the same name are merged.
- Authors with fewer than `MIN_AUTHOR_PAPERS` (default 3) CS papers are excluded.
- Papers with more than 30 authors are dropped.
