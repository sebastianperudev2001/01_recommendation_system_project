# Evaluation Notebook Design — Book Recommendation System

**Date:** 2026-04-22
**Notebook:** `notebooks/04_evaluation.ipynb`
**Prerequisite:** `notebooks/03_model_cf.ipynb` (outputs in `data/processed/`)
**Goal:** Evaluate the trained SVD model with ranking metrics (Precision@K, Recall@K, NDCG@K), compare against a Popularity baseline, and measure catalog coverage.

---

## Context

Step 4 of a 5-step recommendation system project. Inputs from notebook 03:

| File | Contents |
|---|---|
| `data/processed/model_svd.pkl` | Trained SVD model (Simon Funk, scikit-surprise) |
| `data/processed/train.parquet` | 94,934 interactions: `user_idx`, `isbn_idx`, `Book-Rating` |
| `data/processed/test.parquet` | 11,867 interactions |
| `data/processed/user_id_map.pkl` | `{User-ID (str) → user_idx (int)}` — 7,025 entries |
| `data/processed/isbn_map.pkl` | `{ISBN (str) → isbn_idx (int)}` — 9,432 entries |
| `data/processed/dataset_stats.json` | n_users=7025, n_books=9432, k_min=5, seed=42 |

**Reference metrics from notebook 03:**
- Val RMSE: 1.5699 | Val MAE: 1.2045
- Test RMSE: 1.5321 | Test MAE: 1.1754

**Output files:** None — this notebook produces metrics and visualizations only.

---

## Parameters

```python
RELEVANCE_THRESHOLD = 7     # rating >= 7 counts as relevant (out of 10)
K_VALUES = [5, 10, 20]      # evaluate Precision/Recall/NDCG at these K
DATA_DIR = "../data/processed"
RANDOM_STATE = 42
```

---

## Algorithm: Evaluation Approach

**Eligible users:** test users with at least 1 relevant item (rating ≥ RELEVANCE_THRESHOLD) in test. Users without relevant items are excluded — Precision and Recall are undefined for them.

**SVD predictions (batch, not per-item):** Use SVD internal matrices for fast scoring:

```python
mu = algo.trainset.global_mean
bu = algo.bu   # user biases  (n_train_users,)
bi = algo.bi   # item biases  (n_train_items,)
pu = algo.pu   # user factors (n_train_users × n_factors)
qi = algo.qi   # item factors (n_train_items × n_factors)

# For user u with candidate book indices C (numpy array):
scores = mu + bu[u] + bi[C] + pu[u] @ qi[C].T  # single matrix op
```

This replaces N calls to `algo.predict()` with one numpy dot product per user.

**Popularity baseline:** Static ranking. Score per book = `n_ratings_in_train × mean_rating_in_train`. No per-user prediction needed. For each user, filter out books in their train set, then rank by popularity score.

**Metrics (averaged over eligible users):**
- **Precision@K** = |Top-K ∩ relevant_test| / K
- **Recall@K** = |Top-K ∩ relevant_test| / |relevant_test|
- **NDCG@K** = DCG@K / IDCG@K (position-weighted, binary relevance)

**Coverage@K:** % of unique catalog books appearing in at least one user's Top-K recommendations.

---

## Notebook Structure

### Section 0 — Setup

- Imports: `pandas`, `numpy`, `pickle`, `json`, `matplotlib`, `seaborn`
- Parameters cell (all constants above)
- Load `dataset_stats.json` → print n_users, n_books, n_train, n_test
- Load `model_svd.pkl` → print model parameter summary

### Section 1 — Carga de Datos

```python
train_df = pd.read_parquet(f"{DATA_DIR}/train.parquet")
test_df  = pd.read_parquet(f"{DATA_DIR}/test.parquet")

with open(f"{DATA_DIR}/user_id_map.pkl", "rb") as f:
    user_id_map = pickle.load(f)
with open(f"{DATA_DIR}/isbn_map.pkl", "rb") as f:
    isbn_map = pickle.load(f)

algo = pickle.load(open(f"{DATA_DIR}/model_svd.pkl", "rb"))
```

- Build `train_rated`: `{user_idx → set(isbn_idx)}` from train_df
- Build `test_relevant`: `{user_idx → set(isbn_idx)}` where Book-Rating ≥ RELEVANCE_THRESHOLD
- Filter eligible users: those in `test_relevant` with at least 1 item
- Print: total test users, eligible users, % eligible

**Conclusion cell:** data loaded, N eligible users identified (with ≥1 relevant item in test).

### Section 2 — Baseline de Popularidad

```python
book_stats = train_df.groupby('isbn_idx')['Book-Rating'].agg(['count', 'mean'])
book_stats['popularity'] = book_stats['count'] * book_stats['mean']
popularity_ranking = book_stats['popularity'].sort_values(ascending=False)
```

- For each eligible user: filter out train-rated books, rank remaining by popularity, take Top-K
- Print: top-10 most popular books (isbn_idx + popularity score)

**Conclusion cell:** popularity baseline built from train ratings.

### Section 3 — Evaluación de Ranking

**Step 1: Extract SVD internal matrices**

```python
mu = algo.trainset.global_mean
bu = algo.bu
bi = algo.bi
pu = algo.pu
qi = algo.qi
all_books = np.arange(stats['n_books'])
```

**Step 2: Evaluation loop**

```python
def evaluate_model(eligible_users, train_rated, test_relevant, score_fn, k_values):
    """
    score_fn(user_idx, candidate_books) -> np.array of scores
    Returns dict: {k: {'precision': float, 'recall': float, 'ndcg': float}}
    """
    ...

def svd_score_fn(user_idx, candidates):
    inner_uid = algo.trainset.to_inner_uid(user_idx)
    return mu + bu[inner_uid] + bi[candidates] + pu[inner_uid] @ qi[candidates].T

def popularity_score_fn(user_idx, candidates):
    return popularity_ranking.reindex(candidates, fill_value=0).values
```

**Step 3: Run both evaluations**

```python
svd_results        = evaluate_model(eligible_users, train_rated, test_relevant, svd_score_fn, K_VALUES)
popularity_results = evaluate_model(eligible_users, train_rated, test_relevant, popularity_score_fn, K_VALUES)
```

**Step 4: Print comparison table**

```
         Precision@5   Precision@10  Precision@20  Recall@10  NDCG@10
SVD      x.xxxx        x.xxxx        x.xxxx        x.xxxx     x.xxxx
Pop.     x.xxxx        x.xxxx        x.xxxx        x.xxxx     x.xxxx
```

**Conclusion cell:** SVD vs Popularity ranking comparison, note improvement.

### Section 4 — Cobertura

```python
def catalog_coverage(recommendations_dict, n_books):
    """recommendations_dict: {user_idx → list of top-K isbn_idx}"""
    all_recommended = set().union(*recommendations_dict.values())
    return len(all_recommended) / n_books
```

- Compute coverage@10 for SVD and Popularity baseline
- Print: SVD coverage, Popularity coverage, difference

**Conclusion cell:** note whether SVD diversifies recommendations beyond the popular tail.

### Section 5 — Visualizaciones

**Plot 1 — Bar chart comparativo:**
Grouped bar chart with K on x-axis (5, 10, 20), one group per metric (Precision, Recall, NDCG). Two bars per group: SVD (blue) and Popularity (orange). 3 subplots side by side.

**Plot 2 — Distribución de Precision@10 por usuario:**
Histogram of per-user Precision@10 for SVD. Shows whether improvements are uniform or concentrated in a subset of users.

### Section 6 — Resumen Final

Summary table (markdown):

| Métrica | Popularity Baseline | SVD (n_factors=100) |
|---|---|---|
| Precision@5 | x.xxxx | x.xxxx |
| Precision@10 | x.xxxx | x.xxxx |
| Precision@20 | x.xxxx | x.xxxx |
| Recall@5 | x.xxxx | x.xxxx |
| Recall@10 | x.xxxx | x.xxxx |
| Recall@20 | x.xxxx | x.xxxx |
| NDCG@5 | x.xxxx | x.xxxx |
| NDCG@10 | x.xxxx | x.xxxx |
| NDCG@20 | x.xxxx | x.xxxx |
| Coverage@10 | x.xxxx | x.xxxx |
| Test RMSE | — | 1.5321 |
| Test MAE | — | 1.1754 |

Checklist for notebook 05:
- Load `data/processed/model_svd.pkl`
- Build final presentation / documentation of the system
- Summarize all 4 notebooks: EDA → Data Prep → SVD Model → Evaluation
- Optional: deploy simple recommendation demo

---

## Dependencies

- `pandas`, `numpy`, `matplotlib`, `seaborn`, `pickle`, `json` — already installed
- No new dependencies required

---

## Non-Goals

- No hyperparameter tuning
- No user/item metadata (content-based features)
- No Leave-One-Out evaluation (full test-set ranking used instead)
- No per-user cold-start analysis (k-core filtering eliminates cold-start)
- No test-set ranking bias (full catalog used as candidate pool)
- No new model variants (SVD only, no NMF or ALS comparison)
