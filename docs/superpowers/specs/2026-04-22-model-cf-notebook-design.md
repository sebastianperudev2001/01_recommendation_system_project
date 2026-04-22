# Model CF Notebook Design — Book Recommendation System

**Date:** 2026-04-22
**Notebook:** `notebooks/03_model_cf.ipynb`
**Prerequisite:** `notebooks/02_data_preparation.ipynb` (outputs in `data/processed/`)
**Goal:** Train a Collaborative Filtering model (SVD via Surprise) on explicit ratings and evaluate with RMSE + MAE

---

## Context

Step 3 of a 5-step recommendation system project. Inputs from notebook 02:

| File | Contents |
|---|---|
| `data/processed/train.parquet` | 94,934 interactions: `user_idx`, `isbn_idx`, `Book-Rating` |
| `data/processed/val.parquet` | 11,867 interactions |
| `data/processed/test.parquet` | 11,867 interactions |
| `data/processed/user_id_map.pkl` | `{User-ID (str) → user_idx (int)}` — 7,025 entries |
| `data/processed/isbn_map.pkl` | `{ISBN (str) → isbn_idx (int)}` — 9,432 entries |
| `data/processed/dataset_stats.json` | n_users=7025, n_books=9432, k_min=5, seed=42 |

Target: minimize RMSE on val. Evaluate RMSE + MAE on test. Ratings are explicit (1–10).

---

## Algorithm

**SVD via `scikit-surprise`** — Simon Funk Matrix Factorization with SGD.

- Decomposes the user-item matrix into latent factor matrices U (users) and V (items)
- Learns user biases, item biases, and latent factors simultaneously
- Designed for explicit rating prediction — directly applicable to this dataset
- Library: `scikit-surprise` (`uv add scikit-surprise`)

## Parameters (fixed, no grid search)

```python
N_FACTORS = 100    # latent dimensions
N_EPOCHS  = 20     # SGD iterations
LR_ALL    = 0.005  # learning rate
REG_ALL   = 0.02   # regularization term
RANDOM_STATE = 42  # reproducibility
N_SAMPLE_USERS = 3 # users shown in recommendation examples
TOP_N = 10         # top-N books shown per sample user
```

---

## Output Files

No new files saved — this notebook produces metrics and visualizations only.

Optional: save `data/processed/model_svd.pkl` (pickled trained model) for use in notebook 04.

---

## Notebook Structure

### Section 0 — Setup

- Imports: `pandas`, `numpy`, `pickle`, `json`, `os`, `matplotlib`, `seaborn`, `surprise` (`Dataset`, `Reader`, `SVD`, `accuracy`)
- Parameters cell (all constants above)
- Load `dataset_stats.json` → print n_users, n_books, n_train, n_val, n_test
- `uv add scikit-surprise` dependency note in markdown

### Section 1 — Carga de Datos

```python
train_df = pd.read_parquet(f"{DATA_DIR}/train.parquet")
val_df   = pd.read_parquet(f"{DATA_DIR}/val.parquet")
test_df  = pd.read_parquet(f"{DATA_DIR}/test.parquet")

with open(f"{DATA_DIR}/user_id_map.pkl", "rb") as f:
    user_id_map = pickle.load(f)
with open(f"{DATA_DIR}/isbn_map.pkl", "rb") as f:
    isbn_map = pickle.load(f)
```

- Print shape of each split
- Build inverse maps: `idx_to_user = {v: k for k, v in user_id_map.items()}`, `idx_to_isbn = {v: k for k, v in isbn_map.items()}`
- Confirm columns: `user_idx`, `isbn_idx`, `Book-Rating`

**Conclusion cell:** data loaded, inverse maps built, ready for Surprise.

### Section 2 — Modelo SVD

**Step 1: Build Surprise Dataset**

```python
reader = Reader(rating_scale=(1, 10))
surprise_train = Dataset.load_from_df(
    train_df[['user_idx', 'isbn_idx', 'Book-Rating']], reader
).build_full_trainset()
```

**Step 2: Initialize and train SVD**

```python
algo = SVD(
    n_factors=N_FACTORS,
    n_epochs=N_EPOCHS,
    lr_all=LR_ALL,
    reg_all=REG_ALL,
    random_state=RANDOM_STATE,
    verbose=False
)
algo.fit(surprise_train)
```

- Print training confirmation with parameter summary

**Step 3: Save model**

```python
with open(f"{DATA_DIR}/model_svd.pkl", "wb") as f:
    pickle.dump(algo, f)
```

**Conclusion cell:** model trained, parameters recorded, model saved to `data/processed/model_svd.pkl`.

### Section 3 — Evaluación

**Step 1: Predict on val and test**

```python
def df_to_testset(df):
    return [(row['user_idx'], row['isbn_idx'], row['Book-Rating'])
            for _, row in df.iterrows()]

val_preds  = algo.test(df_to_testset(val_df))
test_preds = algo.test(df_to_testset(test_df))
```

**Step 2: Compute metrics**

```python
val_rmse  = accuracy.rmse(val_preds,  verbose=False)
val_mae   = accuracy.mae(val_preds,   verbose=False)
test_rmse = accuracy.rmse(test_preds, verbose=False)
test_mae  = accuracy.mae(test_preds,  verbose=False)
```

**Step 3: Print comparison table**

```
           RMSE      MAE
Val        x.xxxx    x.xxxx
Test       x.xxxx    x.xxxx
```

**Conclusion cell:** val vs test metrics, note whether model generalizes (similar val/test scores = no overfitting).

### Section 4 — Análisis de Predicciones

**Part 1: Error distribution**

Build results DataFrame for test:
```python
results_df = test_df.copy()
results_df['pred']  = [p.est for p in test_preds]
results_df['error'] = results_df['Book-Rating'] - results_df['pred']
```

Histogram of `error` values — centered near 0 = unbiased predictions.

**Part 2: Best and worst predictions**

```python
results_df['abs_error'] = results_df['error'].abs()
best5  = results_df.nsmallest(5,  'abs_error')
worst5 = results_df.nlargest(5,   'abs_error')
```

Print as table with columns: `user_idx`, `isbn_idx`, `Book-Rating`, `pred`, `error`.

**Part 3: Top-N recommendations for sample users**

For 3 sample users (highest-activity users in train), generate top-N predicted ratings among books they have NOT rated in train:

```python
train_rated = train_df.groupby('user_idx')['isbn_idx'].apply(set).to_dict()
all_books   = set(range(stats['n_books']))

for user_idx in sample_users:
    unrated = all_books - train_rated.get(user_idx, set())
    preds   = [(b, algo.predict(user_idx, b).est) for b in unrated]
    top_n   = sorted(preds, key=lambda x: -x[1])[:TOP_N]
    # decode isbn_idx → ISBN string via idx_to_isbn
```

Print as table per user: `isbn_idx`, `ISBN`, `predicted_rating`.

**Conclusion cell:** error distribution shape, cold-start note (0 unseen users/books in test means all test interactions are predictable).

### Section 5 — Resumen Final

Summary table (markdown):

| Métrica | Valor |
|---|---|
| Algoritmo | SVD (Simon Funk) — scikit-surprise |
| Usuarios | 7,025 |
| Libros | 9,432 |
| Train interactions | 94,934 |
| Val RMSE | (from output) |
| Val MAE | (from output) |
| Test RMSE | (from output) |
| Test MAE | (from output) |
| n_factors | 100 |
| n_epochs | 20 |

Checklist for notebook 04:
- Load `data/processed/model_svd.pkl`
- Load `data/processed/train.parquet` and mappings
- Implement content-based or hybrid recommendations
- Evaluate beyond RMSE: Precision@K, Recall@K on test

---

## Dependencies

- `scikit-surprise` — `uv add scikit-surprise`
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `pickle`, `json` — already installed

---

## Non-Goals

- No hyperparameter tuning / grid search
- No user/item metadata (content features)
- No implicit feedback modeling
- No ALS or NMF (SVD only)
- No deployment / serving layer
