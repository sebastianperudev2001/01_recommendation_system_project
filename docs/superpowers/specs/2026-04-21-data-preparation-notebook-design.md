# Data Preparation Notebook Design — Book Recommendation System

**Date:** 2026-04-21
**Notebook:** `notebooks/02_data_preparation.ipynb`
**Prerequisite:** `notebooks/01_eda.ipynb` (EDA completed, decisions validated with real data)
**Goal:** Apply EDA decisions to produce clean, encoded, split-ready datasets for a Collaborative Filtering model

---

## Context

This is Step 2 of a 5-step recommendation system project. The EDA notebook established the following decisions from real data:

| Decision | Real value |
|---|---|
| Filter `Book-Rating == 0` | Removes 716,109 rows (62.3%) → 433,671 explicit ratings remain |
| Cold-start filter: users with ≥ k ratings | k=5 → retains ~14,220 users (18.3%) |
| Cold-start filter: books with ≥ k ratings | k=5 → retains ~14,535 books (7.8%) |
| Estimated interactions after filtering | ~152,280 (35.1% of explicit) |
| Duplicates | 0 — no deduplication needed |
| Age / Location | Not used as features in CF |

The target model is **Collaborative Filtering (Matrix Factorization / SVD)**. The output of this notebook is the input to notebook 03.

---

## Parameters (centralized, top of notebook)

```python
K_MIN       = 5     # cold-start minimum ratings per user and book
SPLIT_SEED  = 42    # reproducibility
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
# TEST_RATIO = 0.10 (implicit: remainder)
DATA_DIR    = "../data"
OUTPUT_DIR  = "../data/processed"
```

All tunable decisions live here. Changing `K_MIN` or `SPLIT_SEED` and re-running the notebook produces a new consistent dataset without touching any other cell.

---

## Output Files

All outputs saved to `data/processed/`:

| File | Format | Contents |
|---|---|---|
| `train.parquet` | Parquet | 80% of interactions: `user_idx`, `isbn_idx`, `Book-Rating` |
| `val.parquet` | Parquet | 10% |
| `test.parquet` | Parquet | 10% |
| `user_id_map.pkl` | Pickle | `dict {User-ID (str) → user_idx (int)}` |
| `isbn_map.pkl` | Pickle | `dict {ISBN (str) → isbn_idx (int)}` |
| `dataset_stats.json` | JSON | Metadata: n_users, n_books, n_interactions per split, k_min, seed, date |

---

## Notebook Structure

### Section 0 — Setup
- Imports: `pandas`, `numpy`, `sklearn`, `pickle`, `json`, `os`, `matplotlib`, `seaborn`
- Create `OUTPUT_DIR` with `os.makedirs(OUTPUT_DIR, exist_ok=True)`
- All parameters in a single config cell (see above)
- Print confirmation of config

### Section 1 — Carga y Filtrado

**Step 1: Load CSVs**
```python
books_df   = pd.read_csv(f"{DATA_DIR}/Books.csv", low_memory=False)
ratings_df = pd.read_csv(f"{DATA_DIR}/Ratings.csv")
users_df   = pd.read_csv(f"{DATA_DIR}/Users.csv")
```

**Step 2: Filter rating = 0**
- Remove rows where `Book-Rating == 0`
- Print before/after counts and % removed

**Step 3: Iterative cold-start filtering**
Apply k-core filtering iteratively until convergence:
```
while True:
    filter users with < K_MIN ratings
    filter books with < K_MIN ratings
    if no rows removed: break
```
This is necessary because filtering users can drop books below K_MIN and vice versa. Iterate until stable.
- Print iterations, rows removed per iteration, final shape

**Conclusion cell:** real counts after filtering, % retained vs. EDA expectations

### Section 2 — Encoding

**Step 1: Build mappings**
- `user_id_map`: sort users by descending rating count, assign index 0, 1, 2, ...
- `isbn_map`: sort books by descending rating count, assign index 0, 1, 2, ...
- Ordering by frequency ensures the most active users/books get low indices (useful for debugging)

**Step 2: Apply encoding**
- Add `user_idx` and `isbn_idx` columns to the filtered DataFrame
- Drop original `User-ID` and `ISBN` columns after encoding
- Keep only: `user_idx`, `isbn_idx`, `Book-Rating`

**Step 3: Verify encoding**
- Assert indices are contiguous: `set(df.user_idx) == set(range(n_users))`
- Assert no nulls in encoded columns
- Print n_users, n_books, n_interactions

**Conclusion cell:** encoding verified, dimensions of the interaction matrix

### Section 3 — Split Global 80/10/10

Using `sklearn.model_selection.train_test_split` with `random_state=SPLIT_SEED`:

```python
train_df, temp_df = train_test_split(df, test_size=0.20, random_state=SPLIT_SEED)
val_df, test_df   = train_test_split(temp_df, test_size=0.50, random_state=SPLIT_SEED)
```

- Reset index on all three splits
- Print shape and exact ratio of each split
- Verify: `len(train) + len(val) + len(test) == len(df)`

**Conclusion cell:** split sizes confirmed, seed recorded for reproducibility

### Section 4 — Validación Completa

**Check 1 — No leakage:**
```python
train_pairs = set(zip(train_df.user_idx, train_df.isbn_idx))
val_overlap  = set(zip(val_df.user_idx,  val_df.isbn_idx))  & train_pairs
test_overlap = set(zip(test_df.user_idx, test_df.isbn_idx)) & train_pairs
assert len(val_overlap)  == 0, f"Leakage in val: {len(val_overlap)} pairs"
assert len(test_overlap) == 0, f"Leakage in test: {len(test_overlap)} pairs"
```

**Note on expected result:** With a global random split (not user-based), leakage IS expected and acceptable — the same (user, book) pair can appear in both train and test by design. The assert here will likely fail and should be replaced with a **report** (not an error) of overlap percentage. Document this as a known characteristic of global random splits. For future model improvements, a user-based split would eliminate this.

**Check 2 — Coverage:**
- % of val users that appear in train
- % of test users that appear in train
- % of val books that appear in train
- % of test books that appear in train
- Report (not assert) any users/books in val/test absent from train (cold-start cases)

**Check 3 — Rating distribution per split:**
- Mean, std, min, max of `Book-Rating` in train/val/test
- Bar chart comparing rating distributions across splits (should be similar)

**Check 4 — Sparsity per split:**
- `sparsity = 1 - nnz / (n_users * n_books)` for each split
- Report as informational metric

**Conclusion cell:** validation results summary, any cold-start cases flagged

### Section 5 — Exportación

```python
train_df.to_parquet(f"{OUTPUT_DIR}/train.parquet", index=False)
val_df.to_parquet(f"{OUTPUT_DIR}/val.parquet",     index=False)
test_df.to_parquet(f"{OUTPUT_DIR}/test.parquet",   index=False)

with open(f"{OUTPUT_DIR}/user_id_map.pkl", "wb") as f:
    pickle.dump(user_id_map, f)
with open(f"{OUTPUT_DIR}/isbn_map.pkl", "wb") as f:
    pickle.dump(isbn_map, f)
```

Save `dataset_stats.json`:
```python
stats = {
    "k_min": K_MIN,
    "split_seed": SPLIT_SEED,
    "train_ratio": TRAIN_RATIO,
    "n_users": int(n_users),
    "n_books": int(n_books),
    "n_train": len(train_df),
    "n_val": len(val_df),
    "n_test": len(test_df),
    "date": "2026-04-21"
}
```

Verify all 6 files exist and print their sizes.

**Conclusion cell:** outputs confirmed, paths listed for notebook 03

### Section 6 — Resumen Final

Summary table (markdown):

| Métrica | Valor |
|---|---|
| Usuarios en modelo | n_users |
| Libros en modelo | n_books |
| Interacciones totales | n_interactions |
| Train / Val / Test | n_train / n_val / n_test |
| Cold-start threshold | k=5 |
| Split seed | 42 |

Checklist for notebook 03:
- Load `train.parquet`, `val.parquet`, `test.parquet` from `data/processed/`
- Load `user_id_map.pkl` and `isbn_map.pkl`
- Input shape: `n_users × n_books` sparse matrix
- Target: minimize RMSE on val set (explicit ratings 1–10)
- Evaluation: RMSE + MAE on test set

---

## Dependencies

- `pyarrow` — Parquet support (add via `uv add pyarrow`)
- `scikit-learn` — already installed (train_test_split)
- `pandas`, `numpy`, `matplotlib`, `seaborn` — already installed

---

## Non-Goals

- No feature engineering (no TF-IDF on titles, no author embeddings)
- No normalization of ratings (handled in model if needed)
- No data augmentation
- No user/book metadata joined to the interaction matrix
