# EDA Notebook Design — Book Recommendation System

**Date:** 2026-04-21
**Dataset:** Book-Crossing (Kaggle — arashnic)
**Goal:** Exploratory analysis of ratings and content features to support a Collaborative Filtering recommendation model

---

## Context

This notebook is Step 1 of a 5-step recommendation system project. The output is not just visualizations — it is a set of **actionable preprocessing decisions** that feed directly into Step 2 (data preparation for CF modeling).

The target model is **Collaborative Filtering** (Matrix Factorization / SVD). This shapes every analysis decision: we care about the user-item interaction matrix, sparsity, rating signal quality, and cold-start thresholds.

---

## Dataset Schema

| Table | Rows (approx) | Key Fields |
|---|---|---|
| `Books.csv` | 271,379 | ISBN, Book-Title, Book-Author, Year-Of-Publication, Publisher |
| `Ratings.csv` | 1,149,780 | User-ID, ISBN, Book-Rating (0–10) |
| `Users.csv` | 278,858 | User-ID, Location, Age (nullable) |

**Key design decision on ratings:** `Book-Rating = 0` is **not** an implicit signal. It means the user has no knowledge of the book's existence. It is missing data encoded as 0. All analysis distinguishes 0s from explicit ratings (1–10).

---

## File

**Notebook path:** `notebooks/01_eda.ipynb`

**Dependencies to add via `uv add`:** `matplotlib`, `seaborn`, `numpy`

---

## Notebook Structure

### Section 0 — Setup
- Imports, path config, global plot style (consistent palette across all figures)
- Variable naming convention: `books_df`, `ratings_df`, `users_df`

### Section 1 — Context and Objective
- Markdown: what is Collaborative Filtering and why Book-Crossing is appropriate
- Textual diagram of table relationships (ISBN and User-ID as join keys)
- Explicit goal statement: *"By the end of this EDA we will have the filtering decisions needed to build the user-item matrix for CF"*

### Section 2 — Data Loading and Quality
- `df.shape`, `df.info()`, `df.dtypes` for all 3 tables
- Null counts and percentages per column (heatmap of nulls)
- Duplicate detection: duplicate ISBNs in Books, duplicate (User-ID, ISBN) pairs in Ratings
- Anomalous values: publication years out of range, impossible ages in Users
- **Conclusion cell:** summary of data quality issues and how they will be addressed

### Section 3 — Ratings Analysis
- Histogram of full rating distribution (0–10) with visual separator between 0 and 1
- Quantification: percentage of ratings = 0 vs explicit (1–10)
- Histogram of explicit ratings only (1–10) with descriptive statistics
- **Conclusion cell:** rating=0 is absent data → will be filtered before CF; calculated real sparsity of the matrix using only explicit ratings

### Section 4 — User Analysis
- Distribution of ratings per user (expected long-tail): histogram + percentile table (p25, p50, p75, p90, p99)
- Top 10 most active users by rating count
- Age distribution (null handling explicit), top 10 countries/cities extracted from Location string
- **Conclusion cell:** recommended minimum ratings per user threshold (k) to mitigate cold-start

### Section 5 — Book Analysis
- Distribution of ratings per book (long-tail): histogram + percentile table
- Top 10 most rated books (popularity) and top 10 highest-rated books (quality, minimum threshold applied)
- Distribution by Year-of-Publication, top 10 authors, top 10 publishers
- **Conclusion cell:** recommended minimum ratings per book threshold (k) for cold-start

### Section 6 — User-Item Matrix
- Sparsity calculation: `1 - (nnz / (n_users * n_books))` on explicit ratings only
- Heatmap visualization of a dense submatrix: top 50 users × top 50 books
- Cold-start quantification: users with < k ratings and books with < k ratings, for k ∈ {5, 10, 20}
- **Conclusion cell:** recommended k value and resulting dataset size after filtering

### Section 7 — Conclusions and Preprocessing Decisions
- Summary table with columns: Decision | Justification | Impact on dataset size
- Actionable checklist for notebook 02 (data preparation)

---

## Presentation Conventions

- Every figure has: title, labeled axes, data source note
- Consistent color palette across all plots (defined once in Section 0)
- Each section ends with a dedicated markdown conclusion cell with bullet points connecting findings to CF modeling decisions
- Formal narrative style: written for a technical portfolio audience

---

## Non-Goals

- No model training in this notebook
- No text/NLP analysis of book titles or review text
- No image processing of book cover URLs
- No hyperparameter tuning recommendations (deferred to notebook 03)
