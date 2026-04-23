# Presentation Notebook Design — Book Recommendation System

**Date:** 2026-04-22
**Notebook:** `notebooks/05_presentation.ipynb`
**Prerequisite:** All 4 prior notebooks complete. Key artifacts in `data/processed/`.
**Goal:** Present the full recommendation system pipeline with business results, a live demo, and concrete business recommendations for an online bookstore. Audience: academic evaluator (technical) + business stakeholder (non-technical).

---

## Context

Final notebook in a 5-step book recommendation system project. Consolidates findings from:

| Notebook | Key Output |
|---|---|
| 01 — EDA | Dataset profile: 7,025 users, 9,432 books, 118,668 interactions, ratings 1–10 |
| 02 — Data Prep | k-core filtering (k_min=5), 80/10/10 train/val/test split |
| 03 — SVD Model | Test RMSE=1.5321, Test MAE=1.1754 |
| 04 — Evaluation | SVD Coverage@10=2.8% vs Popularity 0.2%; Popularity wins on Precision/Recall/NDCG |

**New input:** `data/Books.csv` — book metadata with columns: `ISBN`, `Book-Title`, `Book-Author`, `Year-Of-Publication`, `Publisher`, `Image-URL-S/M/L`

**Output files:** None — notebook is self-contained.

---

## Parameters

```python
TOP_N = 10              # recommendations per user in demo
N_DEMO_USERS = 3        # number of users to show in demo
DATA_DIR = "../data/processed"
RAW_DATA_DIR = "../data"
```

---

## Notebook Structure

### Section 0 — Setup

- Imports: `pandas`, `numpy`, `pickle`, `json`, `matplotlib`, `seaborn`, `warnings`
- Parameters cell
- Load `dataset_stats.json`, `model_svd.pkl`, `train.parquet`, `test.parquet`, `user_id_map.pkl`, `isbn_map.pkl`
- Load `data/Books.csv` → build `isbn_to_meta`: `{isbn_idx -> {'title': str, 'author': str, 'year': str}}`
- Build `train_rated`: `{user_idx -> set(isbn_idx)}`
- Extract SVD matrices: `mu, bu, bi, pu, qi`, precompute `inner_iid_arr`

### Section 1 — Resumen Ejecutivo

**Markdown only — no code cells.** Written for a non-technical business stakeholder.

Content:
```
## 🏪 Sistema de Recomendación de Libros — Resumen Ejecutivo

**Problema:** Una librería online con 9,432 títulos y 7,025 usuarios activos
necesita un sistema de recomendación personalizado para reducir fricción de
búsqueda y aumentar descubrimiento de títulos de catálogo largo.

**Solución implementada:** Filtrado colaborativo (SVD) entrenado sobre
118,668 interacciones explícitas (ratings 1–10).

### Hallazgos Clave

- El modelo predice ratings con error promedio de **1.17 puntos** (MAE) —
  suficiente para ordenar recomendaciones personalizadas
- El modelo personalizado expone **14× más títulos únicos** que el ranking
  de popularidad (cobertura: 2.8% vs 0.2%) — activa el catálogo long-tail
- El **87% de usuarios** tienen al menos un libro relevante (rating ≥7) en
  el período de prueba — alta proporción de usuarios satisfacibles
- El baseline de popularidad supera en Precision@K — el modelo SVD actual
  requiere optimización específica para ranking Top-N

### Recomendaciones (ver Sección 5 para detalle)
1. Implementar homepage personalizada con Top-10 SVD por usuario
2. Usar popularidad como fallback para usuarios nuevos (<5 ratings)
3. Optimizar modelo para ranking (BPR) en la siguiente iteración
4. A/B test para cuantificar impacto en conversión antes de escalar
```

### Section 2 — Pipeline Overview

Markdown diagram of the 5-step pipeline:

```
EDA (NB01) → Data Prep (NB02) → SVD Model (NB03) → Evaluación (NB04) → Presentación (NB05)
```

Code cell: consolidated metrics table printed dynamically using real variables.

```python
print("MÉTRICAS CONSOLIDADAS — Pipeline Completo")
print("=" * 55)
# Rating prediction metrics (from NB03, hardcoded)
# Ranking metrics (from NB04, recomputed or hardcoded)
```

### Section 3 — Análisis Técnico

**Code cells:**

1. Print consolidated metrics table (RMSE, MAE, Precision@K, Recall@K, NDCG@K, Coverage@K for SVD and Popularity at K=[5,10,20])
2. Bar chart: SVD vs Popularity for Precision@10, Recall@10, NDCG@10 (single grouped bar chart, 3 metrics)
3. Conclusion markdown: explain why SVD underperforms Popularity on ranking metrics (trained for RMSE, not Top-N ranking) and why Coverage advantage matters for a bookstore (long-tail exposure)

### Section 4 — Demo de Recomendaciones

**Goal:** Show Top-10 SVD recommendations for 3 most active train users, with real book titles.

**Step 1: Load book metadata**
```python
books_df = pd.read_csv(f"{RAW_DATA_DIR}/Books.csv", sep=';', encoding='latin-1',
                       on_bad_lines='skip', low_memory=False)
books_df.columns = ['ISBN','Title','Author','Year','Publisher','URL_S','URL_M','URL_L']
isbn_to_meta = {}
for isbn_idx, isbn in idx_to_isbn.items():
    row = books_df[books_df['ISBN'] == isbn]
    if not row.empty:
        isbn_to_meta[isbn_idx] = {
            'title':  row.iloc[0]['Title'][:45],
            'author': row.iloc[0]['Author'][:25],
            'year':   str(row.iloc[0]['Year'])
        }
```

**Step 2: Select 3 most active train users**
```python
user_activity = train_df.groupby('user_idx').size().sort_values(ascending=False)
demo_users = user_activity.head(N_DEMO_USERS).index.tolist()
```

**Step 3: Generate and display Top-10 per user**

For each user:
- Get candidates = all_books - train_rated[user]
- Score with `svd_score_fn` (batch numpy)
- Take top 10 by score
- Display formatted table: Rank | Título | Autor | Año | Score SVD

**Output format per user:**
```
Usuario demo #1 — user_idx=XXXX | XXX ratings en train
─────────────────────────────────────────────────────────────────────
Rank  Título                                        Autor              Año   Score
  1   Harry Potter and the Sorcerer's Stone         J.K. Rowling       1997  8.43
  2   The Da Vinci Code                             Dan Brown          2003  8.21
  ...
```

### Section 5 — Recomendaciones de Negocio

**Markdown only.** 4 concrete business recommendations:

**1. Homepage personalizada con Top-10 SVD**
- *Observación:* SVD cubre 14× más títulos únicos que popularidad
- *Impacto:* Reduce tiempo de búsqueda; expone títulos de nicho con mayor margen
- *Acción:* Reemplazar sección "Más vendidos" por carrusel personalizado para usuarios autenticados

**2. Popularidad como fallback para usuarios nuevos**
- *Observación:* Popularity supera a SVD en Precision@K; SVD requiere historial mínimo
- *Impacto:* Evitar cold-start degradation en la experiencia de usuarios nuevos
- *Acción:* Si usuario tiene <5 ratings → servir top popularidad; si ≥5 → SVD personalizado

**3. Optimizar modelo para ranking (BPR)**
- *Observación:* SVD fue entrenado para minimizar RMSE, no para optimizar Top-N
- *Impacto:* BPR (Bayesian Personalized Ranking) duplicaría o triplicaría Precision@K
- *Acción:* Siguiente iteración: entrenar BPR con mismos datos; comparar Precision@10

**4. A/B test antes de escalar**
- *Observación:* Las métricas offline (Precision@K) no garantizan mejora en conversión
- *Impacto:* Cuantificar ROI real del sistema antes de invertir en infraestructura
- *Acción:* Lanzar recomendaciones al 20% del tráfico; medir clicks → compra vs. control

### Section 6 — Limitaciones y Próximos Pasos

**Limitaciones (markdown):**
- SVD minimiza RMSE, no Precision@K — métricas de ranking son subóptimas por diseño
- Cold-start real: k-core filtering garantiza ≥5 ratings en evaluación, pero usuarios nuevos en producción no tienen histórico
- Solo ratings explícitos: no se usa comportamiento implícito (views, clicks, tiempo en página)
- Metadatos de libros no utilizados: título, autor, género podrían mejorar recomendaciones con content-based features

**Próximos pasos (markdown):**
1. **BPR / LightFCN** — modelos diseñados específicamente para ranking Top-N
2. **Hybrid model** — combinar SVD (colaborativo) + TF-IDF sobre títulos/autores (content-based)
3. **Implicit feedback** — incorporar clicks y vistas como señal débil de preferencia
4. **Re-ranking** — post-procesar Top-N para diversidad y novedad antes de servir al usuario

---

## Dependencies

- `pandas`, `numpy`, `matplotlib`, `seaborn`, `pickle`, `json` — already installed
- `data/Books.csv` — present in repo (untracked, confirmed in git status)
- No new pip installs required

---

## Non-Goals

- No new model training
- No interactive widget (demo is static, 3 fixed users)
- No web deployment
- No image display (URLs available but not rendered in Jupyter)
