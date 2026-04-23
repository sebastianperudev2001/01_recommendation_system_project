# Sistema de Recomendación de Libros

Pipeline completo de filtrado colaborativo entrenado sobre el dataset Book-Crossing: desde el análisis exploratorio hasta la evaluación y presentación de resultados con recomendaciones de negocio.

---

## Descripción del Proyecto

Sistema de recomendación personalizado para una librería online con **9,432 títulos** y **7,025 usuarios activos**. El modelo SVD (Singular Value Decomposition) se entrena sobre **118,668 ratings explícitos** (escala 1–10) y se evalúa contra un baseline de popularidad.

### Resultados Principales

| Métrica | SVD | Popularidad |
|---|---|---|
| Test RMSE | 1.5321 | — |
| Test MAE | 1.1754 | — |
| Precision@10 | 0.0012 | **0.0049** |
| NDCG@10 | 0.0032 | **0.0160** |
| Coverage@10 | **2.8%** | 0.2% |

El SVD expone **14× más títulos únicos** que el ranking de popularidad, activando el catálogo long-tail de la librería.

---

## Dataset

**Book-Crossing Dataset** — ratings explícitos de libros recopilados de la comunidad Book-Crossing.

| Archivo | Descripción |
|---|---|
| `data/Books.csv` | Metadatos: ISBN, título, autor, año, editorial |
| `data/Ratings.csv` | Ratings explícitos usuario-libro (escala 1–10) |
| `data/Users.csv` | Demografía de usuarios (edad, localización) |

---

## Pipeline

```
NB01 — EDA          NB02 — Data Prep       NB03 — Modelo SVD     NB04 — Evaluación     NB05 — Presentación
───────────────     ──────────────────     ─────────────────     ──────────────────    ───────────────────
Perfil dataset  ──▶ k-core (k≥5)      ──▶ n_factors=100     ──▶ Precision@K       ──▶ Demo + Negocio
118,668 ratings     80/10/10 split         RMSE = 1.5321         Coverage@K
                    94,934 train           MAE  = 1.1754         SVD vs Popularidad
```

### Notebooks

| Notebook | Descripción | Artefactos generados |
|---|---|---|
| `01_eda.ipynb` | Análisis exploratorio: distribución de ratings, actividad de usuarios, popularidad de libros | Figuras en `data/` |
| `02_data_preparation.ipynb` | Filtrado k-core (k≥5), splits 80/10/10, mapeo de IDs | `train.parquet`, `val.parquet`, `test.parquet`, `user_id_map.pkl`, `isbn_map.pkl` |
| `03_model_cf.ipynb` | Entrenamiento SVD con scikit-surprise, búsqueda de hiperparámetros | `model_svd.pkl` |
| `04_evaluation.ipynb` | Evaluación de ranking: Precision@K, Recall@K, NDCG@K, Coverage@K — SVD vs Popularidad | — |
| `05_presentation.ipynb` | Resumen ejecutivo, demo de recomendaciones con títulos reales, recomendaciones de negocio | — |

---

## Estructura del Proyecto

```
01_recommendation_system_project/
├── data/
│   ├── Books.csv                  # Metadatos de libros
│   ├── Ratings.csv                # Ratings usuario-libro
│   ├── Users.csv                  # Demografía de usuarios
│   └── processed/
│       ├── train.parquet          # 94,934 interacciones de entrenamiento
│       ├── val.parquet            # 11,867 interacciones de validación
│       ├── test.parquet           # 11,867 interacciones de prueba
│       ├── model_svd.pkl          # Modelo SVD entrenado
│       ├── user_id_map.pkl        # Mapeo User-ID → user_idx
│       ├── isbn_map.pkl           # Mapeo ISBN → isbn_idx
│       └── dataset_stats.json     # Estadísticas del dataset
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_cf.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_presentation.ipynb
├── docs/
│   └── superpowers/
│       ├── specs/                 # Especificaciones de diseño
│       └── plans/                 # Planes de implementación
└── README.md
```

---

## Instalación y Uso

**Requisitos:** Python 3.12, [uv](https://github.com/astral-sh/uv)

```bash
# Instalar dependencias
uv sync

# Ejecutar un notebook
.venv/bin/jupyter notebook notebooks/01_eda.ipynb
```

**Dependencias principales:** `scikit-surprise`, `pandas`, `numpy`, `matplotlib`, `pyarrow`

---

## Recomendaciones de Negocio

1. **Homepage personalizada** — reemplazar "Más vendidos" por Top-10 SVD para usuarios con ≥5 ratings
2. **Fallback por popularidad** — usuarios con <5 ratings reciben ranking global (cold-start)
3. **Optimizar para ranking** — migrar de SVD (RMSE) a BPR (Bayesian Personalized Ranking) en la siguiente iteración
4. **A/B test antes de escalar** — medir conversión real (clicks → compra) antes de invertir en infraestructura

---

## Limitaciones

- SVD minimiza RMSE, no Precision@K — las métricas de ranking son subóptimas por diseño
- Cold-start real: usuarios nuevos en producción no tienen historial suficiente para SVD
- Solo ratings explícitos: no se usa comportamiento implícito (clicks, tiempo en página)
- Metadatos de libros no incorporados al modelo (solo usados en la demo de presentación)
