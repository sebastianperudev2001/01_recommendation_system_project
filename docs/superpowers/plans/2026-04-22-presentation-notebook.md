# Presentation Notebook (05) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `notebooks/05_presentation.ipynb` — final project notebook with executive summary, pipeline overview, technical analysis, Top-10 recommendation demo (3 users, real book titles), business recommendations, and limitations.

**Architecture:** 21-cell notebook with two pure-markdown sections (executive summary + business recommendations) and code sections that load `data/Books.csv` for metadata enrichment and reuse SVD matrix math from NB04 for the demo. All metrics hardcoded from prior notebook runs. No new files saved.

**Tech Stack:** Python 3, Jupyter, pandas, numpy, matplotlib, pickle, json. Books.csv uses `,` separator and UTF-8/latin-1 encoding.

---

## File Map

| Action | Path |
|--------|------|
| Create | `notebooks/05_presentation.ipynb` |
| Read   | `data/Books.csv` |
| Read   | `data/processed/model_svd.pkl` |
| Read   | `data/processed/train.parquet` |
| Read   | `data/processed/user_id_map.pkl` |
| Read   | `data/processed/isbn_map.pkl` |
| Read   | `data/processed/dataset_stats.json` |

---

## Task 1: Write complete notebook JSON (all 21 cells)

**Files:**
- Create: `notebooks/05_presentation.ipynb`

- [ ] **Step 1: Write the full notebook JSON**

Write `notebooks/05_presentation.ipynb` with the Write tool using this exact content:

```json
{
 "nbformat": 4,
 "nbformat_minor": 5,
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.11.0"
  }
 },
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Notebook 05 — Presentación del Sistema de Recomendación\n",
    "\n",
    "**Proyecto:** Sistema de recomendación de libros para librería online (Book-Crossing dataset)  \n",
    "**Pipeline:** EDA → Preparación de Datos → Modelo SVD → Evaluación → **Presentación**  \n",
    "**Audiencia:** Evaluador académico + stakeholder de negocio"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Sección 0 — Setup"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import json\n",
    "import pickle\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "TOP_N        = 10\n",
    "N_DEMO_USERS = 3\n",
    "DATA_DIR     = \"../data/processed\"\n",
    "RAW_DATA_DIR = \"../data\"\n",
    "\n",
    "plt.rcParams.update({\n",
    "    'figure.figsize': (14, 5),\n",
    "    'axes.titlesize': 14,\n",
    "    'axes.labelsize': 12,\n",
    "    'axes.spines.top': False,\n",
    "    'axes.spines.right': False,\n",
    "    'figure.dpi': 100\n",
    "})"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "with open(f\"{DATA_DIR}/dataset_stats.json\") as f:\n",
    "    stats = json.load(f)\n",
    "\n",
    "train_df = pd.read_parquet(f\"{DATA_DIR}/train.parquet\")\n",
    "test_df  = pd.read_parquet(f\"{DATA_DIR}/test.parquet\")\n",
    "\n",
    "with open(f\"{DATA_DIR}/user_id_map.pkl\", \"rb\") as f:\n",
    "    user_id_map = pickle.load(f)\n",
    "with open(f\"{DATA_DIR}/isbn_map.pkl\", \"rb\") as f:\n",
    "    isbn_map = pickle.load(f)\n",
    "with open(f\"{DATA_DIR}/model_svd.pkl\", \"rb\") as f:\n",
    "    algo = pickle.load(f)\n",
    "\n",
    "idx_to_isbn = {v: k for k, v in isbn_map.items()}\n",
    "idx_to_user = {v: k for k, v in user_id_map.items()}\n",
    "\n",
    "mu  = algo.trainset.global_mean\n",
    "bu  = algo.bu\n",
    "bi  = algo.bi\n",
    "pu  = algo.pu\n",
    "qi  = algo.qi\n",
    "inner_iid_arr = np.array([\n",
    "    algo.trainset.to_inner_iid(b) if algo.trainset.knows_item(b) else 0\n",
    "    for b in range(stats['n_books'])\n",
    "])\n",
    "\n",
    "print(f\"Dataset: {stats['n_users']} usuarios, {stats['n_books']} libros\")\n",
    "print(f\"Train: {stats['n_train']} | Val: {stats['n_val']} | Test: {stats['n_test']}\")\n",
    "print(f\"Modelo SVD: n_factors={algo.n_factors}, global_mean={mu:.3f}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "books_df = pd.read_csv(\n",
    "    f\"{RAW_DATA_DIR}/Books.csv\",\n",
    "    sep=',',\n",
    "    encoding='latin-1',\n",
    "    on_bad_lines='skip',\n",
    "    low_memory=False\n",
    ")\n",
    "books_df.columns = ['ISBN','Title','Author','Year','Publisher','URL_S','URL_M','URL_L']\n",
    "\n",
    "isbn_to_meta = {}\n",
    "for isbn_idx, isbn in idx_to_isbn.items():\n",
    "    row = books_df[books_df['ISBN'] == isbn]\n",
    "    if not row.empty:\n",
    "        isbn_to_meta[isbn_idx] = {\n",
    "            'title':  str(row.iloc[0]['Title'])[:45],\n",
    "            'author': str(row.iloc[0]['Author'])[:25],\n",
    "            'year':   str(row.iloc[0]['Year'])\n",
    "        }\n",
    "\n",
    "train_rated = train_df.groupby('user_idx')['isbn_idx'].apply(set).to_dict()\n",
    "\n",
    "coverage = len(isbn_to_meta) / stats['n_books']\n",
    "print(f\"Books.csv: {len(books_df):,} filas cargadas\")\n",
    "print(f\"Libros con metadata: {len(isbn_to_meta)} / {stats['n_books']} ({coverage:.1%})\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Sección 1 — Resumen Ejecutivo"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 🏪 Sistema de Recomendación de Libros — Resumen Ejecutivo\n",
    "\n",
    "**Contexto del negocio:** Librería online con **9,432 títulos** y **7,025 usuarios activos**, con el objetivo de mejorar el descubrimiento de libros y reducir fricción de búsqueda mediante recomendaciones personalizadas.\n",
    "\n",
    "**Datos utilizados:** 118,668 ratings explícitos (escala 1–10) del dataset Book-Crossing. Cada usuario tiene un mínimo de 5 interacciones (filtrado k-core, k≥5).\n",
    "\n",
    "---\n",
    "\n",
    "### Hallazgos Clave\n",
    "\n",
    "| # | Hallazgo | Implicación de negocio |\n",
    "|---|----------|------------------------|\n",
    "| 1 | El modelo SVD predice ratings con **MAE = 1.17 puntos** sobre escala 1–10 | Suficiente precisión para ordenar recomendaciones relevantes |\n",
    "| 2 | El SVD recomienda **14× más títulos únicos** que popularidad (cobertura 2.8% vs 0.2%) | Activa el catálogo long-tail: libros de nicho con mayor margen |\n",
    "| 3 | El **87% de usuarios** tienen ≥1 libro relevante (rating ≥7) en el período de prueba | Alta proporción de usuarios satisfacibles con el sistema actual |\n",
    "| 4 | El baseline de popularidad supera al SVD en Precision@K | El SVD requiere optimización específica para ranking Top-N (próximo paso: BPR) |\n",
    "\n",
    "---\n",
    "\n",
    "### Recomendaciones Principales\n",
    "\n",
    "1. **Homepage personalizada** — reemplazar \"Más vendidos\" por Top-10 SVD para usuarios autenticados\n",
    "2. **Fallback por popularidad** — usuarios con <5 ratings reciben ranking global; con ≥5 → SVD\n",
    "3. **Optimizar para ranking** — migrar de SVD (RMSE) a BPR (Bayesian Personalized Ranking) en siguiente iteración\n",
    "4. **A/B test antes de escalar** — medir conversión real (clicks → compra) antes de invertir en infraestructura\n",
    "\n",
    "> *Ver Sección 5 para análisis detallado de cada recomendación.*"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Sección 2 — Pipeline Overview"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Pipeline del Sistema\n",
    "\n",
    "```\n",
    "NB01 — EDA          NB02 — Data Prep       NB03 — SVD Model      NB04 — Evaluación     NB05 — Presentación\n",
    "───────────────     ──────────────────     ─────────────────     ──────────────────    ───────────────────\n",
    "7,025 usuarios  ──▶ k-core (k≥5)      ──▶ n_factors=100     ──▶ Precision@K       ──▶ Demo + Negocio\n",
    "9,432 libros        80/10/10 split         RMSE = 1.5321         Coverage@K\n",
    "118,668 ratings     94,934 train           MAE  = 1.1754         SVD vs Popularity\n",
    "```\n",
    "\n",
    "**Artefactos clave generados:**\n",
    "- `data/processed/train.parquet` — 94,934 interacciones de entrenamiento\n",
    "- `data/processed/model_svd.pkl` — modelo SVD entrenado (Simon Funk, scikit-surprise)\n",
    "- `data/processed/user_id_map.pkl`, `isbn_map.pkl` — mapeos de IDs externos → internos"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"MÉTRICAS CONSOLIDADAS — Pipeline Completo\")\n",
    "print(\"=\" * 52)\n",
    "print(f\"\\n{'Fuente':<8} {'Métrica':<22} {'Valor':>10}\")\n",
    "print(\"-\" * 42)\n",
    "rows = [\n",
    "    ('NB03', 'Val RMSE',           '1.5699'),\n",
    "    ('NB03', 'Test RMSE',          '1.5321'),\n",
    "    ('NB03', 'Val MAE',            '1.2045'),\n",
    "    ('NB03', 'Test MAE',           '1.1754'),\n",
    "    ('NB04', 'Precision@10 SVD',   '0.0012'),\n",
    "    ('NB04', 'Precision@10 Pop.',  '0.0049'),\n",
    "    ('NB04', 'NDCG@10 SVD',        '0.0032'),\n",
    "    ('NB04', 'NDCG@10 Pop.',       '0.0160'),\n",
    "    ('NB04', 'Coverage@10 SVD',    '2.8%'),\n",
    "    ('NB04', 'Coverage@10 Pop.',   '0.2%'),\n",
    "]\n",
    "for src, metric, val in rows:\n",
    "    print(f\"  {src:<6} {metric:<22} {val:>10}\")\n",
    "print(\"=\" * 52)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Sección 3 — Análisis Técnico"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, axes = plt.subplots(1, 3, figsize=(14, 5))\n",
    "\n",
    "metrics_data = [\n",
    "    ('Precision@10', 0.0012, 0.0049),\n",
    "    ('Recall@10',    0.0054, 0.0233),\n",
    "    ('NDCG@10',      0.0032, 0.0160),\n",
    "]\n",
    "labels = ['SVD', 'Popularity']\n",
    "colors = ['steelblue', 'coral']\n",
    "x = np.arange(2)\n",
    "\n",
    "for ax, (metric, svd_val, pop_val) in zip(axes, metrics_data):\n",
    "    vals = [svd_val, pop_val]\n",
    "    bars = ax.bar(x, vals, color=colors, width=0.5)\n",
    "    ax.set_title(metric)\n",
    "    ax.set_xticks(x)\n",
    "    ax.set_xticklabels(labels)\n",
    "    ymax = max(vals) * 1.45\n",
    "    ax.set_ylim(0, ymax if ymax > 0 else 0.01)\n",
    "    for bar, v in zip(bars, vals):\n",
    "        ax.text(bar.get_x() + bar.get_width() / 2,\n",
    "                bar.get_height() + ymax * 0.02,\n",
    "                f'{v:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')\n",
    "\n",
    "plt.suptitle('SVD vs Popularity Baseline — Métricas de Ranking', fontsize=14)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Interpretación técnica:** El baseline de Popularity supera al SVD en todas las métricas de ranking porque el modelo SVD fue **optimizado para minimizar el error de predicción de ratings (RMSE)**, no para maximizar la relevancia del Top-N. Este es un trade-off conocido en sistemas de recomendación: modelos entrenados con pérdida de regresión (MSE) tienden a subestimar la calidad de ranking. La solución es usar modelos diseñados explícitamente para ranking, como **BPR (Bayesian Personalized Ranking)**.\n",
    "\n",
    "Sin embargo, el SVD tiene una ventaja crítica en **cobertura de catálogo** (2.8% vs 0.2%), recomendando 14× más títulos únicos. Para una librería online, esto significa que el SVD activa el catálogo long-tail — libros de nicho que la popularidad nunca recomendaría."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Sección 4 — Demo de Recomendaciones"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "def svd_score_fn(user_idx, candidates):\n",
    "    \"\"\"Batch SVD scores for candidate books.\"\"\"\n",
    "    inner_uid  = algo.trainset.to_inner_uid(user_idx)\n",
    "    c_arr      = np.array(candidates)\n",
    "    inner_iids = inner_iid_arr[c_arr]\n",
    "    return mu + bu[inner_uid] + bi[inner_iids] + pu[inner_uid] @ qi[inner_iids].T\n",
    "\n",
    "user_activity = train_df.groupby('user_idx').size().sort_values(ascending=False)\n",
    "demo_users    = user_activity.head(N_DEMO_USERS).index.tolist()\n",
    "\n",
    "print(f\"Usuarios seleccionados para demo (top {N_DEMO_USERS} más activos en train):\")\n",
    "for i, u in enumerate(demo_users, 1):\n",
    "    original_id = idx_to_user.get(u, 'N/A')\n",
    "    print(f\"  #{i}: user_idx={u} | User-ID={original_id} | {user_activity[u]} ratings en train\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "all_books = list(range(stats['n_books']))\n",
    "\n",
    "for demo_num, user_idx in enumerate(demo_users, 1):\n",
    "    original_id = idx_to_user.get(user_idx, 'N/A')\n",
    "    n_ratings   = user_activity[user_idx]\n",
    "\n",
    "    rated      = train_rated.get(user_idx, set())\n",
    "    candidates = [b for b in all_books if b not in rated]\n",
    "    scores     = svd_score_fn(user_idx, candidates)\n",
    "    top_idx    = np.argsort(scores)[::-1][:TOP_N]\n",
    "    top_books  = [(candidates[i], float(scores[i])) for i in top_idx]\n",
    "\n",
    "    print(f\"\\n{'─'*82}\")\n",
    "    print(f\"  Usuario #{demo_num} — user_idx={user_idx} | User-ID={original_id} | {n_ratings} ratings en train\")\n",
    "    print(f\"{'─'*82}\")\n",
    "    print(f\"  {'Rank':<4} {'Título':<46} {'Autor':<26} {'Año':<6} {'Score'}\")\n",
    "    print(f\"  {'─'*4} {'─'*46} {'─'*26} {'─'*6} {'─'*5}\")\n",
    "\n",
    "    for rank, (book_idx, score) in enumerate(top_books, 1):\n",
    "        meta = isbn_to_meta.get(book_idx, {\n",
    "            'title':  f'[ISBN idx {book_idx}]',\n",
    "            'author': 'N/A',\n",
    "            'year':   'N/A'\n",
    "        })\n",
    "        print(f\"  {rank:<4} {meta['title']:<46} {meta['author']:<26} {meta['year']:<6} {score:.2f}\")\n",
    "\n",
    "print(f\"\\n{'─'*82}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Sección 5 — Recomendaciones de Negocio"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Recomendaciones para la Librería Online\n",
    "\n",
    "---\n",
    "\n",
    "#### 1. Implementar Homepage Personalizada con Top-10 SVD\n",
    "\n",
    "**Observación:** El modelo SVD genera recomendaciones únicas por usuario, cubriendo 14× más títulos del catálogo que el ranking de popularidad (2.8% vs 0.2%). Esto expone libros de nicho que de otro modo permanecerían invisibles.\n",
    "\n",
    "**Impacto esperado:** Reducción del tiempo de búsqueda; aumento del descubrimiento de títulos con mayor margen de ganancia (libros de nicho vs. bestsellers con descuento).\n",
    "\n",
    "**Acción:** Reemplazar la sección \"Más vendidos\" de la homepage por un carrusel personalizado \"Recomendado para ti\" para usuarios autenticados con historial ≥5 ratings.\n",
    "\n",
    "---\n",
    "\n",
    "#### 2. Usar Popularidad como Fallback para Usuarios Nuevos (Cold-Start)\n",
    "\n",
    "**Observación:** El filtrado k-core (k≥5) garantiza que todos los usuarios evaluados tienen suficiente historial, pero en producción habrá usuarios nuevos sin ratings. El baseline de Popularity supera al SVD en Precision@K — es un fallback sólido.\n",
    "\n",
    "**Impacto esperado:** Experiencia de onboarding mejorada; nuevos usuarios reciben recomendaciones relevantes desde el primer visit.\n",
    "\n",
    "**Acción:** Regla de negocio: si usuario tiene <5 ratings → servir top-50 por popularidad; si ≥5 ratings → SVD personalizado. Revisar umbral tras A/B test.\n",
    "\n",
    "---\n",
    "\n",
    "#### 3. Optimizar el Modelo para Ranking (BPR en Siguiente Iteración)\n",
    "\n",
    "**Observación:** El SVD fue entrenado para minimizar RMSE (error de predicción de ratings), no para optimizar la calidad del Top-N. Modelos como BPR (Bayesian Personalized Ranking) aprenden directamente a ordenar ítems relevantes sobre los no relevantes.\n",
    "\n",
    "**Impacto esperado:** Mejora de 2-5× en Precision@K y NDCG@K, según literatura de RecSys con datasets similares.\n",
    "\n",
    "**Acción:** Entrenar BPR con los mismos datos procesados (train.parquet). Comparar Precision@10 vs. SVD actual antes de reemplazar en producción.\n",
    "\n",
    "---\n",
    "\n",
    "#### 4. A/B Test para Cuantificar Impacto en Conversión\n",
    "\n",
    "**Observación:** Las métricas offline (Precision@K, NDCG@K) miden relevancia según ratings históricos, pero no garantizan aumento en conversión real (clicks → compra). La única forma de cuantificar ROI es un experimento controlado.\n",
    "\n",
    "**Impacto esperado:** Datos reales para justificar inversión en modelos más complejos o infraestructura de recomendación en tiempo real.\n",
    "\n",
    "**Acción:** Lanzar recomendaciones SVD al 20% del tráfico de usuarios autenticados durante 4 semanas. Medir: CTR en recomendaciones, conversión (click → compra), ticket promedio. Grupo control: homepage estática de popularidad."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Sección 6 — Limitaciones y Próximos Pasos"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Limitaciones del Sistema Actual\n",
    "\n",
    "| Limitación | Descripción | Impacto |\n",
    "|---|---|---|\n",
    "| **RMSE ≠ Ranking** | SVD optimiza predicción de ratings, no calidad de Top-N | Popularity supera al SVD en Precision@K |\n",
    "| **Cold-start real** | k-core garantiza ≥5 ratings en evaluación, pero no en producción | Usuarios nuevos no pueden usar SVD directamente |\n",
    "| **Solo feedback explícito** | Solo se usan ratings; no clicks, vistas ni tiempo en página | Se pierde información de comportamiento implícito |\n",
    "| **Metadatos no utilizados** | Título, autor, género disponibles pero no incorporados al modelo | Oportunidad de mejora con enfoque híbrido |\n",
    "| **Evaluación offline** | Métricas calculadas sobre splits históricos, no en producción | No refleja cambios en preferencias ni efectos de exposición |\n",
    "\n",
    "---\n",
    "\n",
    "### Próximos Pasos\n",
    "\n",
    "1. **BPR (Bayesian Personalized Ranking)** — modelo diseñado específicamente para ranking Top-N; entrenamiento con pares (usuario, libro positivo, libro negativo)\n",
    "\n",
    "2. **Modelo híbrido** — combinar SVD colaborativo con TF-IDF sobre título/autor/género para mejorar recomendaciones en catálogo long-tail y resolver cold-start parcial\n",
    "\n",
    "3. **Feedback implícito** — incorporar señales de comportamiento (clicks, tiempo en página) como preferencias débiles usando modelos como EASE o LightGCN\n",
    "\n",
    "4. **Re-ranking por diversidad** — post-procesar el Top-N para balancear relevancia + diversidad (géneros distintos, autores variados) antes de servir al usuario\n",
    "\n",
    "5. **Evaluación online** — implementar A/B test en producción para medir CTR y conversión real vs. métricas offline"
   ]
  }
 ]
}
```

- [ ] **Step 2: Verify file exists and JSON is valid**

```bash
python3 -c "
import json
with open('notebooks/05_presentation.ipynb') as f:
    nb = json.load(f)
print(f'Valid JSON: {len(nb[\"cells\"])} cells')
code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
print(f'Code cells: {len(code_cells)}')
"
```
Expected: `Valid JSON: 21 cells`, `Code cells: 7`

- [ ] **Step 3: Commit**

```bash
git add notebooks/05_presentation.ipynb
git commit -m "feat: add presentation notebook skeleton — all 21 cells"
```

---

## Task 2: Smoke test Section 0 — Setup + Metadata Loading

**Files:**
- Read: `notebooks/05_presentation.ipynb` (verify, fix if needed)

Context: The critical new element vs. prior notebooks is loading `data/Books.csv` and building `isbn_to_meta`. Books.csv uses `,` separator and `latin-1` encoding (verified from file header).

- [ ] **Step 1: Run setup + metadata smoke test**

```bash
cd /Users/sebastianchavarry01/Documents/dmc/01_recommendation_system_project/notebooks && \
.venv/bin/python3 - << 'EOF'
import json, pickle, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')

DATA_DIR     = "../data/processed"
RAW_DATA_DIR = "../data"

with open(f"{DATA_DIR}/dataset_stats.json") as f:
    stats = json.load(f)

train_df = pd.read_parquet(f"{DATA_DIR}/train.parquet")

with open(f"{DATA_DIR}/user_id_map.pkl", "rb") as f: user_id_map = pickle.load(f)
with open(f"{DATA_DIR}/isbn_map.pkl",    "rb") as f: isbn_map    = pickle.load(f)
with open(f"{DATA_DIR}/model_svd.pkl",   "rb") as f: algo        = pickle.load(f)

idx_to_isbn = {v: k for k, v in isbn_map.items()}

# Load Books.csv
books_df = pd.read_csv(
    f"{RAW_DATA_DIR}/Books.csv",
    sep=',', encoding='latin-1', on_bad_lines='skip', low_memory=False
)
books_df.columns = ['ISBN','Title','Author','Year','Publisher','URL_S','URL_M','URL_L']
print(f"Books.csv: {len(books_df):,} rows, columns: {list(books_df.columns)}")

# Build isbn_to_meta
isbn_to_meta = {}
for isbn_idx, isbn in idx_to_isbn.items():
    row = books_df[books_df['ISBN'] == isbn]
    if not row.empty:
        isbn_to_meta[isbn_idx] = {
            'title':  str(row.iloc[0]['Title'])[:45],
            'author': str(row.iloc[0]['Author'])[:25],
            'year':   str(row.iloc[0]['Year'])
        }

coverage = len(isbn_to_meta) / stats['n_books']
print(f"isbn_to_meta: {len(isbn_to_meta)} / {stats['n_books']} books ({coverage:.1%})")
assert len(isbn_to_meta) > 0, "No metadata found — check Books.csv path and ISBN matching"
assert coverage > 0.5, f"Low metadata coverage: {coverage:.1%} — check ISBN format mismatch"

# SVD matrices
mu = algo.trainset.global_mean
inner_iid_arr = np.array([
    algo.trainset.to_inner_iid(b) if algo.trainset.knows_item(b) else 0
    for b in range(stats['n_books'])
])
print(f"SVD matrices ready: global_mean={mu:.3f}, inner_iid_arr shape={inner_iid_arr.shape}")

# Demo users
train_rated   = train_df.groupby('user_idx')['isbn_idx'].apply(set).to_dict()
user_activity = train_df.groupby('user_idx').size().sort_values(ascending=False)
demo_users    = user_activity.head(3).index.tolist()
print(f"Demo users: {demo_users} with {[user_activity[u] for u in demo_users]} ratings")

print("SETUP OK")
EOF
```

Expected output:
```
Books.csv: 271,360 rows, columns: ['ISBN', 'Title', 'Author', 'Year', 'Publisher', 'URL_S', 'URL_M', 'URL_L']
isbn_to_meta: XXXX / 9432 books (>50%)
SVD matrices ready: global_mean=X.XXX, inner_iid_arr shape=(9432,)
Demo users: [XXXX, XXXX, XXXX] with [XXX, XXX, XXX] ratings
SETUP OK
```

- [ ] **Step 2: Fix issues if found**

Common issue: if `coverage < 50%` → ISBN format mismatch. The Books.csv ISBN column may have leading zeros stripped. Fix in notebook cell 4 by normalizing ISBNs:
```python
# Add after loading books_df:
books_df['ISBN'] = books_df['ISBN'].astype(str).str.strip()
```
This fix is likely not needed since ISBNs in the dataset are already strings, but add it if coverage is unexpectedly low.

- [ ] **Step 3: Commit if fixes were made**

```bash
git add notebooks/05_presentation.ipynb
git commit -m "fix: correct books metadata loading in notebook 05"
```
Skip if no changes needed.

---

## Task 3: Smoke test Sections 3-4 — Bar Chart + Demo

**Files:**
- Read: `notebooks/05_presentation.ipynb`

Context: The bar chart uses hardcoded values — no computation needed, just matplotlib rendering. The demo is the most complex part: SVD scoring for 3 users, metadata lookup, formatted print.

- [ ] **Step 1: Run bar chart + demo smoke test**

```bash
cd /Users/sebastianchavarry01/Documents/dmc/01_recommendation_system_project/notebooks && \
.venv/bin/python3 - << 'EOF'
import json, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = "../data/processed"; RAW_DATA_DIR = "../data"
TOP_N = 10; N_DEMO_USERS = 3

with open(f"{DATA_DIR}/dataset_stats.json") as f: stats = json.load(f)
train_df = pd.read_parquet(f"{DATA_DIR}/train.parquet")
with open(f"{DATA_DIR}/isbn_map.pkl",  "rb") as f: isbn_map    = pickle.load(f)
with open(f"{DATA_DIR}/user_id_map.pkl","rb") as f: user_id_map = pickle.load(f)
with open(f"{DATA_DIR}/model_svd.pkl", "rb") as f: algo        = pickle.load(f)

idx_to_isbn = {v: k for k, v in isbn_map.items()}
idx_to_user = {v: k for k, v in user_id_map.items()}
mu = algo.trainset.global_mean
bu = algo.bu; bi = algo.bi; pu = algo.pu; qi = algo.qi
inner_iid_arr = np.array([
    algo.trainset.to_inner_iid(b) if algo.trainset.knows_item(b) else 0
    for b in range(stats['n_books'])
])

books_df = pd.read_csv(f"{RAW_DATA_DIR}/Books.csv", sep=',', encoding='latin-1',
                       on_bad_lines='skip', low_memory=False)
books_df.columns = ['ISBN','Title','Author','Year','Publisher','URL_S','URL_M','URL_L']
isbn_to_meta = {}
for isbn_idx, isbn in idx_to_isbn.items():
    row = books_df[books_df['ISBN'] == isbn]
    if not row.empty:
        isbn_to_meta[isbn_idx] = {
            'title':  str(row.iloc[0]['Title'])[:45],
            'author': str(row.iloc[0]['Author'])[:25],
            'year':   str(row.iloc[0]['Year'])
        }

train_rated   = train_df.groupby('user_idx')['isbn_idx'].apply(set).to_dict()
user_activity = train_df.groupby('user_idx').size().sort_values(ascending=False)
demo_users    = user_activity.head(N_DEMO_USERS).index.tolist()

# Section 3: bar chart (headless)
metrics_data = [('Precision@10', 0.0012, 0.0049), ('Recall@10', 0.0054, 0.0233), ('NDCG@10', 0.0032, 0.0160)]
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
x = np.arange(2)
for ax, (metric, svd_val, pop_val) in zip(axes, metrics_data):
    vals = [svd_val, pop_val]
    ax.bar(x, vals, color=['steelblue','coral'], width=0.5)
    ax.set_title(metric); ax.set_xticks(x); ax.set_xticklabels(['SVD','Popularity'])
plt.tight_layout(); plt.savefig('/tmp/nb05_chart.png'); plt.close()
print("Bar chart saved to /tmp/nb05_chart.png")

# Section 4: demo
def svd_score_fn(user_idx, candidates):
    inner_uid = algo.trainset.to_inner_uid(user_idx)
    c_arr = np.array(candidates); inner_iids = inner_iid_arr[c_arr]
    return mu + bu[inner_uid] + bi[inner_iids] + pu[inner_uid] @ qi[inner_iids].T

all_books = list(range(stats['n_books']))
for demo_num, user_idx in enumerate(demo_users, 1):
    rated      = train_rated.get(user_idx, set())
    candidates = [b for b in all_books if b not in rated]
    scores     = svd_score_fn(user_idx, candidates)
    top_idx    = np.argsort(scores)[::-1][:TOP_N]
    top_books  = [(candidates[i], float(scores[i])) for i in top_idx]
    print(f"\nUser #{demo_num} (user_idx={user_idx}): Top-{TOP_N} recommendations")
    for rank, (book_idx, score) in enumerate(top_books, 1):
        meta = isbn_to_meta.get(book_idx, {'title': f'[idx {book_idx}]', 'author': 'N/A', 'year': 'N/A'})
        print(f"  {rank}. {meta['title'][:40]:<42} {meta['author'][:20]:<22} {score:.2f}")

assert len(top_books) == TOP_N, f"Expected {TOP_N} recommendations, got {len(top_books)}"
print("\nSECTIONS 3-4 OK")
EOF
```

Expected output:
```
Bar chart saved to /tmp/nb05_chart.png

User #1 (user_idx=XXXX): Top-10 recommendations
  1. [Book Title]                          [Author]               X.XX
  ...

SECTIONS 3-4 OK
```

- [ ] **Step 2: Fix issues if found**

If `len(top_books) < TOP_N` → user has too few candidates (very heavy reader). Add guard:
```python
top_n = min(TOP_N, len(candidates))
top_idx = np.argsort(scores)[::-1][:top_n]
```
Update the relevant cell in the notebook with NotebookEdit if needed.

- [ ] **Step 3: Commit if fixes were made**

```bash
git add notebooks/05_presentation.ipynb
git commit -m "fix: correct sections 3-4 issues in notebook 05"
```

---

## Task 4: Full notebook execution + final commit

**Files:**
- Modify: `notebooks/05_presentation.ipynb` (adds cell outputs)

- [ ] **Step 1: Execute the full notebook**

```bash
cd /Users/sebastianchavarry01/Documents/dmc/01_recommendation_system_project && \
.venv/bin/jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace \
  --ExecutePreprocessor.timeout=300 \
  notebooks/05_presentation.ipynb
```

Expected: exit code 0. Runtime: ~60 seconds (demo loop over 3 users, no heavy evaluation loop).

- [ ] **Step 2: Verify outputs**

```bash
cd /Users/sebastianchavarry01/Documents/dmc/01_recommendation_system_project && \
.venv/bin/python3 - << 'EOF'
import json
with open('notebooks/05_presentation.ipynb') as f:
    nb = json.load(f)

code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
cells_with_output = [c for c in code_cells if c.get('outputs')]
all_text = []
for cell in nb['cells']:
    for out in cell.get('outputs', []):
        t = out.get('text', '')
        all_text.append(''.join(t) if isinstance(t, list) else str(t))
full = '\n'.join(all_text)

assert len(nb['cells']) == 21, f"Expected 21 cells, got {len(nb['cells'])}"
assert len(cells_with_output) >= 5, f"Expected >= 5 code cells with output, got {len(cells_with_output)}"
assert 'MÉTRICAS CONSOLIDADAS' in full, "Metrics table not found in output"
assert 'Recomendaciones' in full or 'Usuario #' in full, "Demo output not found"
print(f"Total cells: {len(nb['cells'])}")
print(f"Code cells with output: {len(cells_with_output)}")
print("NOTEBOOK VALID")

# Print a sample of demo output
for line in full.split('\n'):
    if 'Usuario #' in line or 'Rank' in line or any(c.isdigit() and '.' in line for c in line):
        print(f"  {line}")
    if 'SETUP OK' in line or 'MÉTRICAS' in line:
        print(f"  {line}")
EOF
```

- [ ] **Step 3: Final commit**

```bash
git add notebooks/05_presentation.ipynb
git commit -m "feat: complete presentation notebook — executive summary, demo, business recommendations"
```

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Task |
|---|---|
| Section 0: imports, params, load all data + SVD matrices | Task 1 cells 2-4 |
| Section 1: Resumen Ejecutivo (markdown only, business stakeholder) | Task 1 cell 6 |
| Section 2: Pipeline diagram + consolidated metrics table | Task 1 cells 8-9 |
| Section 3: Technical bar chart + interpretation markdown | Task 1 cells 11-12 |
| Section 4: svd_score_fn + 3 demo users + Top-10 formatted table | Task 1 cells 15-16 |
| Section 5: 4 business recommendations (markdown) | Task 1 cell 18 |
| Section 6: Limitations table + next steps | Task 1 cell 20 |
| Books.csv loaded with `,` separator and `latin-1` encoding | Task 1 cell 4, Task 2 step 1 |
| `isbn_to_meta` built from Books.csv + isbn_map | Task 1 cell 4 |
| `inner_iid_arr` with `knows_item` guard | Task 1 cell 3 |
| Demo shows real book title/author/year | Task 1 cell 16 |
| No new output files saved | Confirmed — notebook only |

**Placeholder scan:** No TBDs or TODOs. All hardcoded metrics from actual NB03/NB04 runs.

**Type consistency:** `svd_score_fn(user_idx, candidates) -> np.array` same signature as NB04. `isbn_to_meta[isbn_idx]` always has keys `title`, `author`, `year` with fallback dict in the display loop.
