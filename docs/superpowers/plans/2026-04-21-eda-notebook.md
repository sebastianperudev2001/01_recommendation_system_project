# EDA Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `notebooks/01_eda.ipynb`, un notebook formal de análisis exploratorio del dataset Book-Crossing orientado a decisiones de preprocesamiento para un modelo de Collaborative Filtering (Matrix Factorization / SVD).

**Architecture:** Notebook de 7 secciones narrativas. Cada sección termina con una celda markdown de conclusiones que conecta los hallazgos con decisiones concretas de modelado. Los ratings con valor 0 se tratan como datos ausentes (el usuario desconoce el libro), no como señal implícita. La matriz usuario-item se construye únicamente con ratings explícitos (1–10).

**Tech Stack:** Python 3.12, pandas, numpy, matplotlib, seaborn, Jupyter — gestionado con `uv`

---

## File Map

| Archivo | Acción | Responsabilidad |
|---|---|---|
| `pyproject.toml` | Modificar | Agregar matplotlib, seaborn, numpy |
| `notebooks/01_eda.ipynb` | Crear | Notebook principal de EDA |

---

### Task 0: Instalar dependencias

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Agregar dependencias con uv**

```bash
cd /ruta/al/proyecto
uv add matplotlib seaborn numpy
```

Expected output: líneas `Resolved ... packages` y `Installed matplotlib-x.x.x seaborn-x.x.x numpy-x.x.x`

- [ ] **Step 2: Verificar que el entorno las reconoce**

```bash
uv run python -c "import matplotlib, seaborn, numpy; print('OK')"
```

Expected output: `OK`

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: add matplotlib, seaborn, numpy for EDA notebook"
```

---

### Task 1: Crear el notebook con celda de setup (Sección 0)

**Files:**
- Create: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Crear el notebook vacío y agregar celda de imports**

Crear `notebooks/01_eda.ipynb` con el siguiente contenido JSON mínimo, luego agregar las celdas usando el editor de notebooks del IDE o `NotebookEdit`.

Celda 1 — tipo `code`:
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ── Global plot style ──────────────────────────────────────────────────────────
PALETTE_RATINGS = "steelblue"
PALETTE_USERS   = "coral"
PALETTE_BOOKS   = "mediumseagreen"

plt.rcParams.update({
    'figure.figsize': (12, 5),
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 100,
})

DATA_DIR = "../data"
print("Setup OK")
```

- [ ] **Step 2: Ejecutar la celda y verificar output**

Expected: `Setup OK` — sin errores de importación.

- [ ] **Step 3: Commit**

```bash
git add notebooks/01_eda.ipynb
git commit -m "feat: create EDA notebook with setup cell"
```

---

### Task 2: Sección 1 — Contexto y Objetivo

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Agregar celda markdown de título**

Celda tipo `markdown`:
```markdown
# 📚 Book Recommendation System — Exploratory Data Analysis

**Dataset:** Book-Crossing (Kaggle — Möbius / arashnic)
**Objetivo del notebook:** Analizar la calidad y distribución del dataset para tomar decisiones de preprocesamiento que permitan construir una **matriz usuario-item** adecuada para un modelo de **Collaborative Filtering (Matrix Factorization / SVD)**.

---

## ¿Qué es Collaborative Filtering?

Collaborative Filtering recomienda ítems basándose en el comportamiento colectivo de los usuarios. La idea central: si el usuario A y el usuario B han calificado libros de forma similar en el pasado, es probable que A valore libros que B ya ha leído.

Para esto necesitamos una **matriz usuario-item** donde cada celda contiene el rating explícito que un usuario dio a un libro. Esta matriz será extremadamente **sparse** (casi vacía), y el modelo aprenderá representaciones latentes para completarla.

---

## Tablas del dataset

| Tabla | Filas (aprox.) | Llaves y campos clave |
|---|---|---|
| `Books.csv` | 271,379 | **ISBN** → Title, Author, Year, Publisher |
| `Ratings.csv` | 1,149,780 | **User-ID + ISBN** → Book-Rating (0–10) |
| `Users.csv` | 278,858 | **User-ID** → Location, Age |

**Relaciones:** `Ratings` une `Users` (via `User-ID`) con `Books` (via `ISBN`).

**Nota crítica sobre ratings:** El valor `0` en `Book-Rating` **no es una señal implícita** (no significa "visto pero no valorado"). Significa que el usuario desconoce la existencia del libro. Es un dato ausente codificado como 0. Todo el análisis distinguirá entre **ratings = 0** y **ratings explícitos (1–10)**.

---

**Al final de este notebook tendremos:** un conjunto de decisiones de filtrado concretas con su justificación cuantitativa, listas para aplicar en el notebook `02_data_preparation.ipynb`.
```

- [ ] **Step 2: Verificar renderizado en el IDE**

El markdown debe mostrar la tabla de tablas correctamente y el texto en negrita.

- [ ] **Step 3: Commit**

```bash
git add notebooks/01_eda.ipynb
git commit -m "feat: add EDA section 1 - context and objective"
```

---

### Task 3: Sección 2 — Carga y Calidad de Datos

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

Celda tipo `markdown`:
```markdown
---
## Sección 2: Carga y Calidad de Datos

Inspeccionamos shape, tipos, nulos y duplicados en las tres tablas antes de cualquier análisis.
```

- [ ] **Step 2: Agregar celda de carga y shape**

Celda tipo `code`:
```python
books_df   = pd.read_csv(f"{DATA_DIR}/Books.csv", low_memory=False)
ratings_df = pd.read_csv(f"{DATA_DIR}/Ratings.csv")
users_df   = pd.read_csv(f"{DATA_DIR}/Users.csv")

for name, df in [("Books", books_df), ("Ratings", ratings_df), ("Users", users_df)]:
    print(f"{'─'*50}")
    print(f"{name:10s} → {df.shape[0]:>10,} filas × {df.shape[1]} columnas")
    print(df.dtypes.to_string())
    print()
```

Expected: 3 bloques con shape y dtypes de cada tabla.

- [ ] **Step 3: Agregar celda de heatmap de nulos**

Celda tipo `code`:
```python
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Porcentaje de valores nulos por columna", fontsize=15, y=1.02)

for ax, (name, df) in zip(axes, [("Books", books_df), ("Ratings", ratings_df), ("Users", users_df)]):
    null_pct = df.isnull().mean().to_frame("null_%")
    sns.heatmap(
        null_pct, ax=ax, annot=True, fmt=".1%",
        cmap="Reds", vmin=0, vmax=1, cbar=False,
        linewidths=0.5
    )
    ax.set_title(f"{name}")
    ax.set_ylabel("")

plt.tight_layout()
plt.savefig("../data/fig_nulls.png", bbox_inches="tight")
plt.show()
```

Expected: 3 heatmaps. Users tendrá Age con ~39% nulos aproximadamente.

- [ ] **Step 4: Agregar celda de duplicados y anomalías**

Celda tipo `code`:
```python
# ── Duplicados ─────────────────────────────────────────────────────────────────
dup_books   = books_df.duplicated(subset='ISBN').sum()
dup_ratings = ratings_df.duplicated(subset=['User-ID', 'ISBN']).sum()
print(f"ISBNs duplicados en Books:              {dup_books:,}")
print(f"Pares (User-ID, ISBN) duplicados en Ratings: {dup_ratings:,}")

# ── Anomalías: Year-Of-Publication ─────────────────────────────────────────────
books_df['Year-Of-Publication'] = pd.to_numeric(books_df['Year-Of-Publication'], errors='coerce')
year_anomalies = books_df[
    (books_df['Year-Of-Publication'] < 1800) |
    (books_df['Year-Of-Publication'] > 2024) |
    books_df['Year-Of-Publication'].isna()
]
print(f"\nAños de publicación anómalos o nulos: {len(year_anomalies):,} "
      f"({len(year_anomalies)/len(books_df):.1%})")

# ── Anomalías: Age ─────────────────────────────────────────────────────────────
age_anomalies = users_df[
    (users_df['Age'] < 5) |
    (users_df['Age'] > 100)
]
print(f"Edades fuera de rango [5, 100]:        {len(age_anomalies):,} "
      f"({len(age_anomalies)/len(users_df):.1%})")
```

Expected: conteos de duplicados y anomalías. Ratings duplicados deberían ser 0 o muy pocos.

- [ ] **Step 5: Agregar celda markdown de conclusión**

Celda tipo `markdown`:
```markdown
### ✅ Conclusiones — Calidad de datos

- **Books:** Algunos años de publicación son inválidos (valores > 2024 o < 1800). Se nullificarán en preprocesamiento; no afectan la matriz de ratings.
- **Ratings:** Duplicados de par (User-ID, ISBN) a eliminar si existen para evitar sesgo en el modelo.
- **Users:** La columna `Age` tiene ~39% de nulos y outliers fuera de [5, 100]. Se tratará en análisis demográfico pero **no se usará como feature en el modelo CF** (solo para análisis exploratorio).
- Los campos de texto (títulos, autores, editoriales) no se limpian en este notebook — son análisis complementario, no inputs del modelo CF.
```

- [ ] **Step 6: Ejecutar todas las celdas de esta sección y verificar sin errores**

- [ ] **Step 7: Commit**

```bash
git add notebooks/01_eda.ipynb data/fig_nulls.png
git commit -m "feat: add EDA section 2 - data loading and quality"
```

---

### Task 4: Sección 3 — Análisis de Ratings

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

Celda tipo `markdown`:
```markdown
---
## Sección 3: Análisis de Ratings

El campo `Book-Rating` puede tomar valores 0–10. Antes de cualquier análisis, es fundamental distinguir: **rating = 0 significa que el usuario desconoce el libro** — es un dato ausente, no una señal débil. Los ratings explícitos son únicamente los valores del rango 1–10.
```

- [ ] **Step 2: Agregar celda de distribución completa y cuantificación**

Celda tipo `code`:
```python
n_total    = len(ratings_df)
n_zero     = (ratings_df['Book-Rating'] == 0).sum()
n_explicit = n_total - n_zero

explicit_df = ratings_df[ratings_df['Book-Rating'] > 0].copy()

print(f"Total de registros en Ratings:          {n_total:>12,}")
print(f"Rating = 0  (dato ausente):             {n_zero:>12,}  ({n_zero/n_total:.1%})")
print(f"Ratings explícitos 1–10:                {n_explicit:>12,}  ({n_explicit/n_total:.1%})")
print()
print("Estadísticas de ratings explícitos (1–10):")
print(explicit_df['Book-Rating'].describe().round(2).to_string())
```

Expected: ~72% de los ratings son 0, ~28% explícitos (cifras aproximadas del dataset Book-Crossing).

- [ ] **Step 3: Agregar celda de histogramas**

Celda tipo `code`:
```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribución completa 0–10
counts = ratings_df['Book-Rating'].value_counts().sort_index()
colors = ['#d62728' if i == 0 else PALETTE_RATINGS for i in counts.index]
axes[0].bar(counts.index, counts.values, color=colors, edgecolor='white', width=0.8)
axes[0].axvline(x=0.5, color='black', linestyle='--', linewidth=1, label='Límite implícito/explícito')
axes[0].set_title('Distribución de todos los ratings (0–10)')
axes[0].set_xlabel('Book-Rating')
axes[0].set_ylabel('Número de registros')
axes[0].set_xticks(range(0, 11))
axes[0].legend()
axes[0].annotate('Rating=0\n(dato ausente)', xy=(0, counts[0]), xytext=(1.5, counts[0]*0.9),
                 arrowprops=dict(arrowstyle='->', color='red'), color='red', fontsize=10)

# Distribución explícita 1–10
exp_counts = explicit_df['Book-Rating'].value_counts().sort_index()
axes[1].bar(exp_counts.index, exp_counts.values, color=PALETTE_RATINGS, edgecolor='white', width=0.8)
axes[1].set_title('Distribución de ratings explícitos (1–10)')
axes[1].set_xlabel('Book-Rating')
axes[1].set_ylabel('Número de registros')
axes[1].set_xticks(range(1, 11))

plt.tight_layout()
plt.savefig("../data/fig_ratings_dist.png", bbox_inches="tight")
plt.show()
```

Expected: histograma izquierdo con barra roja dominante en 0; histograma derecho con sesgo hacia ratings altos (8-10).

- [ ] **Step 4: Agregar celda markdown de conclusión**

Celda tipo `markdown`:
```markdown
### ✅ Conclusiones — Ratings

- **~70% de los registros son rating=0:** representan usuarios que no conocen el libro. Se eliminarán antes de construir la matriz usuario-item.
- **Los ratings explícitos están sesgados hacia valores altos (8–10):** sesgo de auto-selección típico — los usuarios tienden a calificar libros que ya saben que les gustan. El modelo CF debe manejarlo (e.g., centrado por usuario en SVD).
- **Matriz real con ratings explícitos:** se trabajará únicamente con `explicit_df` de aquí en adelante para el análisis de sparsity y cold-start.
- **Decisión de preprocesamiento:** filtrar `Book-Rating == 0` como primer paso en `02_data_preparation.ipynb`.
```

- [ ] **Step 5: Ejecutar y verificar outputs**

- [ ] **Step 6: Commit**

```bash
git add notebooks/01_eda.ipynb data/fig_ratings_dist.png
git commit -m "feat: add EDA section 3 - ratings analysis"
```

---

### Task 5: Sección 4 — Análisis de Usuarios

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

Celda tipo `markdown`:
```markdown
---
## Sección 4: Análisis de Usuarios

Analizamos la actividad de los usuarios (ratings explícitos por usuario) para entender la distribución de cold-start y determinar el umbral mínimo de ratings necesario. También exploramos el perfil demográfico disponible.
```

- [ ] **Step 2: Agregar celda de actividad por usuario**

Celda tipo `code`:
```python
user_counts = explicit_df.groupby('User-ID').size().rename('n_ratings')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histograma con escala log
axes[0].hist(user_counts, bins=60, color=PALETTE_USERS, edgecolor='white', log=True)
axes[0].set_title('Ratings por usuario (escala log)\n— solo ratings explícitos')
axes[0].set_xlabel('Número de ratings')
axes[0].set_ylabel('Número de usuarios (log)')

# Tabla de percentiles
pcts = [.25, .50, .75, .90, .95, .99]
pct_values = user_counts.quantile(pcts)
axes[1].axis('off')
table_data = [[f"p{int(p*100)}", f"{int(v)}"] for p, v in zip(pcts, pct_values)]
tbl = axes[1].table(
    cellText=table_data,
    colLabels=['Percentil', 'Ratings mínimos'],
    loc='center', cellLoc='center'
)
tbl.auto_set_font_size(True)
tbl.scale(1.2, 1.8)
axes[1].set_title('Percentiles — ratings por usuario')

plt.tight_layout()
plt.savefig("../data/fig_user_activity.png", bbox_inches="tight")
plt.show()

print("\nTop 10 usuarios más activos (explícitos):")
print(user_counts.sort_values(ascending=False).head(10).to_frame().to_string())
```

Expected: distribución long-tail muy pronunciada. La mayoría de usuarios tienen muy pocos ratings explícitos.

- [ ] **Step 3: Agregar celda de demografía**

Celda tipo `code`:
```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribución de edad (filtrada)
age_valid    = users_df['Age'].dropna()
age_filtered = age_valid[(age_valid >= 5) & (age_valid <= 100)]
null_age_pct = users_df['Age'].isna().mean()

axes[0].hist(age_filtered, bins=40, color=PALETTE_USERS, edgecolor='white')
axes[0].set_title(
    f'Distribución de Edad\n'
    f'(nulos: {null_age_pct:.1%} | outliers [<5, >100] excluidos: '
    f'{(~age_valid.between(5, 100)).sum():,})'
)
axes[0].set_xlabel('Edad')
axes[0].set_ylabel('Número de usuarios')

# Top países (extraído del último segmento de Location)
users_df['Country'] = users_df['Location'].str.split(',').str[-1].str.strip().str.title()
top_countries = users_df['Country'].value_counts().head(10)
axes[1].barh(top_countries.index[::-1], top_countries.values[::-1], color=PALETTE_USERS)
axes[1].set_title('Top 10 países por número de usuarios')
axes[1].set_xlabel('Número de usuarios')

plt.tight_layout()
plt.savefig("../data/fig_user_demographics.png", bbox_inches="tight")
plt.show()
```

Expected: distribución de edad con pico en 20-40 años; USA dominante en países.

- [ ] **Step 4: Agregar celda markdown de conclusión**

Celda tipo `markdown`:
```markdown
### ✅ Conclusiones — Usuarios

- **Distribución long-tail extrema:** La mayoría de usuarios tienen muy pocos ratings explícitos (mediana ≈ 1–2). Un modelo CF sin filtrado de cold-start tendrá muy poca señal para la mayoría de usuarios.
- **Umbral recomendado:** filtrar usuarios con < 20 ratings explícitos equilibra cobertura vs. calidad de señal. Se analizará el impacto exacto en Sección 6 (Matriz).
- **Edad:** ~39% de nulos y outliers presentes. No se usará como feature en el modelo CF (solo análisis descriptivo).
- **Geografía:** USA, Canadá y UK concentran la mayoría de usuarios. El modelo no usará Location como feature.
- **Decisión de preprocesamiento:** aplicar `user_min_ratings = 20` como umbral inicial, ajustable tras ver impacto en Sección 6.
```

- [ ] **Step 5: Ejecutar y verificar outputs**

- [ ] **Step 6: Commit**

```bash
git add notebooks/01_eda.ipynb data/fig_user_activity.png data/fig_user_demographics.png
git commit -m "feat: add EDA section 4 - user analysis"
```

---

### Task 6: Sección 5 — Análisis de Libros

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

Celda tipo `markdown`:
```markdown
---
## Sección 5: Análisis de Libros

Analizamos la popularidad de los libros (ratings explícitos por libro) y características de contenido: año de publicación, autores y editoriales. Igual que con usuarios, identificaremos el umbral mínimo para mitigar cold-start en ítems.
```

- [ ] **Step 2: Agregar celda de popularidad de libros**

Celda tipo `code`:
```python
book_counts = explicit_df.groupby('ISBN').size().rename('n_ratings')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(book_counts, bins=60, color=PALETTE_BOOKS, edgecolor='white', log=True)
axes[0].set_title('Ratings por libro (escala log)\n— solo ratings explícitos')
axes[0].set_xlabel('Número de ratings')
axes[0].set_ylabel('Número de libros (log)')

pcts_b = [.25, .50, .75, .90, .95, .99]
pct_values_b = book_counts.quantile(pcts_b)
axes[1].axis('off')
table_data_b = [[f"p{int(p*100)}", f"{int(v)}"] for p, v in zip(pcts_b, pct_values_b)]
tbl_b = axes[1].table(
    cellText=table_data_b,
    colLabels=['Percentil', 'Ratings mínimos'],
    loc='center', cellLoc='center'
)
tbl_b.auto_set_font_size(True)
tbl_b.scale(1.2, 1.8)
axes[1].set_title('Percentiles — ratings por libro')

plt.tight_layout()
plt.savefig("../data/fig_book_popularity.png", bbox_inches="tight")
plt.show()
```

- [ ] **Step 3: Agregar celda de top libros**

Celda tipo `code`:
```python
# Top 10 libros más populares (mayor número de ratings)
top_popular = (
    book_counts.sort_values(ascending=False)
    .head(10)
    .reset_index()
    .merge(books_df[['ISBN', 'Book-Title', 'Book-Author']], on='ISBN', how='left')
)
print("Top 10 libros más valorados (por número de ratings explícitos):")
print(top_popular[['Book-Title', 'Book-Author', 'n_ratings']].to_string(index=False))

# Top 10 libros con mayor rating promedio (mínimo 50 ratings para significancia)
MIN_RATINGS_FOR_TOP = 50
book_stats = (
    explicit_df.groupby('ISBN')['Book-Rating']
    .agg(['mean', 'count'])
    .query(f'count >= {MIN_RATINGS_FOR_TOP}')
    .sort_values('mean', ascending=False)
    .head(10)
    .reset_index()
    .merge(books_df[['ISBN', 'Book-Title', 'Book-Author']], on='ISBN', how='left')
)
print(f"\nTop 10 libros mejor valorados (mínimo {MIN_RATINGS_FOR_TOP} ratings):")
print(book_stats[['Book-Title', 'Book-Author', 'mean', 'count']].round(2).to_string(index=False))
```

- [ ] **Step 4: Agregar celda de características de contenido**

Celda tipo `code`:
```python
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Año de publicación
year_valid = books_df['Year-Of-Publication'].dropna()
year_in_range = year_valid[(year_valid >= 1800) & (year_valid <= 2024)]
axes[0].hist(year_in_range, bins=50, color=PALETTE_BOOKS, edgecolor='white')
axes[0].set_title('Año de publicación\n(outliers excluidos)')
axes[0].set_xlabel('Año')
axes[0].set_ylabel('Número de libros')

# Top 10 autores
top_authors = books_df['Book-Author'].value_counts().head(10)
axes[1].barh(top_authors.index[::-1], top_authors.values[::-1], color=PALETTE_BOOKS)
axes[1].set_title('Top 10 autores\n(por número de libros)')
axes[1].set_xlabel('Número de libros')

# Top 10 editoriales
top_publishers = books_df['Publisher'].value_counts().head(10)
axes[2].barh(top_publishers.index[::-1], top_publishers.values[::-1], color=PALETTE_BOOKS)
axes[2].set_title('Top 10 editoriales\n(por número de libros)')
axes[2].set_xlabel('Número de libros')

plt.tight_layout()
plt.savefig("../data/fig_book_features.png", bbox_inches="tight")
plt.show()
```

Expected: año con pico en 1990-2000; autores y editoriales con distribución concentrada.

- [ ] **Step 5: Agregar celda markdown de conclusión**

Celda tipo `markdown`:
```markdown
### ✅ Conclusiones — Libros

- **Long-tail igualmente pronunciada:** La mayoría de libros tienen muy pocos ratings explícitos. El modelo CF solo puede recomendar libros con suficiente señal.
- **Top libros populares** son los candidatos a recomendación más seguros en el modelo inicial.
- **Año de publicación:** concentración en 1990–2002. Los libros de antes de 1900 son outliers de datos. No se usará `Year` como feature en CF; puede usarse en filtros de interfaz.
- **Autor y editorial** tienen distribuciones muy concentradas en pocos nombres. Útiles como features en un modelo híbrido futuro, no en CF puro.
- **Decisión de preprocesamiento:** filtrar libros con < 20 ratings explícitos. Impacto exacto en Sección 6.
```

- [ ] **Step 6: Ejecutar y verificar outputs**

- [ ] **Step 7: Commit**

```bash
git add notebooks/01_eda.ipynb data/fig_book_popularity.png data/fig_book_features.png
git commit -m "feat: add EDA section 5 - book analysis"
```

---

### Task 7: Sección 6 — Matriz Usuario-Item

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

Celda tipo `markdown`:
```markdown
---
## Sección 6: Matriz Usuario-Item

La matriz usuario-item es el input central del modelo CF. Aquí calculamos su sparsity real (usando solo ratings explícitos), visualizamos una submatriz densa para intuición, y cuantificamos el impacto de distintos umbrales de cold-start.
```

- [ ] **Step 2: Agregar celda de sparsity**

Celda tipo `code`:
```python
n_users_exp = explicit_df['User-ID'].nunique()
n_books_exp = explicit_df['ISBN'].nunique()
nnz         = len(explicit_df)
sparsity    = 1 - (nnz / (n_users_exp * n_books_exp))

print("── Matriz Usuario-Item (ratings explícitos) ──────────────────────")
print(f"  Usuarios únicos:           {n_users_exp:>12,}")
print(f"  Libros únicos:             {n_books_exp:>12,}")
print(f"  Interacciones (nnz):       {nnz:>12,}")
print(f"  Dimensión de la matriz:    {n_users_exp:,} × {n_books_exp:,}")
print(f"  Celdas totales:            {n_users_exp * n_books_exp:>12,}")
print(f"  Sparsity:                  {sparsity:>12.4%}")
```

Expected: sparsity > 99.9% — normal para datasets de recomendación.

- [ ] **Step 3: Agregar celda de heatmap de submatriz**

Celda tipo `code`:
```python
# Submatriz: top 50 usuarios × top 50 libros (los de mayor actividad)
top50_users = user_counts.nlargest(50).index
top50_books = book_counts.nlargest(50).index

submatrix = (
    explicit_df[
        explicit_df['User-ID'].isin(top50_users) &
        explicit_df['ISBN'].isin(top50_books)
    ]
    .pivot_table(index='User-ID', columns='ISBN', values='Book-Rating', fill_value=0)
)

plt.figure(figsize=(14, 7))
sns.heatmap(
    submatrix,
    cmap='YlOrRd',
    cbar_kws={'label': 'Book-Rating (0 = sin interacción en este subconjunto)'},
    xticklabels=False,
    yticklabels=False,
    linewidths=0.1,
    linecolor='lightgrey'
)
plt.title('Submatriz Usuario-Item\nTop 50 usuarios × Top 50 libros (ratings explícitos)', fontsize=14)
plt.xlabel('Libros (ISBN — ordenados por popularidad →)')
plt.ylabel('Usuarios (User-ID — ordenados por actividad ↓)')
plt.tight_layout()
plt.savefig("../data/fig_user_item_matrix.png", bbox_inches="tight")
plt.show()
```

Expected: heatmap parcialmente lleno incluso con los top 50×50 — evidencia visual de sparsity.

- [ ] **Step 4: Agregar celda de análisis de cold-start**

Celda tipo `code`:
```python
print("── Análisis de Cold-Start ────────────────────────────────────────")
print(f"{'k':>4} │ {'Usuarios':>10} {'Ret.%':>7} │ {'Libros':>10} {'Ret.%':>7} │ {'Interacc.':>12} {'Ret.%':>7}")
print("─────┼────────────────────────────┼─────────────────────────────────────")

for k in [5, 10, 20, 50]:
    users_k  = user_counts[user_counts >= k].index
    books_k  = book_counts[book_counts >= k].index
    filt_df  = explicit_df[
        explicit_df['User-ID'].isin(users_k) &
        explicit_df['ISBN'].isin(books_k)
    ]
    u_ret = len(users_k) / n_users_exp
    b_ret = len(books_k) / n_books_exp
    i_ret = len(filt_df) / nnz
    print(
        f"{k:>4} │ {len(users_k):>10,} {u_ret:>7.1%} │ "
        f"{len(books_k):>10,} {b_ret:>7.1%} │ "
        f"{len(filt_df):>12,} {i_ret:>7.1%}"
    )
```

Expected: tabla con trade-off claro — k=20 suele retener ~60–70% de interacciones con mucho mejor señal.

- [ ] **Step 5: Agregar celda markdown de conclusión**

Celda tipo `markdown`:
```markdown
### ✅ Conclusiones — Matriz Usuario-Item

- **Sparsity > 99.9%:** completamente normal para CF. Matrix Factorization / SVD está diseñado para manejar esto.
- **El heatmap confirma la long-tail:** incluso los top 50 usuarios y libros tienen la matriz mayormente vacía.
- **Cold-start cuantificado:** con k=20, retenemos la mayoría de interacciones con señal robusta. Usuarios y libros con < 20 ratings explícitos introducen ruido sin beneficio.
- **Decisión final de filtrado:**
  - Eliminar `Book-Rating == 0`
  - Filtrar usuarios con < 20 ratings explícitos
  - Filtrar libros con < 20 ratings explícitos
  - Iterar k si el dataset filtrado resulta insuficiente para el modelo
```

- [ ] **Step 6: Ejecutar y verificar outputs**

- [ ] **Step 7: Commit**

```bash
git add notebooks/01_eda.ipynb data/fig_user_item_matrix.png
git commit -m "feat: add EDA section 6 - user-item matrix and cold-start"
```

---

### Task 8: Sección 7 — Conclusiones y Decisiones de Preprocesamiento

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

Celda tipo `markdown`:
```markdown
---
## Sección 7: Conclusiones y Decisiones de Preprocesamiento

Resumen ejecutivo de todos los hallazgos del EDA y el conjunto de decisiones listas para aplicar en `02_data_preparation.ipynb`.
```

- [ ] **Step 2: Agregar celda de tabla resumen**

Celda tipo `code`:
```python
decisions = pd.DataFrame([
    {
        "Decisión":       "Filtrar Book-Rating == 0",
        "Justificación":  "Rating=0 significa desconocimiento del libro, no señal implícita",
        "Impacto":        f"Elimina ~{n_zero/n_total:.0%} de los registros de Ratings"
    },
    {
        "Decisión":       "Filtrar usuarios con < 20 ratings explícitos",
        "Justificación":  "Cold-start: usuarios con muy pocos ratings no aportan señal confiable",
        "Impacto":        "Ver tabla Sección 6 — retención exacta depende del k final"
    },
    {
        "Decisión":       "Filtrar libros con < 20 ratings explícitos",
        "Justificación":  "Cold-start: libros con muy pocos ratings no pueden recomendarse con confianza",
        "Impacto":        "Ver tabla Sección 6 — retención exacta depende del k final"
    },
    {
        "Decisión":       "Nullificar Year-Of-Publication fuera de [1800, 2024]",
        "Justificación":  "Valores fuera de rango son errores de datos",
        "Impacto":        "No afecta la matriz de ratings; limpia Books para análisis futuro"
    },
    {
        "Decisión":       "Nullificar Age fuera de [5, 100]",
        "Justificación":  "Outliers de edades son errores de captura",
        "Impacto":        "Age no se usa en el modelo CF; limpia Users para análisis demográfico"
    },
    {
        "Decisión":       "No usar Location ni Age como features en CF",
        "Justificación":  "Alta tasa de nulos y baja relación con ratings; CF puro no los necesita",
        "Impacto":        "Sin impacto en el modelo; simplifica la pipeline"
    },
])

decisions.style.set_properties(**{'text-align': 'left'}).hide(axis='index')
```

Expected: DataFrame estilizado con 6 filas de decisiones.

- [ ] **Step 3: Agregar celda markdown de checklist para notebook 02**

Celda tipo `markdown`:
```markdown
---
### Checklist para `02_data_preparation.ipynb`

- [ ] Cargar `Books.csv`, `Ratings.csv`, `Users.csv`
- [ ] Eliminar registros con `Book-Rating == 0`
- [ ] Hacer join de `Ratings` con `Books` (via ISBN) para validar ISBNs existentes
- [ ] Aplicar filtro de cold-start: usuarios con ≥ 20 ratings explícitos
- [ ] Aplicar filtro de cold-start: libros con ≥ 20 ratings explícitos
- [ ] Verificar que no queden duplicados de par (User-ID, ISBN) — si hay, mantener el más reciente o el mayor rating
- [ ] Codificar User-ID e ISBN a índices enteros continuos (0-based) para la matriz
- [ ] Hacer train/val/test split (e.g., 80/10/10 por usuario — leave-last-out)
- [ ] Exportar `ratings_filtered.csv` y mapeos `user_id_map.pkl` / `isbn_map.pkl`

---
*Notebook generado como parte del proyecto: Book Recommendation System — Paso 1 de 5*
*Fecha: 2026-04-21*
```

- [ ] **Step 4: Ejecutar todas las celdas del notebook de inicio a fin (Kernel → Restart & Run All)**

Verificar que todas las celdas corren sin errores y los outputs son coherentes con lo esperado.

- [ ] **Step 5: Commit final**

```bash
git add notebooks/01_eda.ipynb
git commit -m "feat: complete EDA notebook - all 7 sections with conclusions"
```

---

## Self-Review

**Cobertura del spec:**
- ✅ Sección 0 (Setup) → Task 1
- ✅ Sección 1 (Contexto) → Task 2
- ✅ Sección 2 (Calidad) → Task 3
- ✅ Sección 3 (Ratings) → Task 4
- ✅ Sección 4 (Usuarios) → Task 5
- ✅ Sección 5 (Libros) → Task 6
- ✅ Sección 6 (Matriz usuario-item) → Task 7
- ✅ Sección 7 (Conclusiones) → Task 8
- ✅ Dependencias via `uv add` → Task 0
- ✅ Paleta de colores consistente → definida en Task 1, usada en Tasks 4–7
- ✅ Cada sección termina con celda markdown de conclusión
- ✅ Figuras guardadas en `../data/` para referencia

**Placeholders:** ninguno — todo el código es completo y ejecutable.

**Consistencia de tipos:** `explicit_df` se define en Task 4 y se reutiliza en Tasks 5, 6, 7. `user_counts` y `book_counts` se definen en Tasks 5 y 6 respectivamente y se referencian en Task 7. El orden de Tasks garantiza que las variables estén disponibles en el kernel.

**Nota importante:** Los Tasks 1–8 asumen ejecución secuencial en el mismo kernel de Jupyter (las variables de un task están disponibles en los siguientes). Si se ejecutan en sesiones separadas, agregar celdas de recarga al inicio de cada sección.
