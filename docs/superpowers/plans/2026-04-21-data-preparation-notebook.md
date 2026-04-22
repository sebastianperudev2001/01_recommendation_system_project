# Data Preparation Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir `notebooks/02_data_preparation.ipynb`, aplicando los filtros y decisiones del EDA para producir datasets limpios, codificados y divididos listos para el modelo CF.

**Architecture:** Notebook de 7 secciones con checkpoints intermedios. Parámetros centralizados en la primera celda. Cada sección valida su output antes de continuar. El filtrado cold-start es iterativo (k-core) para garantizar convergencia. El split es global aleatorio 80/10/10.

**Tech Stack:** Python 3.12, pandas, numpy, scikit-learn, matplotlib, seaborn, pyarrow (Parquet), pickle, json — gestionado con `uv`

---

## File Map

| Archivo | Acción | Responsabilidad |
|---|---|---|
| `pyproject.toml` | Modificar | Agregar pyarrow |
| `notebooks/02_data_preparation.ipynb` | Crear | Notebook principal de preparación |
| `data/processed/train.parquet` | Crear (output) | 80% interacciones codificadas |
| `data/processed/val.parquet` | Crear (output) | 10% interacciones codificadas |
| `data/processed/test.parquet` | Crear (output) | 10% interacciones codificadas |
| `data/processed/user_id_map.pkl` | Crear (output) | Dict User-ID → user_idx |
| `data/processed/isbn_map.pkl` | Crear (output) | Dict ISBN → isbn_idx |
| `data/processed/dataset_stats.json` | Crear (output) | Métricas y parámetros del dataset |

---

### Task 0: Instalar pyarrow

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Agregar pyarrow con uv**

```bash
cd /Users/sebastianchavarry01/Documents/dmc/01_recommendation_system_project
uv add pyarrow
```

Expected: `Resolved ... packages` e `Installed pyarrow-x.x.x`

- [ ] **Step 2: Verificar**

```bash
uv run python -c "import pyarrow; print('pyarrow OK')"
```

Expected: `pyarrow OK`

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: add pyarrow for Parquet support in data preparation"
```

---

### Task 1: Crear notebook con Setup (Sección 0)

**Files:**
- Create: `notebooks/02_data_preparation.ipynb`

- [ ] **Step 1: Agregar celda markdown de título**

Usar NotebookEdit para crear el notebook y agregar una celda `markdown`:

```markdown
# 🔧 Book Recommendation System — Data Preparation

**Notebook:** 02 de 5
**Input:** `data/Books.csv`, `data/Ratings.csv`, `data/Users.csv`
**Output:** `data/processed/` — splits Parquet + mappings pickle + stats JSON
**Objetivo:** Aplicar los filtros del EDA (rating=0, cold-start k≥5) y producir datasets codificados y divididos (80/10/10) listos para el modelo Collaborative Filtering.
```

- [ ] **Step 2: Agregar celda code de imports y config**

```python
import os
import json
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings('ignore')

# ── Parámetros centralizados ───────────────────────────────────────────────────
K_MIN       = 5     # cold-start: mínimo de ratings por usuario y libro
SPLIT_SEED  = 42    # reproducibilidad
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10  # TEST_RATIO = 0.10 implícito

DATA_DIR   = "../data"
OUTPUT_DIR = "../data/processed"

# ── Estilo global ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.figsize': (12, 5),
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 100,
})

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Config: K_MIN={K_MIN} | SPLIT_SEED={SPLIT_SEED} | TRAIN={TRAIN_RATIO:.0%}/VAL={VAL_RATIO:.0%}/TEST={1-TRAIN_RATIO-VAL_RATIO:.0%}")
print(f"Output dir: {OUTPUT_DIR}")
```

- [ ] **Step 3: Verificar que la celda corre sin errores**

Expected output:
```
Config: K_MIN=5 | SPLIT_SEED=42 | TRAIN=80%/VAL=10%/TEST=10%
Output dir: ../data/processed
```

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_data_preparation.ipynb
git commit -m "feat: create data preparation notebook with setup"
```

---

### Task 2: Sección 1 — Carga y Filtrado

**Files:**
- Modify: `notebooks/02_data_preparation.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

```markdown
---
## Sección 1: Carga y Filtrado

Aplicamos los dos filtros definidos en el EDA:
1. **Eliminar rating = 0** (62.3% de los registros — usuarios que desconocen el libro)
2. **Filtrado k-core iterativo** (k≥5): eliminar usuarios y libros con menos de 5 ratings explícitos hasta convergencia
```

- [ ] **Step 2: Agregar celda de carga y filtro rating=0**

```python
# ── Carga ──────────────────────────────────────────────────────────────────────
ratings_df = pd.read_csv(f"{DATA_DIR}/Ratings.csv")

print(f"Ratings cargados:        {len(ratings_df):>12,}")
print(f"  Rating = 0 (ausente):  {(ratings_df['Book-Rating'] == 0).sum():>12,}  ({(ratings_df['Book-Rating'] == 0).mean():.1%})")

# ── Filtro 1: eliminar rating = 0 ─────────────────────────────────────────────
explicit_df = ratings_df[ratings_df['Book-Rating'] > 0].copy().reset_index(drop=True)
print(f"\nTras eliminar rating=0:  {len(explicit_df):>12,}  ({len(explicit_df)/len(ratings_df):.1%} retenido)")
```

Expected:
```
Ratings cargados:             1,149,780
  Rating = 0 (ausente):         716,109  (62.3%)

Tras eliminar rating=0:         433,671  (37.7% retenido)
```

- [ ] **Step 3: Agregar celda de filtrado k-core iterativo**

```python
def kcore_filter(df, k):
    """Filtra iterativamente usuarios y libros con < k ratings hasta convergencia."""
    prev_len = -1
    iteration = 0
    while len(df) != prev_len:
        prev_len = len(df)
        iteration += 1
        user_counts = df.groupby('User-ID').size()
        df = df[df['User-ID'].isin(user_counts[user_counts >= k].index)]
        book_counts = df.groupby('ISBN').size()
        df = df[df['ISBN'].isin(book_counts[book_counts >= k].index)]
        removed = prev_len - len(df)
        print(f"  Iteración {iteration}: {len(df):>10,} interacciones  (−{removed:,})")
    return df.reset_index(drop=True)

print(f"Aplicando k-core con K_MIN={K_MIN}:")
filtered_df = kcore_filter(explicit_df, K_MIN)

n_users_final = filtered_df['User-ID'].nunique()
n_books_final = filtered_df['ISBN'].nunique()
print(f"\nResultado final:")
print(f"  Usuarios:        {n_users_final:>10,}")
print(f"  Libros:          {n_books_final:>10,}")
print(f"  Interacciones:   {len(filtered_df):>10,}  ({len(filtered_df)/len(explicit_df):.1%} de ratings explícitos)")
```

Expected (real data, k=5):
```
Aplicando k-core con K_MIN=5:
  Iteración 1: 152,xxx interacciones  (−xxx)
  Iteración 2: ... (hasta convergencia)

Resultado final:
  Usuarios:            ~14,220
  Libros:              ~14,535
  Interacciones:      ~152,280  (~35.1% de ratings explícitos)
```

- [ ] **Step 4: Agregar celda markdown de conclusión**

```markdown
### ✅ Conclusiones — Filtrado

- **Filtro rating=0:** eliminados 716,109 registros (62.3%). Quedan 433,671 ratings explícitos (1–10).
- **K-core k=5:** filtrado iterativo convergió eliminando usuarios y libros con señal insuficiente.
- **Dataset filtrado:** los valores exactos de usuarios, libros e interacciones se registran arriba y se guardarán en `dataset_stats.json`.
```

- [ ] **Step 5: Commit**

```bash
git add notebooks/02_data_preparation.ipynb
git commit -m "feat: add data prep section 1 - load and filter"
```

---

### Task 3: Sección 2 — Encoding

**Files:**
- Modify: `notebooks/02_data_preparation.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

```markdown
---
## Sección 2: Encoding

Convertimos `User-ID` e `ISBN` (strings) a índices enteros continuos 0-based. Los índices se asignan en orden de frecuencia descendente: el usuario/libro más activo recibe el índice 0. Esto facilita la construcción de matrices sparse y el debugging.
```

- [ ] **Step 2: Agregar celda de construcción de mappings y encoding**

```python
# ── Construir mappings ordenados por frecuencia descendente ───────────────────
user_freq = filtered_df.groupby('User-ID').size().sort_values(ascending=False)
isbn_freq  = filtered_df.groupby('ISBN').size().sort_values(ascending=False)

user_id_map = {uid:  idx for idx, uid  in enumerate(user_freq.index)}
isbn_map    = {isbn: idx for idx, isbn in enumerate(isbn_freq.index)}

# ── Aplicar encoding ──────────────────────────────────────────────────────────
filtered_df['user_idx'] = filtered_df['User-ID'].map(user_id_map)
filtered_df['isbn_idx'] = filtered_df['ISBN'].map(isbn_map)

encoded_df = filtered_df[['user_idx', 'isbn_idx', 'Book-Rating']].copy()

n_users = len(user_id_map)
n_books = len(isbn_map)

print(f"Usuarios codificados: {n_users:,}  (índices 0 – {n_users-1})")
print(f"Libros codificados:   {n_books:,}  (índices 0 – {n_books-1})")
print(f"Interacciones:        {len(encoded_df):,}")
print(f"\nEjemplo de encoded_df:")
print(encoded_df.head())
```

- [ ] **Step 3: Agregar celda de verificación de encoding**

```python
# ── Verificar que los índices son contiguos y 0-based ─────────────────────────
assert set(encoded_df['user_idx'].unique()) == set(range(n_users)), "user_idx no es contiguo"
assert set(encoded_df['isbn_idx'].unique()) == set(range(n_books)), "isbn_idx no es contiguo"
assert encoded_df[['user_idx', 'isbn_idx', 'Book-Rating']].isnull().sum().sum() == 0, "Nulos en encoded_df"

print("✓ user_idx: contiguo 0-based, sin nulos")
print("✓ isbn_idx: contiguo 0-based, sin nulos")
print(f"✓ Dimensión de la matriz: {n_users:,} × {n_books:,} = {n_users * n_books:,} celdas")
```

- [ ] **Step 4: Agregar celda markdown de conclusión**

```markdown
### ✅ Conclusiones — Encoding

- `user_id_map` y `isbn_map` son diccionarios Python con índices 0-based ordenados por frecuencia descendente.
- `encoded_df` contiene solo columnas `user_idx`, `isbn_idx`, `Book-Rating` — listo para splits.
- Los mappings se guardarán como pickle en Sección 5.
```

- [ ] **Step 5: Commit**

```bash
git add notebooks/02_data_preparation.ipynb
git commit -m "feat: add data prep section 2 - encoding"
```

---

### Task 4: Sección 3 — Split 80/10/10

**Files:**
- Modify: `notebooks/02_data_preparation.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

```markdown
---
## Sección 3: Split Global 80/10/10

Dividimos aleatoriamente con `random_state=42` (reproducible). Estrategia: split global (no por usuario), apropiado para este dataset que no tiene timestamps confiables.

**Nota:** Con un split global aleatorio, es matemáticamente esperado que una misma interacción (user, book) no aparezca en más de un split — cada fila va a exactamente un split. Sin embargo, el mismo usuario puede tener interacciones en train Y en test (con distintos libros). Esto se analiza en la Sección 4.
```

- [ ] **Step 2: Agregar celda de split**

```python
# ── Split 1: train (80%) vs temp (20%) ────────────────────────────────────────
train_df, temp_df = train_test_split(
    encoded_df,
    test_size=1 - TRAIN_RATIO,
    random_state=SPLIT_SEED
)

# ── Split 2: val (10%) vs test (10%) ──────────────────────────────────────────
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=SPLIT_SEED
)

train_df = train_df.reset_index(drop=True)
val_df   = val_df.reset_index(drop=True)
test_df  = test_df.reset_index(drop=True)

total = len(train_df) + len(val_df) + len(test_df)
assert total == len(encoded_df), "Split incompleto — filas perdidas"

print(f"{'Split':<8} {'Filas':>10} {'Ratio':>8}")
print("─" * 30)
print(f"{'Train':<8} {len(train_df):>10,} {len(train_df)/total:>8.1%}")
print(f"{'Val':<8} {len(val_df):>10,} {len(val_df)/total:>8.1%}")
print(f"{'Test':<8} {len(test_df):>10,} {len(test_df)/total:>8.1%}")
print(f"{'TOTAL':<8} {total:>10,} {'100.0%':>8}")
print(f"\nSeed: {SPLIT_SEED} — reproducible")
```

- [ ] **Step 3: Agregar celda markdown de conclusión**

```markdown
### ✅ Conclusiones — Split

- Split global aleatorio con `random_state=42`. Cada fila va a exactamente un split (sin duplicados entre splits).
- Los ratios son 80/10/10. Los tamaños exactos dependen del dataset filtrado.
- La semilla 42 garantiza reproducibilidad: re-ejecutar produce los mismos splits.
```

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_data_preparation.ipynb
git commit -m "feat: add data prep section 3 - 80/10/10 split"
```

---

### Task 5: Sección 4 — Validación Completa

**Files:**
- Modify: `notebooks/02_data_preparation.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

```markdown
---
## Sección 4: Validación Completa

Verificamos tres aspectos:
1. **Leakage:** ¿el mismo par (user_idx, isbn_idx) aparece en más de un split?
2. **Cobertura:** ¿hay usuarios o libros en val/test que no aparecen en train?
3. **Distribución:** ¿los ratings están distribuidos de forma similar en los tres splits?
```

- [ ] **Step 2: Agregar celda de leakage check**

```python
# ── Check 1: Leakage entre splits ─────────────────────────────────────────────
train_pairs = set(zip(train_df['user_idx'], train_df['isbn_idx']))
val_pairs   = set(zip(val_df['user_idx'],   val_df['isbn_idx']))
test_pairs  = set(zip(test_df['user_idx'],  test_df['isbn_idx']))

val_overlap  = val_pairs  & train_pairs
test_overlap = test_pairs & train_pairs

print("── Leakage (pares user_idx+isbn_idx duplicados entre splits) ────")
print(f"  Overlap val  ↔ train: {len(val_overlap):,}  ({len(val_overlap)/len(val_pairs):.2%} de val)")
print(f"  Overlap test ↔ train: {len(test_overlap):,}  ({len(test_overlap)/len(test_pairs):.2%} de test)")
print()
if len(val_overlap) == 0 and len(test_overlap) == 0:
    print("✓ Sin leakage — cada par (user, book) aparece en un solo split")
else:
    print("ℹ️  Leakage presente — esperado con split global aleatorio.")
    print("   El modelo verá estas interacciones en train antes de evaluarlas en val/test.")
    print("   Para un split sin leakage, usar leave-last-out por usuario en notebook futuro.")
```

- [ ] **Step 3: Agregar celda de cobertura**

```python
# ── Check 2: Cobertura — usuarios y libros en val/test vs train ───────────────
train_users = set(train_df['user_idx'])
train_books = set(train_df['isbn_idx'])

for split_name, split_df in [("Val", val_df), ("Test", test_df)]:
    unseen_users = set(split_df['user_idx']) - train_users
    unseen_books = set(split_df['isbn_idx']) - train_books
    total_users  = split_df['user_idx'].nunique()
    total_books  = split_df['isbn_idx'].nunique()
    print(f"── {split_name} ──────────────────────────────────────────────────")
    print(f"  Usuarios únicos:           {total_users:,}")
    print(f"  Usuarios no vistos en train: {len(unseen_users):,}  ({len(unseen_users)/total_users:.1%})")
    print(f"  Libros únicos:             {total_books:,}")
    print(f"  Libros no vistos en train:   {len(unseen_books):,}  ({len(unseen_books)/total_books:.1%})")
    print()
```

- [ ] **Step 4: Agregar celda de distribución de ratings y sparsity**

```python
# ── Check 3: Distribución de ratings y sparsity por split ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
colors = ['steelblue', 'coral', 'mediumseagreen']

for ax, color, (split_name, split_df) in zip(axes, colors, [("Train", train_df), ("Val", val_df), ("Test", test_df)]):
    rc = split_df['Book-Rating'].value_counts().sort_index()
    ax.bar(rc.index, rc.values, color=color, edgecolor='white', width=0.8)
    ax.set_title(f"{split_name}\n{len(split_df):,} interacciones | mean={split_df['Book-Rating'].mean():.2f}")
    ax.set_xlabel('Rating')
    ax.set_ylabel('Count')
    ax.set_xticks(range(1, 11))

plt.tight_layout()
plt.figtext(0.99, 0.01, 'Fuente: Book-Crossing Dataset — Kaggle / arashnic',
            ha='right', va='bottom', fontsize=8, color='grey')
plt.savefig(f"{DATA_DIR}/fig_splits_distribution.png", bbox_inches="tight")
plt.show()

print("── Sparsity por split ───────────────────────────────────────────")
for split_name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    sp = 1 - len(split_df) / (n_users * n_books)
    print(f"  {split_name}: {len(split_df):>8,} interacciones | sparsity = {sp:.4%} | mean rating = {split_df['Book-Rating'].mean():.2f}")
```

- [ ] **Step 5: Agregar celda markdown de conclusión**

```markdown
### ✅ Conclusiones — Validación

- **Leakage:** reportado arriba. Con split global aleatorio, cada fila va a un solo split, pero un mismo usuario puede tener interacciones en train y en test (con diferentes libros) — comportamiento esperado y documentado.
- **Cobertura:** usuarios y libros no vistos en train representan casos de cold-start genuinos en evaluación. El modelo CF no puede predecir para entidades no vistas — se reportan como métricas informativas.
- **Distribución de ratings:** los tres splits tienen distribuciones similares (media ~7.6), confirmando que el split aleatorio es representativo.
- **Sparsity:** consistente y muy alta en todos los splits — esperado para CF.
```

- [ ] **Step 6: Commit**

```bash
git add notebooks/02_data_preparation.ipynb data/fig_splits_distribution.png
git commit -m "feat: add data prep section 4 - full validation"
```

---

### Task 6: Sección 5 — Exportación

**Files:**
- Modify: `notebooks/02_data_preparation.ipynb`

- [ ] **Step 1: Agregar celda markdown de sección**

```markdown
---
## Sección 5: Exportación

Guardamos todos los outputs en `data/processed/`:
- **Splits** como Parquet (eficiente en disco y carga)
- **Mappings** como pickle (diccionarios Python nativos)
- **Stats** como JSON (legible, versionable, trazable)
```

- [ ] **Step 2: Agregar celda de exportación**

```python
# ── Parquet splits ─────────────────────────────────────────────────────────────
train_df.to_parquet(f"{OUTPUT_DIR}/train.parquet", index=False)
val_df.to_parquet(f"{OUTPUT_DIR}/val.parquet",     index=False)
test_df.to_parquet(f"{OUTPUT_DIR}/test.parquet",   index=False)

# ── Mappings pickle ────────────────────────────────────────────────────────────
with open(f"{OUTPUT_DIR}/user_id_map.pkl", "wb") as f:
    pickle.dump(user_id_map, f)
with open(f"{OUTPUT_DIR}/isbn_map.pkl", "wb") as f:
    pickle.dump(isbn_map, f)

# ── Dataset stats JSON ────────────────────────────────────────────────────────
stats = {
    "k_min":        K_MIN,
    "split_seed":   SPLIT_SEED,
    "train_ratio":  TRAIN_RATIO,
    "val_ratio":    VAL_RATIO,
    "n_users":      n_users,
    "n_books":      n_books,
    "n_train":      len(train_df),
    "n_val":        len(val_df),
    "n_test":       len(test_df),
    "n_total":      len(encoded_df),
    "date":         "2026-04-21"
}
with open(f"{OUTPUT_DIR}/dataset_stats.json", "w") as f:
    json.dump(stats, f, indent=2)

# ── Verificación de archivos ──────────────────────────────────────────────────
print(f"{'Archivo':<25} {'Tamaño':>10}")
print("─" * 37)
for fname in ["train.parquet", "val.parquet", "test.parquet",
              "user_id_map.pkl", "isbn_map.pkl", "dataset_stats.json"]:
    path = f"{OUTPUT_DIR}/{fname}"
    size_kb = os.path.getsize(path) / 1024
    print(f"  {fname:<23} {size_kb:>8.1f} KB")
print("\n✓ Todos los archivos exportados correctamente")
```

- [ ] **Step 3: Agregar celda markdown de conclusión**

```markdown
### ✅ Conclusiones — Exportación

- 6 archivos generados en `data/processed/`
- Los archivos Parquet son cargables con `pd.read_parquet()` en notebook 03
- Los mappings se cargan con `pickle.load()` — necesarios para decodificar predicciones a User-ID/ISBN reales
- `dataset_stats.json` documenta los parámetros exactos usados — esencial para reproducibilidad
```

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_data_preparation.ipynb
git commit -m "feat: add data prep section 5 - export parquet + pickle + json"
```

---

### Task 7: Sección 6 — Resumen Final

**Files:**
- Modify: `notebooks/02_data_preparation.ipynb`

- [ ] **Step 1: Agregar celda markdown de resumen**

```markdown
---
## Sección 6: Resumen Final

### Dataset preparado para el modelo CF

| Métrica | Valor |
|---|---|
| Usuarios en modelo | `n_users` |
| Libros en modelo | `n_books` |
| Interacciones totales | `n_total` |
| Train | `n_train` |
| Val | `n_val` |
| Test | `n_test` |
| Cold-start threshold | k=5 |
| Split seed | 42 |

### Checklist para `03_model_cf.ipynb`

- [ ] Cargar `data/processed/train.parquet`, `val.parquet`, `test.parquet` con `pd.read_parquet()`
- [ ] Cargar `user_id_map.pkl` e `isbn_map.pkl` con `pickle.load()`
- [ ] Leer `dataset_stats.json` para obtener `n_users` y `n_books`
- [ ] Construir matriz sparse: `scipy.sparse.csr_matrix` de shape `(n_users, n_books)` desde train
- [ ] Implementar Matrix Factorization (SVD / ALS)
- [ ] Evaluar con RMSE y MAE en val set
- [ ] Reporte final en test set

---
*Notebook generado como parte del proyecto: Book Recommendation System — Paso 2 de 5*
*Fecha: 2026-04-21*
```

- [ ] **Step 2: Agregar celda code que imprime el resumen con valores reales**

```python
print("═" * 50)
print("  DATASET LISTO PARA EL MODELO CF")
print("═" * 50)
print(f"  Usuarios:       {n_users:>10,}")
print(f"  Libros:         {n_books:>10,}")
print(f"  Train:          {len(train_df):>10,}")
print(f"  Val:            {len(val_df):>10,}")
print(f"  Test:           {len(test_df):>10,}")
print(f"  Total:          {len(encoded_df):>10,}")
print(f"  k_min:          {K_MIN:>10}")
print(f"  Seed:           {SPLIT_SEED:>10}")
print("═" * 50)
print(f"\nOutputs en: {OUTPUT_DIR}/")
```

- [ ] **Step 3: Ejecutar todo el notebook de inicio a fin (Kernel → Restart & Run All)**

Verificar que todas las celdas corren sin errores y los 6 archivos de output existen en `data/processed/`.

- [ ] **Step 4: Commit final**

```bash
git add notebooks/02_data_preparation.ipynb
git commit -m "feat: complete data preparation notebook - all sections"
```

---

## Self-Review

**Cobertura del spec:**
- ✅ Section 0 (Setup + params centralizados) → Task 1
- ✅ Section 1 (Carga + filtro rating=0 + k-core iterativo) → Task 2
- ✅ Section 2 (Encoding con mappings por frecuencia) → Task 3
- ✅ Section 3 (Split 80/10/10 con seed) → Task 4
- ✅ Section 4 (Validación: leakage + cobertura + distribución + sparsity) → Task 5
- ✅ Section 5 (Export: Parquet + pickle + JSON) → Task 6
- ✅ Section 6 (Resumen + checklist notebook 03) → Task 7
- ✅ pyarrow instalado → Task 0
- ✅ OUTPUT_DIR creado con `exist_ok=True` → Task 1
- ✅ `dataset_stats.json` con todos los campos del spec → Task 6
- ✅ Nota de leakage con split global documentada → Task 5

**Placeholders:** ninguno. Todo el código es completo y ejecutable.

**Consistencia de tipos:**
- `user_id_map` definido en Task 3 como `dict {str → int}`, usado en Task 6 con `pickle.dump` ✓
- `isbn_map` igual ✓
- `encoded_df` definido en Task 3, usado en Tasks 4, 5 ✓
- `train_df`, `val_df`, `test_df` definidos en Task 4, usados en Tasks 5, 6 ✓
- `n_users`, `n_books` definidos en Task 3, usados en Tasks 5, 6, 7 ✓

**Nota sobre leakage:** La celda de validación reporta overlap correctamente sin hacer `assert` — con un split global el leakage de pares es 0 (cada fila va a un solo split), pero un usuario puede aparecer en train Y test con distintos libros. El código refleja esto correctamente.
