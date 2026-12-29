# Instrucciones para Claude Code — Laboratorio Integrador #2 (Aprendizaje no supervisado)

**Estudiante:** Bryan Alexander Pilco Benavides
**Notebook base:** `../UL_Lab_Int_2.ipynb` (38 celdas, índices 0–37)
**Notebook de entrega:** `../S2_Lab_Int_2_Pilco_Bryan.ipynb`
**Dataset:** Wine Quality – red (UCI): 1 599 × 11 variables fisicoquímicas; la columna `quality` se excluye
**Tema:** autoencoder (AE) sparse undercomplete + GMM y clustering aglomerativo en 9 espacios

---

## 0. Reglas estrictas

1. **No ejecutes nada del laboratorio.** Bryan lo ejecutará en Google Colab. No corras celdas, Python con código del notebook, `nbconvert`, `papermill` ni `pip install`, y no descargues el dataset. Tu trabajo es escribir el contenido de las celdas.
2. **No modifiques `UL_Lab_Int_2.ipynb`.** Cópialo como `S2_Lab_Int_2_Pilco_Bryan.ipynb` en la carpeta `TALLERES` y trabaja en la copia. No toques los notebooks del Lab 1.
3. **Conserva todas las celdas del enunciado**, en su orden. Rellena las celdas `# TODO` y las que se indican abajo; puedes insertar celdas nuevas a continuación de las existentes.
4. Edita con NotebookEdit usando el **id de celda** (los índices cambian al insertar). Deja `outputs: []` y `execution_count: null`; el JSON debe quedar válido (nbformat 4.5, cada celda nueva con `id` único).
5. **Punto 4 (celda `e4d29616`) y Punto 5 (celda `d3566b60`): PROHIBIDO usar IA.** No las edites en absoluto: sin borradores, frases modelo, sugerencias ni preguntas guía adicionales. Tampoco rellenes la tabla de triangulación de `8bd1efb6`.
   - Por la misma razón, el código **no debe imprimir interpretaciones** ("el AE mejora…", "GMM es mejor porque…"). Solo cifras, tablas, figuras y advertencias técnicas.
6. **No inventes resultados.** Ninguna celda markdown puede contener cifras de métricas, pérdidas o k seleccionados: aún no existen. Las tablas de resultados se generan por código.
7. Código compatible con Colab (Python 3.12+, scikit-learn ≥ 1.6, TensorFlow/Keras 3), sin rutas de Windows. Comentarios, textos y etiquetas de figuras en español.
8. No hagas `git commit` ni `git push`.
9. Usa solo técnicas del alcance del laboratorio. Nada de VAE, denoising AE, Spectral Clustering, t-SNE ni UMAP.

---

## 1. Mapa de celdas

| Índice | id | Tipo | Qué hacer |
|---:|---|---|---|
| 0 | `19fb9ccc` | md | Completar nombre y dataset. Fecha: `[COMPLETAR]` |
| 1, 2 | `8be0662c`, `58f0af86` | md | No tocar |
| 3 | `2fee907b` | code | Setup, semillas y constantes (§2) |
| 4 | `831377e5` | md | No tocar |
| 5 | `e0461a71` | md | Borrador de 1.1, máx. 200 palabras (§3.1) |
| 6 | `90e8f7b0` | md | No tocar |
| 7 | `0ef4b177` | md | Rellenar la ficha del dataset (§3.2) |
| 8 | `5b9d30d7` | code | Carga y calidad (§3.3) |
| 9 | `05a745ca` | code | Análisis exploratorio (§3.4) |
| 10 | `8ba24ca6` | md | No tocar; insertar debajo una celda md de decisiones de preprocesamiento (§3.5) |
| 11 | `8ba5ac5d` | code | Matriz X, partición y escalado (§3.5) |
| 12 | `8c3f2b2d` | md | No tocar |
| 13 | `6ec37b3e` | md | No tocar; insertar debajo una celda md con la descripción del AE (§4.1) |
| 14 | `f0947af0` | code | Definición del AE y del encoder (§4.2) |
| 15 | `85a540a4` | code | Entrenamiento de las 8 configuraciones (§4.3) |
| 16 | `2918bc69` | code | Matrices latentes y diagnóstico de colapso (§4.4) |
| 17 | `c5e3320c` | code | Curvas de pérdida y espacios latentes (§4.5) |
| 18 | `c3b7d1ef` | md | Dejar la tabla; insertar debajo código que la genere (§4.6) |
| 19 | `095232b8` | md | No tocar; insertar debajo una celda md (protocolo y regla de k) y una de código (funciones comunes) (§5) |
| 20 | `080c5600` | md | No tocar; la justificación de Ward va en la celda de protocolo |
| 21 | `20cf3800` | code | Aglomerativo, espacio original (§6.1) |
| 22 | `0a44f372` | md | No tocar |
| 23 | `70fb63a3` | code | GMM, espacio original (§6.2) |
| 24 | `73ee4b0f` | md | No tocar |
| 25 | `3311573a` | code | Aglomerativo, 8 espacios latentes (§6.3) |
| 26 | `47a1d887` | md | No tocar |
| 27 | `e246ee6c` | code | GMM, 8 espacios latentes (§6.4) |
| 28 | `7cbd2ed7` | md | No tocar |
| 29 | `efb6e48d` | code | Tabla de 126 filas, curvas y resumen de 18 filas (§7.1) |
| 30 | `b518f648` | code | Tamaños y perfiles en variables originales (§7.2); insertar debajo una celda de evidencia (§7.3) |
| 31 | `8bd1efb6` | md | **No tocar** |
| 32 | `e4d29616` | md | **No tocar** (sin IA) |
| 33 | `ea7d06ea` | md | **No tocar** |
| 34 | `d3566b60` | md | **No tocar** (sin IA) |
| 35 | `54e7a931` | md | Prellenar parcialmente (§8) |
| 36, 37 | `81265d03`, `91a626e6` | md | No tocar ni marcar casillas; insertar al final una celda de código con los archivos generados (§9) |

---

## 2. Setup (celda `2fee907b`)

Conserva los imports del enunciado y sustituye el `TODO`. Bloque de referencia (incluye los imports originales):

```python
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import io, sys, time, warnings, zipfile, urllib.request
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import scipy
import sklearn
from IPython.display import display
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import AgglomerativeClustering
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
)
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import tensorflow as tf
import keras
from keras import layers, regularizers

SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)      # fija Python, NumPy y TensorFlow

# --- Constantes del experimento ---
DROP_DUPLICATES = True
VAL_SIZE = 0.20
Z_DIMS = [2, 3, 4, 5]                  # z < d = 11; incluye z = 3 (obligatorio)
L1_VALUES = [1e-3, 1e-2]               # lambda_1 y lambda_2 sobre las activaciones latentes
HIDDEN = 8                             # neuronas de la capa oculta (11 > 8 > z)
EPOCHS, BATCH_SIZE, LR = 300, 32, 1e-3
K_RANGE = list(range(2, 9))            # k = 2..8 clusters
LINKAGE = "ward"
COV_TYPE = "full"
GMM_PARAMS = dict(covariance_type=COV_TYPE, init_params="kmeans", n_init=10,
                  max_iter=500, tol=1e-3, reg_covar=1e-6, random_state=SEED)
EPS_SIL = 0.01                         # margen de empate en Silhouette
MIN_PCT = 5.0                          # % para SEÑALAR clusters pequeños (no los descarta)
```

Además:
- Imprimir versiones de Python, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, TensorFlow y Keras.
- Silenciar solo ruido del entorno (`DeprecationWarning` de `jupyter_client`, avisos de `pyparsing`, mensajes `utcnow`). **No** silenciar `ConvergenceWarning`, `UserWarning` ni `RuntimeWarning`.
- Función `imprimir_md(df)` con `df.to_markdown(index=False)` y alternativa `df.to_string()` si falta `tabulate`.
- Comentario: ejecutar con entorno **CPU**; la GPU no acelera un AE tan pequeño y puede alterar la reproducibilidad.

---

## 3. Punto 1 — Problema y datos (3 pts)

### 3.1 Celda `e0461a71` — Planteamiento
La IA está permitida en este punto. Redacta un borrador de **máximo 180 palabras** (límite: 200), encabezado por `[BORRADOR — REVISAR POR EL ESTUDIANTE Y ELIMINAR ESTA MARCA]`. Debe cubrir:
- Contexto: composición fisicoquímica del vino tinto portugués *Vinho Verde*.
- Unidad de análisis: una muestra de vino con 11 variables numéricas.
- Interés de agrupar sin etiquetas: segmentar perfiles químicos, apoyo a control de calidad.
- Objetivo contrastable: comparar, con el mismo protocolo, el espacio original estandarizado contra 8 espacios latentes con GMM y aglomerativo.
- La pregunta orientadora. No anticipar resultados.

### 3.2 Celda `0ef4b177` — Ficha
| Campo | Contenido |
|---|---|
| Nombre / fuente / enlace | Wine Quality, variante **red** (`winequality-red.csv`). UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/186/wine+quality . Cita: Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset]. https://doi.org/10.24432/C56S3T |
| Unidad de análisis | Una muestra de vino tinto *Vinho Verde* |
| N.º de observaciones y características originales | 1 599 × 11 (más `quality`). Conjunto de trabajo: ver salida de la celda de carga |
| Descripción de las características | Acidez fija, acidez volátil, ácido cítrico, azúcar residual, cloruros, SO₂ libre, SO₂ total, densidad, pH, sulfatos, alcohol. Todas numéricas continuas |
| Columnas excluidas | `quality` (puntuación sensorial): no interviene en entrenamiento, métricas ni elección de k |
| Faltantes, duplicados, outliers | Sin faltantes declarados en UCI (se verifica). Duplicados exactos eliminados. Outliers conservados y reportados |
| Licencia y limitaciones | CC BY 4.0. Un solo tipo de vino y región; sin información de productor ni uva; UCI no documenta el origen de los duplicados |

### 3.3 Celda `5b9d30d7` — Carga y calidad

```python
URL_UCI = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
URL_ESPEJO = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"

def _descargar(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def _desde_uci():
    with zipfile.ZipFile(io.BytesIO(_descargar(URL_UCI))) as z:
        return pd.read_csv(io.BytesIO(z.read("winequality-red.csv")), sep=";")

def _desde_espejo():
    return pd.read_csv(io.BytesIO(_descargar(URL_ESPEJO)), sep=";")

def _desde_subida():
    from google.colab import files
    print("Suba winequality-red.csv")
    return pd.read_csv(io.BytesIO(next(iter(files.upload().values()))), sep=";")

df_raw = None
for nombre, f in [("UCI (zip oficial)", _desde_uci), ("Espejo GitHub (mlflow)", _desde_espejo),
                  ("Subida manual", _desde_subida)]:
    try:
        df_raw = f()
        print("[OK] Fuente utilizada:", nombre)
        break
    except Exception as e:
        print(f"[AVISO] Falló {nombre}: {type(e).__name__}: {e}")
assert df_raw is not None and df_raw.shape == (1599, 12) and "quality" in df_raw.columns

FEATURES = [c for c in df_raw.columns if c != "quality"]
D = len(FEATURES)
n_dup = int(df_raw.duplicated(subset=FEATURES).sum())
df = df_raw.drop_duplicates(subset=FEATURES) if DROP_DUPLICATES else df_raw.copy()
print(f"Duplicados en las {D} variables: {n_dup} | antes: {len(df_raw)} | después: {len(df)}")
```

Mostrar además:
- Tipos, faltantes por columna, `describe().T`, y una tabla con el significado de cada variable en español.
- Tabla de escala: mínimo, máximo, rango, asimetría y curtosis.
- Outliers por regla IQR (1,5·IQR): conteo y % por variable. **No eliminarlos**; comentar que pueden ser composiciones reales, y que su efecto se vigila con el tamaño de los clusters.
- Comentario sobre duplicados: se eliminan porque dos filas idénticas tienen distancia 0, inflan densidades en GMM/Ward y podrían quedar a la vez en entrenamiento y validación del AE. Admitir que algunas podrían ser vinos distintos con mediciones iguales.
- No eliminar el índice original (`df.index`).

### 3.4 Celda `05a745ca` — EDA
Figuras con título y ejes en español:
1. Histogramas de las 11 variables (grid 3×4, panel sobrante oculto).
2. Boxplots en unidades originales en un solo eje (se ven las diferencias de escala) y boxplots estandarizados (dispersión y extremos). La estandarización es aquí solo ilustrativa.
3. Matriz de correlación con valores anotados y lista impresa de los 8 pares con mayor |r|.
4. Scatter matrix de 5 variables: `fixed acidity`, `density`, `alcohol`, `total sulfur dioxide`, `sulphates`.

No colorear por `quality`.

### 3.5 Preprocesamiento

**Celda md nueva debajo de `8ba24ca6`** (breve): exclusión de `quality`; `StandardScaler` porque SO₂ total y densidad difieren en órdenes de magnitud y dominarían las distancias euclidianas y el MSE; escalador ajustado solo con entrenamiento; partición 80/20 única para los 8 AE; clustering sobre todas las observaciones de trabajo; muestras tratadas como independientes porque UCI no aporta identificador de grupo. **No se reescalan los espacios latentes**, para evaluar la geometría que el encoder aprendió.

**Celda `8ba5ac5d`:**

```python
X = df[FEATURES].to_numpy(dtype=float)
idx_orig = df.index.to_numpy()
pos_tr, pos_va = train_test_split(np.arange(len(X)), test_size=VAL_SIZE, random_state=SEED)
scaler = StandardScaler().fit(X[pos_tr])              # solo entrenamiento
Xs = scaler.transform(X)                              # todo el conjunto, mismo orden
Xs_tr, Xs_va = Xs[pos_tr].astype("float32"), Xs[pos_va].astype("float32")
assert np.isfinite(Xs).all() and D == 11
```

Guardar `particiones_indices.csv` (`indice_original`, `particion`) e imprimir una tabla de formas.

---

## 4. Punto 2 — Autoencoder y espacios latentes (6 pts)

### 4.1 Celda md nueva debajo de `6ec37b3e`: descripción y justificación
- Arquitectura: `11 → Dense(8, ReLU) → Dense(z, ReLU, L1 sobre activaciones) → Dense(8, ReLU) → Dense(11, lineal)`. Es undercomplete porque z < 11.
- Sigue la implementación de clase (MMIA_C7, pp. 15–16: ReLU + `activity_regularizer=l1`, Adam, MSE, batch 32), con dos cambios justificados: una capa oculta por lado, y **salida lineal en lugar de sigmoide**, porque los datos estandarizados tienen valores negativos y mayores que 1.
- L1 se aplica a las **activaciones** (`activity_regularizer`), no a los pesos (`kernel_regularizer`).
- λ ∈ {0,001; 0,01}: dos valores separados por un orden de magnitud, elegidos con una prueba piloto previa en la que ninguna configuración colapsó.
- Diseño factorial 4 × 2: solo cambian z y λ. Misma semilla, partición, épocas, batch y optimizador.
- Épocas fijas (300), sin early stopping, para que las 8 condiciones sean comparables. Pérdida total = MSE + penalización L1; las configuraciones se comparan por **MSE**, no por pérdida total.
- Precaución técnica: L1 favorece activaciones pequeñas, pero no garantiza muchos ceros exactos. Por eso se reporta el porcentaje de activaciones casi nulas.

### 4.2 Celda `f0947af0`

```python
def construir_ae(z, l1):
    entrada = keras.Input(shape=(D,), name="entrada")
    h = layers.Dense(HIDDEN, activation="relu", name="enc_oculta")(entrada)
    latente = layers.Dense(z, activation="relu",
                           activity_regularizer=regularizers.L1(l1), name="latente")(h)
    h = layers.Dense(HIDDEN, activation="relu", name="dec_oculta")(latente)
    salida = layers.Dense(D, activation="linear", name="reconstruccion")(h)
    ae = keras.Model(entrada, salida, name=f"AE_z{z}")
    encoder = keras.Model(entrada, latente, name=f"encoder_z{z}")
    ae.compile(optimizer=keras.optimizers.Adam(LR), loss="mse", metrics=["mse"])
    return ae, encoder
```

Mostrar `summary()` de un solo ejemplo (z = 3).

### 4.3 Celda `85a540a4`

```python
CONFIGS = [{"id": f"AE-{i:02d}", "z": z, "l1": l1}
           for i, (z, l1) in enumerate([(z, l) for z in Z_DIMS for l in L1_VALUES], start=1)]
modelos = {}
for c in CONFIGS:
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)          # misma inicialización para cada z
    ae, encoder = construir_ae(c["z"], c["l1"])
    t0 = time.time()
    hist = ae.fit(Xs_tr, Xs_tr, validation_data=(Xs_va, Xs_va), epochs=EPOCHS,
                  batch_size=BATCH_SIZE, shuffle=True, verbose=0).history
    modelos[c["id"]] = {**c, "ae": ae, "encoder": encoder, "hist": hist, "tiempo": time.time() - t0}
    print(f"{c['id']} | z={c['z']} | L1={c['l1']:g} | MSE train={hist['mse'][-1]:.4f} | "
          f"MSE val={hist['val_mse'][-1]:.4f} | pérdida total val={hist['val_loss'][-1]:.4f} | "
          f"{modelos[c['id']]['tiempo']:.0f} s")
```

Añadir como referencia el MSE de validación de predecir la media de entrenamiento. Un AE que no lo mejore no ha aprendido.

### 4.4 Celda `2918bc69`

```python
espacios = {"Original": {"Z": Xs, "dim": D, "l1": None}}
diag = []
for id_ae, m in modelos.items():
    Z = m["encoder"].predict(Xs.astype("float32"), verbose=0).astype(float)   # salida del ENCODER
    assert Z.shape == (len(Xs), m["z"]) and np.isfinite(Z).all()
    espacios[id_ae] = {"Z": Z, "dim": m["z"], "l1": m["l1"]}
    sd = Z.std(axis=0)
    diag.append({"Espacio": id_ae, "N × z": f"{Z.shape[0]} × {Z.shape[1]}",
                 "desv. mín.": sd.min(), "desv. máx.": sd.max(),
                 "unidades inactivas": int((sd < 1e-3).sum()),
                 "% activaciones ≈ 0": 100 * (np.abs(Z) < 1e-3).mean(),
                 "vectores únicos": len(np.unique(Z.round(6), axis=0))})
diag = pd.DataFrame(diag)
ORDEN = list(espacios)
```

- Mostrar `diag` y guardar `espacios_latentes.npz` (8 matrices + `idx_orig`).
- Si hay unidades inactivas, imprimir `[ADVERTENCIA]` con el ID. No cambiar la configuración automáticamente ni ocultarlo.

### 4.5 Celda `c5e3320c`
1. **MSE de reconstrucción:** grid 2×4, train y validación por época, título con ID, z y λ, mismo eje y.
2. **Pérdida total vs. MSE en validación:** grid 2×4, para distinguir el aporte de L1.
3. **Ocho espacios latentes:** grid 2×4 (z = 2 → `z1, z2`; z = 3 → ejes 3D; z > 3 → PCA a 2D, con % de varianza en los ejes). Un solo color, sin `quality`. Título general: la proyección es solo visual y el clustering usa todas las dimensiones.

Definir aquí `dibujar_espacio(ax, Z, etiquetas=None)` para reutilizarla en el Punto 3, y `proyeccion(Z)` que calcule la PCA de visualización una sola vez por espacio.

### 4.6 Celda de código nueva debajo de `c3b7d1ef`
Generar `tabla_ae` con: Espacio, N × z, Arquitectura / activaciones, L1, Épocas / batch size, MSE train, **Pérdida de reconstrucción (val)**, pérdida total val y observaciones de colapso. Mostrar, guardar `resumen_autoencoders.csv` e imprimir en Markdown.

---

## 5. Protocolo común del Punto 3 (dos celdas nuevas debajo de `095232b8`)

### 5.1 Celda md: protocolo fijado antes del barrido
- **Aglomerativo:** enlace **Ward**, distancia euclidiana. Minimiza el aumento de varianza intra-cluster y es coherente con las tres métricas; single tiende a encadenar y es sensible a puntos puente (MMIA_C5, pp. 9–22).
- **GMM:** covarianza **full**, que permite elipses de orientación y tamaño distintos por componente, apropiado con variables correlacionadas. Coste: más parámetros, relevante en d = 11. EM con `init_params="kmeans"`, `n_init=10`, `max_iter=500`, `tol=1e-3`, `reg_covar=1e-6`, semilla 42 (MMIA_C6, pp. 6–12).
- **Regla de k, igual para ambos algoritmos y los 9 espacios:**
  1. Mayor Silhouette.
  2. Se consideran empatadas las soluciones a menos de 0,01 del máximo.
  3. Entre empatadas: menor Davies–Bouldin → mayor Calinski–Harabasz → menor k.
- BIC/AIC no intervienen en la regla; se reportan como contraste dentro de cada espacio.
- **Vigilancia de tamaños:** toda solución con un cluster menor al 5 % de N se marca, pero no se excluye. Se añade un análisis de sensibilidad con esa restricción.
- Métricas calculadas sobre todas las dimensiones del espacio, con distancia euclidiana.

### 5.2 Celda de código: funciones comunes

```python
N = len(Xs)
resultados, etiquetas, jerarquias, gmms = [], {}, {}, {}

def evaluar(Z, lab):
    lab = np.asarray(lab)
    tam = np.unique(lab, return_counts=True)[1]
    r = {"n_clusters": len(tam), "tam_min": int(tam.min()), "pct_min": 100 * tam.min() / len(lab),
         "Silhouette": np.nan, "Calinski-Harabasz": np.nan, "Davies-Bouldin": np.nan}
    if 2 <= len(tam) < len(lab):
        r["Silhouette"] = silhouette_score(Z, lab, metric="euclidean")
        r["Calinski-Harabasz"] = calinski_harabasz_score(Z, lab)
        r["Davies-Bouldin"] = davies_bouldin_score(Z, lab)
    return r

def registrar(espacio, algoritmo, k, lab, **extra):
    global resultados
    e = espacios[espacio]
    r = evaluar(e["Z"], lab)
    obs = list(extra.pop("obs", []))
    if r["n_clusters"] < k:
        obs.append(f"solo {r['n_clusters']} grupos no vacíos")
    if r["pct_min"] < MIN_PCT:
        obs.append(f"cluster < {MIN_PCT:g} % de N")
    # reemplaza la fila si la celda se vuelve a ejecutar
    resultados = [x for x in resultados
                  if (x["Espacio"], x["Algoritmo"], x["k"]) != (espacio, algoritmo, k)]
    resultados.append({"Espacio": espacio, "Dimensión": e["dim"], "L1": e["l1"], "Algoritmo": algoritmo,
                       "k": k, "Configuración": LINKAGE if algoritmo == "Aglomerativo" else COV_TYPE,
                       **r, "BIC": np.nan, "AIC": np.nan, "Convergió": None, **extra,
                       "Observaciones": "; ".join(obs) or "—"})
    etiquetas[(espacio, algoritmo, k)] = np.asarray(lab)

def barrido_aglomerativo(espacio):
    Z = espacios[espacio]["Z"]
    L = linkage(Z, method=LINKAGE, metric="euclidean")     # jerarquía usada en cortes y dendrograma
    jerarquias[espacio] = L
    for k in K_RANGE:
        registrar(espacio, "Aglomerativo", k, fcluster(L, t=k, criterion="maxclust") - 1)

def barrido_gmm(espacio):
    Z = espacios[espacio]["Z"]
    for k in K_RANGE:
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            g = GaussianMixture(n_components=k, **GMM_PARAMS).fit(Z)
        obs = [] if g.converged_ else ["EM no convergió"]
        obs += [str(a.message)[:80] for a in avisos if "sklearn" in str(a.filename)]
        eig_min = min(np.linalg.eigvalsh(c)[0] for c in g.covariances_)
        if eig_min < 10 * GMM_PARAMS["reg_covar"]:
            obs.append("componente casi singular")
        gmms[(espacio, k)] = g
        registrar(espacio, "GMM", k, g.predict(Z), BIC=g.bic(Z), AIC=g.aic(Z),
                  **{"Convergió": bool(g.converged_)}, obs=obs)

def seleccionar_k(tabla):
    t = tabla.dropna(subset=["Silhouette"])
    t = t[t["Silhouette"] >= t["Silhouette"].max() - EPS_SIL]
    return t.sort_values(["Davies-Bouldin", "Calinski-Harabasz", "k"], ascending=[True, False, True]).iloc[0]

def sub(espacio, algoritmo):
    t = pd.DataFrame(resultados)
    return t[(t["Espacio"] == espacio) & (t["Algoritmo"] == algoritmo)].sort_values("k")

def altura_corte(L, k):
    return (L[-k, 2] + L[-(k - 1), 2]) / 2      # umbral que deja exactamente k ramas
```

`predict` asigna cada observación a la componente de mayor probabilidad a posteriori. Definir también `dibujar_dendrograma(ax, espacio, k_sel)`: usa `dendrogram(jerarquias[espacio], truncate_mode="lastp", p=30, no_labels=True, ax=ax)` y una línea horizontal en `altura_corte`, y `graficar_metricas(ax_tres, tabla, titulo)`.

---

## 6. Punto 3 — Barridos (GMM 3 pts, aglomerativo 3 pts)

### 6.1 Celda `20cf3800` — Aglomerativo, original
- `barrido_aglomerativo("Original")`.
- Verificación: para k = 2…8, comparar los cortes de `fcluster` con `AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)` mediante `adjusted_rand_score`. Imprimir el ARI mínimo y avisar si es < 0,999. Es una comprobación entre implementaciones, no una métrica de calidad.
- Tabla con las tres métricas por k; dendrograma truncado con la línea de corte del k elegido; las tres curvas vs. k; solución elegida en PCA 2D coloreada por cluster, con tamaños en la leyenda.

### 6.2 Celda `70fb63a3` — GMM, original
- `barrido_gmm("Original")`; tabla con métricas, BIC, AIC y convergencia.
- Curvas **BIC y AIC** vs. k, con el mínimo marcado, y una línea vertical en el k elegido por la regla.
- Las tres métricas vs. k y la solución elegida en PCA 2D con tamaños.
- Resumen de la incertidumbre: % de observaciones con probabilidad máxima < 0,8 en la solución elegida.
- Imprimir k por regla, por BIC y por AIC, sin interpretarlos.

### 6.3 Celda `3311573a` — Aglomerativo, 8 latentes
- Barrido sobre `ORDEN[1:]`; tabla compacta por métrica (filas = espacio, columnas = k).
- Grid 2×4 de **dendrogramas**, uno por espacio, desde la misma jerarquía `jerarquias[...]` usada para las etiquetas.
- Grid 2×4 de soluciones elegidas con `dibujar_espacio`.

### 6.4 Celda `e246ee6c` — GMM, 8 latentes
- Barrido sobre `ORDEN[1:]`; mismas tablas compactas, más BIC y AIC.
- Grid 2×4 de curvas BIC/AIC con mínimos marcados. **Ejes y independientes**: los valores absolutos no son comparables entre espacios; ponerlo en el título.
- Grid 2×4 de soluciones elegidas.
- Listar ajustes sin convergencia o con componente casi singular. No ocultarlos.

---

## 7. Consolidación (métricas y selección de k, 2 pts)

### 7.1 Celda `efb6e48d`

```python
tabla_total = pd.DataFrame(resultados)
tabla_total["Espacio"] = pd.Categorical(tabla_total["Espacio"], ORDEN, ordered=True)
tabla_total = tabla_total.sort_values(["Espacio", "Algoritmo", "k"]).reset_index(drop=True)
assert len(tabla_total) == len(ORDEN) * 2 * len(K_RANGE) == 126
assert not tabla_total.duplicated(["Espacio", "Algoritmo", "k"]).any()

filas = []
for esp in ORDEN:
    for alg in ["GMM", "Aglomerativo"]:
        t = tabla_total[(tabla_total["Espacio"] == esp) & (tabla_total["Algoritmo"] == alg)]
        s = seleccionar_k(t)
        tam = np.sort(np.bincount(etiquetas[(esp, alg, s["k"])]))[::-1]
        es_gmm = alg == "GMM"
        filas.append({"Espacio": esp, "Dimensión": s["Dimensión"], "L1": s["L1"], "Algoritmo": alg,
                      "k seleccionado": int(s["k"]), "Silhouette ↑": s["Silhouette"],
                      "Calinski–Harabasz ↑": s["Calinski-Harabasz"], "Davies–Bouldin ↓": s["Davies-Bouldin"],
                      "k según BIC": int(t.loc[t["BIC"].idxmin(), "k"]) if es_gmm else "—",
                      "k según AIC": int(t.loc[t["AIC"].idxmin(), "k"]) if es_gmm else "—",
                      "Tamaños": " / ".join(map(str, tam)), "% cluster menor": s["pct_min"],
                      "Observaciones": s["Observaciones"]})
resumen = pd.DataFrame(filas)
assert len(resumen) == 18
```

- Mostrar las 126 filas completas (`pd.option_context("display.max_rows", None)`) y guardar `resultados_126.csv`.
- **Curvas comparables:** figura 2×3 (filas = algoritmo, columnas = métrica) con las 9 curvas. Original en negro y grueso; color por z; línea continua para λ₁ y discontinua para λ₂; leyenda única fuera de los ejes. Calinski–Harabasz en escala logarítmica.
- Mostrar `resumen`, guardar `resumen_18.csv` e imprimirlo en Markdown.
- Imprimir el resumen ordenado por Silhouette con el título **"Orden preliminar según la regla (la selección final la justifica el estudiante en el Punto 4)"**. No declarar un ganador.

### 7.2 Celda `b518f648` — Perfiles en variables originales
- Función reutilizable `perfil_clusters(espacio, algoritmo, k)`, con datos **en unidades originales** (`df[FEATURES]`): tamaño, %, media, mediana y desviación por cluster, más un heatmap de medias estandarizadas (`Xs`).
- Aplicarla a cuatro soluciones: Original–GMM, Original–Aglomerativo, y el latente mejor ubicado por la regla con cada algoritmo.
- Tabla de tamaños de las 18 soluciones.
- Dejar al final una línea editable para que Bryan consulte otra: `perfil_clusters("AE-03", "GMM", 3)`.
- No nombrar ni interpretar los clusters.

### 7.3 Celda nueva debajo de `b518f648`: evidencia numérica
Encabezado en comentario: `# Tablas de apoyo generadas por código; la interpretación es del estudiante`. Solo tablas y figuras:
1. Latente − Original por espacio y algoritmo: diferencias en las tres métricas.
2. Efecto de z: métricas seleccionadas con λ fijo. Efecto de λ: pares AE-01/02, 03/04, 05/06 y 07/08.
3. MSE de validación frente a Silhouette seleccionada, un punto por AE y algoritmo, con el ID anotado.
4. GMM vs. aglomerativo por espacio: k de cada uno, si coinciden y ARI entre ambas particiones.
5. k óptimo según cada criterio: Silhouette, Calinski–Harabasz, Davies–Bouldin, BIC, AIC y mayor salto de altura del dendrograma en k = 2…8. Para ese salto: `L[-(k-1), 2] - L[-k, 2]`.
6. **Sensibilidad al tamaño:** aplicar `seleccionar_k` solo a soluciones con `pct_min >= MIN_PCT` y mostrar junto a la selección principal. Si no queda ninguna, indicar "ninguna".
7. Perfil de las observaciones del cluster más pequeño en las soluciones marcadas: índice original y variables con |valor estandarizado| > 3.

Guardar como `evidencia_*.csv`.

---

## 8. Punto 6 — Declaración de IA (celda `54e7a931`)

Mantén el texto del enunciado y completa solo hechos:
- ¿Utilizó IA generativa? **Sí**
- Herramientas: Claude (Anthropic) — aplicación Claude y Claude Code.
- Secciones y propósito: análisis del enunciado, prueba piloto para elegir parámetros del AE (arquitectura, λ, épocas) y elaboración de instrucciones; borrador de 1.1; ficha del dataset; descripciones técnicas; código de los Puntos 1–3, tablas y figuras.
- Ejemplos o resumen de consultas: `[COMPLETAR POR EL ESTUDIANTE]`
- Verificación: `[COMPLETAR POR EL ESTUDIANTE]`
- Confirmación personal: conserva el texto del enunciado y añade `[CONFIRMAR POR EL ESTUDIANTE]`. No la confirmes en su nombre.
- Nombre y fecha: `Bryan Alexander Pilco Benavides — [FECHA]`

---

## 9. Calidad del código

- Las celdas deben funcionar en orden, de arriba abajo, y poder re-ejecutarse sin duplicar filas.
- Mismas observaciones y orden en los 9 espacios. Ninguna métrica se calcula sobre una proyección 2D/3D.
- `quality` no aparece después de la carga, salvo para excluirla.
- Figuras con título, ejes, leyenda legible y `plt.tight_layout()`. Títulos generales que no tapen los paneles.
- CSV en rutas relativas. La celda final lista los archivos generados y su tamaño.
- Referencias al final de la celda md del protocolo: Cortez et al. (2009); MMIA_C5, C6 y C7; documentación de scikit-learn (clustering y mixture) y Keras.

---

## 10. Revisión final (solo lectura, sin ejecutar)

- [ ] `UL_Lab_Int_2.ipynb` intacto y copia con el nombre de entrega.
- [ ] JSON válido, ids únicos, sin outputs. Ningún `# TODO` pendiente.
- [ ] 8 AE con z ∈ {2, 3, 4, 5} y λ ∈ {0,001; 0,01}; L1 en `activity_regularizer`; Z sale del encoder.
- [ ] 9 espacios × 2 algoritmos × 7 valores de k = 126 filas, con `assert`; resumen de 18.
- [ ] 9 dendrogramas, BIC/AIC en 9 espacios y soluciones visualizadas en 9 espacios × 2 algoritmos.
- [ ] Celdas `8bd1efb6`, `e4d29616`, `ea7d06ea` y `d3566b60` idénticas al original.
- [ ] Ninguna cifra de resultados escrita a mano ni conclusión impresa por el código.
- [ ] Variables definidas antes de usarse y nombres coherentes entre celdas.

Al terminar, informa: celdas modificadas e insertadas, cualquier desviación de estas instrucciones y los pendientes de Bryan.

---

## 11. Pendiente de Bryan

- [ ] Revisar el borrador de 1.1 y las descripciones técnicas; completar fecha y marcadores.
- [ ] En Colab: *Entorno de ejecución → Reiniciar sesión y ejecutar todo*. Descargar el notebook ejecutado.
- [ ] Revisar advertencias: unidades inactivas, EM sin convergencia, componentes casi singulares y clusters < 5 %.
- [ ] Escribir **sin IA** el Punto 4 (5 pts), con al menos tres argumentos de triangulación, y el Punto 5 (2 pts), con 3 a 5 conclusiones.
- [ ] Completar el Punto 6 y entregar en D2L como `S2_Lab_Int_2_Pilco_Bryan.ipynb`.
