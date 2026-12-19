# Instrucciones para Claude Code — Laboratorio Integrador #1 (Aprendizaje no supervisado)

**Estudiante:** Bryan Alexander Pilco Benavides
**Notebook base:** `../UL_Lab_Int_1.ipynb`
**Dataset elegido:** Mammography (ADBench / ODDS / OpenML) — 11 183 observaciones, 6 características, 260 anomalías (2,32 %)

---

## 0. REGLAS ESTRICTAS (leer antes de hacer cualquier cosa)

1. **NO EJECUTES NADA.** El notebook se ejecutará manualmente en **Google Colab**.
   - No ejecutes Python, Jupyter, `nbconvert`, `papermill`, `pip install`, ni ninguna celda.
   - No descargues el dataset ni intentes verificar resultados corriendo código.
   - Tu trabajo es **solo escribir/editar** el contenido de las celdas del notebook.
2. **No modifiques el archivo original.** Crea una copia en la carpeta `TALLERES` con el nombre de entrega:
   `S1_Lab_Int_1_Pilco_Bryan.ipynb` y trabaja sobre ella.
3. **Conserva todas las celdas del enunciado** (markdown del profesor, rúbrica, lista de verificación). Solo rellena las celdas `# TODO` y las celdas de "Respuesta del estudiante". Puedes **insertar celdas nuevas** debajo de las existentes cuando haga falta (por ejemplo, una celda markdown con el borrador técnico, o celdas de código adicionales), pero no borres ni reordenes las del enunciado.
4. Deja las celdas de código **sin outputs** (`outputs: []`, `execution_count: null`). El JSON del notebook debe quedar válido (nbformat 4).
5. Edita el notebook con la herramienta de edición de notebooks (NotebookEdit) o editando el JSON con cuidado. No uses scripts que ejecuten el código del laboratorio.
6. Todo el código debe ser **compatible con Google Colab** (Python 3.10+, scikit-learn ≥ 1.2, numpy, pandas, matplotlib, scipy). No dependas de rutas locales de Windows.
7. Escribe comentarios, textos y etiquetas de gráficos **en español**.
8. **Secciones de autoría del estudiante (NO redactar):** 1.1 (planteamiento), Punto 4 (discusión y triangulación), 5.2 (conclusiones, uso de IA prohibido) y Punto 6 (declaración). En esas celdas deja solo una **plantilla con preguntas guía y marcadores** `[COMPLETAR POR EL ESTUDIANTE]`, sin redactar respuestas. El código sí debe generar todas las tablas, cifras y figuras que el estudiante necesitará para escribirlas.

---

## 1. Mapa de celdas del notebook (índices del notebook original)

| Celda | Tipo | Qué hacer |
|---:|---|---|
| 0 | md | Completar solo el campo `**Dataset:**` → `Mammography (ADBench, Han et al., 2022; origen: Woods et al., 1993, vía ODDS/OpenML)` |
| 3 | code | Setup: ampliar imports, semillas, versiones, constantes globales (ver §2) |
| 5 | md | Plantilla 1.1 para el estudiante (ver §3.1) |
| 8 | md | Completar la **Ficha del dataset** con datos verificables (ver §3.2) |
| 9 | code | Carga, calidad, distribución de clases, visualizaciones (ver §3.3) |
| 11 | code | Particiones, preprocesamiento sin fuga, tabla de distribución (ver §3.4) |
| 13 | md | Añadir debajo un borrador técnico de hiperparámetros Isomap (ver §4.1) |
| 14 | code | Ajuste de las 4 configuraciones Isomap (ver §4.1) |
| 15 | code | Grid 2×2 Isomap (ver §4.1) |
| 16 | md | Añadir debajo un borrador técnico de FastICA (ver §4.2) |
| 17 | code | Ajuste de las 4 configuraciones FastICA (ver §4.2) |
| 18 | code | Grid 2×2 ICA (ver §4.2) |
| 19 | md | Dejar la tabla; insertar debajo una celda de código que la **genere automáticamente** (ver §4.3) |
| 21 | md | Notas técnicas + fuentes del detector para que el estudiante las reescriba (ver §5.1) |
| 22 | code | Detector en los 9 espacios (ver §5.2) |
| 23 | code | Tabla de métricas + curvas PR (ver §5.3) |
| 26 | md | Plantilla del Punto 4 + celda(s) de código de evidencia para triangulación (ver §6) |
| 28 | code | Evaluación en test del ganador (ver §7) |
| 29 | md | Dejar la tabla; insertar debajo código que la genere automáticamente |
| 31 | md | Plantilla vacía para conclusiones (ver §8) |
| 32 | md | Plantilla de declaración de IA prellenada parcialmente (ver §9) |

---

## 2. Setup (celda 3)

- Mantener los imports existentes y añadir: `warnings`, `time`, `io`, `urllib.request`, `scipy.stats` (`skew`, `kurtosis`), `scipy.sparse.csgraph.connected_components`, `sklearn.neighbors.kneighbors_graph`, `sklearn.manifold.trustworthiness`, `sklearn.exceptions.ConvergenceWarning`, `sklearn.datasets.fetch_openml`, `seaborn` (opcional, ya viene en Colab).
- `SEED = 42`; fijar `np.random.seed(SEED)`.
- Imprimir versiones de Python, numpy, pandas, scipy, scikit-learn, matplotlib.
- Definir constantes globales al inicio (para que el estudiante las cambie en un solo lugar):
  ```python
  K_VALUES = [2, 3, 4, 5]          # d = 6 → 2 ≤ k < 6
  TEST_SIZE = 0.20                  # desarrollo:test = 80:20
  VAL_SIZE = 0.20                   # ajuste:validación = 80:20 dentro de desarrollo
  CONTAMINATION_REF = 0.0232        # prevalencia documentada en ADBench (Han et al., 2022), NO la de test
  DROP_DUPLICATES = True            # ver §3.3
  ISOMAP_NEIGHBORS_GRID = [5, 8, 10, 12, 15, 20]
  ```
- Configuración de matplotlib (tamaño de figura, `plt.rcParams`), y `warnings.simplefilter("default")`.

---

## 3. Punto 1 — Problema y datos

### 3.1 Celda 5 (planteamiento) — plantilla, NO redactar
Dejar la plantilla con estas preguntas guía y el marcador `[COMPLETAR POR EL ESTUDIANTE]` en cada una:
- Contexto del problema (cribado de mamografías, microcalcificaciones).
- Unidad de análisis (región/candidato detectado en la mamografía, descrito por 6 atributos).
- Qué es normal (0) y qué es anomalía (1).
- Por qué interesa detectar anomalías; consecuencias de FP y FN.
- Pregunta experimental (la del enunciado, en palabras propias).

### 3.2 Celda 8 — Ficha del dataset (rellenar con datos verificables)
| Campo | Contenido sugerido |
|---|---|
| Nombre / fuente / enlace | Mammography. Origen: Woods et al. (1993). Versión de referencia: ADBench (Han et al., NeurIPS 2022), archivo `23_mammography.npz`, repositorio https://github.com/Minqi824/ADBench . También en ODDS (https://odds.cs.stonybrook.edu/mammography-dataset/) y OpenML. |
| Unidad de análisis y etiquetas | Cada fila es una región candidata de una mamografía descrita por 6 atributos numéricos continuos. 0 = no calcificación (normal), 1 = microcalcificación (anomalía). |
| N.º observaciones y características | 11 183 × 6 (confirmar con el código tras eliminar duplicados) |
| Normales (0) | 10 923 (97,68 %) — confirmar |
| Anomalías (1) | 260 (2,32 %) — confirmar |
| Adaptación / faltantes / exclusiones | Sin faltantes esperados; se reportan y eliminan duplicados exactos antes de particionar si `DROP_DUPLICATES=True`; no se excluyen variables. Indicar "ver salida de la celda 9" para los valores finales. |
| Licencia y limitaciones | Dataset público de uso académico distribuido por ODDS/ADBench/OpenML (verificar licencia en la página de OpenML). Limitaciones: los atributos no tienen nombres clínicos publicados (se nombran `f1`–`f6`); los datos ya vienen preprocesados; las "anomalías" corresponden a una clase real minoritaria, no a outliers sintéticos. |

Añadir una nota: "Los valores finales se confirman en la salida de la celda de carga."

### 3.3 Celda 9 — Carga y exploración
Implementar una función `cargar_mammography()` **robusta** con dos fuentes y validación:
1. **Fuente principal (ADBench):** descargar con `urllib.request` desde
   `https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/23_mammography.npz`
   y leer con `np.load(io.BytesIO(...), allow_pickle=True)` → claves `X`, `y`.
2. **Respaldo (OpenML):** `fetch_openml(name="mammography", version=1, as_frame=True, parser="auto")`; convertir la etiqueta a `{0,1}` (la clase minoritaria, `'1'` en OpenML, → 1; `'-1'` → 0). Verificar que la clase 1 sea la minoritaria.
3. **Respaldo manual:** si ambas fallan, permitir subir el `.npz` con `google.colab.files.upload()` (envuelto en `try/except ImportError`).
- Imprimir qué fuente se usó, `X.shape`, conteos por clase y `assert` de que `y` ∈ {0,1}.
- Construir `df` con columnas `f1`…`f6` y `y`.

Exploración (todo debe imprimir/mostrar resultados):
- `df.describe().T` y estadísticas **por clase** (media, desviación, mediana).
- Valores faltantes por columna.
- **Duplicados:** número de filas duplicadas exactas (X+y) y de X duplicadas con etiquetas en conflicto. Si `DROP_DUPLICATES`, eliminarlos **antes** de particionar (evita que la misma observación quede en ajuste y test) y reportar conteos antes/después y la nueva prevalencia. Comprobar que siga ≤ 10 % de anomalías.
- Escalas: rango, asimetría (`skew`) y curtosis por variable y por clase (estas cifras se usan en la triangulación).
- Distribución de etiquetas: tabla con conteos y porcentajes + gráfico de barras (escala log opcional).
- Visualizaciones: (a) boxplots o violines de cada variable por clase (grid 2×3), (b) matriz de correlación (heatmap), (c) scatter matrix / pairplot sobre una **muestra estratificada** (todas las anomalías + ~1500 normales) para no saturar.
- Indicar en un `print` que no se excluye ninguna característica (todas numéricas, sin identificadores).

### 3.4 Celda 11 — Particiones y preprocesamiento
- `train_test_split` estratificado: desarrollo/test = 80:20 (`random_state=SEED`); luego desarrollo → ajuste/validación = 80:20 estratificado.
- Variables: `X_fit, y_fit, X_val, y_val, X_test, y_test` y sus **índices originales** (`idx_fit`, `idx_val`, `idx_test`). Guardar los índices en `particiones_indices.csv` (columna `particion`) para reproducibilidad.
- `StandardScaler` ajustado **solo** con `X_fit`; transformar val y test → `Xs_fit, Xs_val, Xs_test`. Conservar el objeto `scaler`.
- Tabla de distribución por partición (DataFrame): n, n normales, n anomalías, % anomalías, n.º características. Verificar con `assert` que val y test tienen anomalías (esperado ≈ 42 en val y ≈ 52 en test).
- Imprimir una nota explícita: las etiquetas se usan solo para estratificar y evaluar; reductores y detectores se ajustan sin `y`.
- Comentar que `y_test` no se usa hasta el Punto 5.

---

## 4. Punto 2 — Reducción de dimensionalidad

Usar `K_VALUES = [2, 3, 4, 5]` para **ambos métodos** (comparación directa por pares ISO-i vs ICA-i).
Guardar todo en diccionarios:
```python
espacios = {"Original": {"metodo": "Original", "k": 6, "Z_fit": Xs_fit, "Z_val": Xs_val, "Z_test": Xs_test, "modelo": None, "params": "StandardScaler", "obs": ""}}
```
y añadir `ISO-1…ISO-4`, `ICA-1…ICA-4` con la misma estructura (incluyendo `Z_test` transformado con el **mismo** objeto ajustado; el test solo se usará en el Punto 5).

### 4.1 Isomap (celdas 13–15)
**Celda markdown nueva debajo de la 13:** borrador técnico, marcado como *"Borrador técnico — revisar y reescribir con sus palabras"*, que explique: `n_components = k`, `n_neighbors`, `metric="minkowski", p=2`, `path_method="auto"`, `neighbors_algorithm="auto"`, `eigen_solver="auto"`; relación entre `n_neighbors` y estructura local/geodésica (pocos vecinos → grafo desconectado y "atajos" evitados; muchos vecinos → se aproxima a MDS/PCA y se pierden geodésicas); cómo se controló la conectividad (§ abajo). Citar MMIA_C2 pp. 6–10 y Tenenbaum et al. (2000), *Science* 290(5500).

**Celda 14 (código):**
1. **Selección de `n_neighbors` con control de conectividad (sin etiquetas):** para cada valor de `ISOMAP_NEIGHBORS_GRID` construir `kneighbors_graph(Xs_fit, n_neighbors, mode="connectivity", include_self=False)`, simetrizar, contar componentes con `connected_components`. Mostrar una tabla (`n_neighbors`, n.º componentes, tamaño de la componente mayor). Elegir `N_NEIGHBORS` = el menor valor con 1 sola componente y ≥ 10 (dejarlo como variable editable). Imprimir la decisión.
2. Ajustar 4 Isomap: `Isomap(n_components=k, n_neighbors=N_NEIGHBORS)` con `fit` sobre `Xs_fit` y `transform` sobre `Xs_val` y `Xs_test`. **Nunca** `fit` sobre val/test.
3. Capturar advertencias con `warnings.catch_warnings(record=True)` y guardarlas en `obs` (conectividad, etc.). No ocultarlas: imprimirlas.
4. Registrar por configuración: k, n_neighbors, tiempo de ajuste, `reconstruction_error()`, forma de Z_fit/Z_val, y `trustworthiness(Xs_val_muestra, Z_val_muestra, n_neighbors=10)` sobre una muestra de validación (p. ej. 1000 filas, `random_state=SEED`) como medida de preservación local (servirá para la discusión).
5. Comentario en el código: Isomap con ~7 000 puntos calcula distancias geodésicas entre todos los pares (memoria ~O(n²)); en Colab tarda del orden de minutos por configuración. Incluir una variable opcional `ISOMAP_FIT_MAX = None` que, si se fija (p. ej. 5000), use un submuestreo estratificado reproducible de `Xs_fit` solo para ajustar Isomap, documentándolo. Por defecto `None` (usar todo).

**Celda 15 (grid 2×2):** `fig, axes = plt.subplots(2, 2, figsize=(12, 10))`; un panel por ISO-i usando **validación** (o ajuste, indicarlo en el título); ejes "Isomap comp. 1" y "Isomap comp. 2"; normales en gris claro, pequeños y con alpha bajo, dibujados primero; anomalías en rojo, más grandes, encima. Título con ID, k y n_neighbors. Nota en el título general: "Para k > 2 se muestran las 2 primeras componentes solo para visualización; la detección usa las k dimensiones."

### 4.2 FastICA (celdas 16–18)
**Celda markdown nueva debajo de la 16:** borrador técnico (marcado *"revisar y reescribir"*) con: `n_components=k`, `whiten="unit-variance"`, `algorithm="parallel"`, `fun="logcosh"`, `max_iter=2000`, `tol=1e-4`, `random_state=SEED`; centrado + blanqueamiento + maximización de no gaussianidad (negentropía) según MMIA_C3 pp. 6–9, 11–12, 14–15; Hyvärinen & Oja (2000), *Neural Networks* 13(4–5). Con k < d, el blanqueamiento proyecta primero a las k direcciones de mayor varianza (vía PCA), y por eso cada k es un espacio distinto. Por qué la independencia o las colas pesadas podrían separar anomalías: componentes con curtosis alta suelen concentrar los casos extremos.

**Celda 17 (código):**
1. Ajustar 4 FastICA con `fit` en `Xs_fit`, `transform` en val y test.
2. Capturar `ConvergenceWarning`; registrar `n_iter_` y si convergió (`n_iter_ < max_iter`). Si no converge, reintentar con `max_iter=5000` y `tol=1e-3`, documentando el cambio en `obs` (no ocultarlo).
3. Calcular la **curtosis en exceso** de cada componente en Z_fit y guardarla (para la discusión); también la curtosis media por clase en validación.
4. Guardar en `espacios`.

**Celda 18 (grid 2×2):** igual que Isomap; para k > 2 mostrar las **dos componentes con mayor |curtosis|** (calculada en ajuste, sin etiquetas) e indicar en los ejes qué componentes son (p. ej. "IC 3 (kurt=…)"). Indicar que el orden/signo de las componentes ICA es arbitrario.

### 4.3 Tabla de configuraciones (debajo de la celda 19)
Insertar una celda de código que construya un DataFrame `tabla_config` con: ID, Método, k, hiperparámetros, tiempo de ajuste, métrica de calidad (Isomap: reconstruction_error + trustworthiness; ICA: n_iter_ + convergió + curtosis máx.) y observaciones/advertencias. Mostrarlo con `display()` y guardarlo en `tabla_configuraciones.csv`. También imprimir una versión en Markdown (`tabla_config.to_markdown(index=False)`) para que el estudiante pueda copiarla en la celda 19.

---

## 5. Punto 3 — Detección de anomalías

### 5.1 Celda 21 — Notas del detector (para que el estudiante reescriba)
Escribir una celda con título *"Notas técnicas de apoyo — reescribir con sus propias palabras"* que contenga, en viñetas breves:
- **Detector principal: Isolation Forest** (Liu, Ting & Zhou, 2008, *ICDM*; 2012, *ACM TKDD*). Por qué encaja: pocas dimensiones, sin supuesto de distribución, insensible a escala, coste lineal, maneja bien un 2 % de anomalías, y fue la combinación vista en MMIA_C4 pp. 11–14 (Isomap + Isolation Forest).
- Principio: árboles con cortes aleatorios; las anomalías se aíslan con menos cortes → menor longitud media de camino.
- Score: `score = -score_samples(X)` (mayor = más anómalo). Explicar la relación con `decision_function` y que el `predict` de scikit-learn devuelve +1/−1.
- Hiperparámetros: `n_estimators=300`, `max_samples=256` (subsampling del artículo original), `max_features=1.0`, `contamination="auto"`, `random_state=SEED`.
- **Detector secundario opcional: LOF** (`novelty=True`, `n_neighbors=20`; Breunig et al., 2000, *SIGMOD*). Si se activa, se evalúa en los 9 espacios con el mismo protocolo.
- Referencias completas al final de la celda + enlace a la documentación de scikit-learn sobre detección de outliers.

### 5.2 Celda 22 — Implementación
- Bandera `USAR_LOF = True` (segundo detector opcional en los 9 espacios).
- Función `ajustar_detector(nombre, Z_fit)` que devuelve el modelo ajustado **sin etiquetas** con `Z_fit`.
- Función `scores_anomalia(modelo, Z)` → `-modelo.score_samples(Z)` (verificar orientación con un `assert`/comentario: comprobar que la media del score es mayor en las predicciones −1 que en las +1).
- **Regla de umbral única y consistente para todos los espacios (definida antes de ver resultados):**
  `umbral = np.quantile(scores_fit, 1 - CONTAMINATION_REF)`, calculado sobre los scores del **conjunto de ajuste** (sin etiquetas), con la contaminación tomada de la prevalencia documentada en ADBench. Predicción: `1 si score_val > umbral, 0 si no`. Se guarda el umbral por espacio para aplicarlo idéntico en test.
  - Para LOF con `novelty=True` **no** se deben calcular scores sobre los datos de ajuste con `score_samples`. Usar `-modelo.negative_outlier_factor_` (los scores LOF de entrenamiento que scikit-learn calcula internamente) para el cuantil de ajuste. Comentarlo en el código.
  - Como referencia adicional (no usada para la selección), calcular también el umbral nativo de scikit-learn (`predict`) y reportar su F1 en una columna aparte.
- Bucle sobre los 9 espacios (y detectores): guardar modelo, `scores_fit`, `scores_val`, umbral, `y_pred_val`, tiempo.

### 5.3 Celda 23 — Métricas y curvas PR
- Para cada espacio y detector: Precision, Recall, F1 (clase 1, `zero_division=0`), AP (`average_precision_score(y_val, scores_val)`), TP, FP, FN, TN (`confusion_matrix(..., labels=[0,1]).ravel()`), y accuracy opcional.
- **Tabla única** `resultados_val` con columnas exactamente: `Espacio, Método, k, Detector/parámetros, Umbral, Precision, Recall, F1, AP, TP, FP, FN, TN` (+ `F1_umbral_nativo`). Redondear a 4 decimales, mostrar con `display()`, guardar `resultados_validacion.csv` e imprimir `to_markdown()`.
- **Curvas PR para las 9 combinaciones (por detector):** grid 3×3 (`precision_recall_curve` con scores continuos, nunca con predicciones binarias). Cada panel lleva AP en el título, una línea base horizontal = prevalencia de validación (`y_val.mean()`) y un marcador en el punto de operación del umbral elegido. Además, una figura superpuesta con las 9 curvas (Original en negro y grueso, Isomap en azules y ICA en naranjas/rojos).
- Gráfico de AP y F1 vs k para Isomap e ICA, con una línea horizontal del Original (sirve para la pregunta 3 de la discusión).
- Matrices de confusión en un grid 3×3 (heatmaps pequeños).

---

## 6. Punto 4 — Discusión (celda 26): plantilla + evidencia por código

### 6.1 Celda(s) de código nuevas ANTES de la celda 26: "Evidencia para la triangulación"
Generar, sin redactar interpretaciones:
1. **Criterio de selección definido a priori** (escribirlo como comentario y `print` antes de comparar): maximizar AP en validación; si la diferencia de AP con el mejor es < 0.005 se considera empate → mayor Recall → menor k. Implementarlo y mostrar el **ganador** (espacio + detector), su fila de métricas y la diferencia absoluta respecto al Original (ΔAP, ΔPrecision, ΔRecall, ΔF1).
2. Tabla de **pares de igual dimensión** ISO-i vs ICA-i (k = 2, 3, 4, 5): AP, F1, Recall de cada uno y su diferencia.
3. Estadísticas de datos útiles para argumentar: asimetría/curtosis por variable y clase (de la §3.3); curtosis por componente ICA y diferencia de medias entre clases en cada componente; trustworthiness y reconstruction_error de Isomap por k; **separación de clases por espacio** (p. ej. distancia media al k-ésimo vecino más cercano en el ajuste, para normales vs. anomalías de validación, como proxy de densidad local).
4. Histogramas/KDE de los **scores de anomalía** en validación por clase para el Original y el ganador (muestran solapamiento → explica Precision/Recall).
5. Distribución de FP/FN del ganador: cuántos FP hay por cada TP en el punto de operación (relevante para el costo de falsas alarmas).

### 6.2 Celda 26 (markdown): plantilla para el estudiante — NO redactar
Dejar encabezados con preguntas guía y `[COMPLETAR POR EL ESTUDIANTE]`:
- Criterio primario de selección (ya fijado en el código; explicar con palabras propias por qué).
- P1 Original vs. reducidos · P2 Isomap vs. ICA (≥ 2 pares de igual k) · P3 Sensibilidad a k + un caso contraintuitivo o limitación · P4 Lectura de las curvas PR y costo de errores · P5 Ganador y efecto absoluto vs. Original.
- La tabla de triangulación vacía (3 filas mínimo) con columnas: Evidencia de datos | Explicación desde el modelo | Evidencia métrica | Interpretación.
- Recordatorio: distinguir lo demostrado de las hipótesis explicativas.

---

## 7. Punto 5.1 — Evaluación en test (celdas 28–29)

**Celda 28:**
- Recuperar el ganador (espacio + detector) seleccionado **solo con validación**.
- Usar `Xs_test` (escalado con el `scaler` ajustado en ajuste) → `transform` con el reductor ya ajustado (si aplica; nada de `fit`) → scores con el detector ya ajustado → **mismo umbral** guardado en validación.
- Métricas: Precision, Recall, F1, AP, matriz de confusión (heatmap) y curva PR con la línea base = prevalencia de test (la prevalencia solo se usa como referencia gráfica, nunca para calibrar).
- Superponer en una figura las curvas PR de validación y test del ganador.
- Opcional informativo (marcado claramente como **no usado para selección**): métricas en test del espacio Original con el mismo detector, como contexto.

**Debajo de la celda 29:** celda de código que genere la tabla `Métrica | Validación | Test | Diferencia (test − validación)` para Precision, Recall, F1 y AP, la muestre, la guarde en `comparacion_val_test.csv` e imprima `to_markdown()` para copiarla en la celda 29.

Añadir al final de esta sección una pequeña celda markdown con viñetas de **qué observar** (tamaño pequeño de test ≈ 52 anomalías → varianza alta de Precision/Recall; posibles diferencias de distribución), sin conclusiones redactadas.

---

## 8. Punto 5.2 — Conclusiones (celda 31)
**Uso de IA prohibido en esta sección.** Dejar únicamente:
```
**Conclusiones propias:**

1. [COMPLETAR POR EL ESTUDIANTE — sin IA generativa]
2. [COMPLETAR POR EL ESTUDIANTE — sin IA generativa]
3. [COMPLETAR POR EL ESTUDIANTE — sin IA generativa]
```
No añadas sugerencias de contenido, ejemplos ni frases modelo.

---

## 9. Punto 6 — Declaración de IA (celda 32)
Mantener la lista del enunciado y prellenar solo los hechos verificables, dejando el resto para el estudiante:
- ¿Utilizó IA generativa? **Sí**
- Herramienta(s): Claude (Anthropic) — Claude Code / Claude app.
- Propósito y celdas: análisis del enunciado, elaboración de estas instrucciones, generación del código de las celdas 3, 9, 11, 14, 15, 17, 18, 22, 23, 28 y de las celdas de tablas/evidencia; borradores técnicos de hiperparámetros (2.1, 2.2) y notas del detector, posteriormente reescritos por el estudiante.
- Resumen de consultas, verificación, partes autónomas y confirmación personal: `[COMPLETAR POR EL ESTUDIANTE]`.
- `**Nombre y fecha:** Bryan Alexander Pilco Benavides — [fecha]`

---

## 10. Requisitos de calidad del código

- Una sola fuente de verdad: todas las particiones, objetos ajustados y resultados en variables/diccionarios reutilizados (no recalcular de forma distinta en otra celda).
- **Sin fuga de datos:** ningún `fit`/`fit_transform` sobre validación o test; las etiquetas nunca entran a scaler, reductores ni detectores.
- El test no se toca antes de la celda 28 (salvo `transform` guardado en el diccionario, sin evaluar).
- `random_state=SEED` en todo lo aleatorio (splits, Isomap no lo requiere, FastICA, IsolationForest, muestreos).
- Cada celda debe poder ejecutarse en orden de arriba a abajo en Colab sin intervención (excepto el respaldo de subida manual del dataset).
- Figuras con título, ejes etiquetados, leyenda (Normal / Anomalía) y `plt.tight_layout()`.
- Imprimir mensajes breves de progreso y tiempos (Isomap puede tardar).
- Guardar CSV de resultados en el directorio de trabajo de Colab (`/content/`), con rutas relativas.
- Al final del notebook, añadir una celda de código corta que liste los archivos generados.

---

## 11. Checklist final para Claude Code (antes de terminar)

- [ ] Se creó `S1_Lab_Int_1_Pilco_Bryan.ipynb`; el original quedó intacto.
- [ ] No se ejecutó ninguna celda ni comando; outputs vacíos; JSON válido.
- [ ] Todas las celdas `# TODO` tienen código completo.
- [ ] Isomap: 4 espacios (k = 2, 3, 4, 5), control de conectividad, advertencias registradas, grid 2×2.
- [ ] ICA: 4 espacios (k = 2, 3, 4, 5), control de convergencia, grid 2×2.
- [ ] Detector en los 9 espacios con el mismo umbral-regla; tabla única; 9 curvas PR con AP y línea base.
- [ ] Selección del ganador por criterio a priori usando solo validación.
- [ ] Evaluación en test con objetos y umbral ya ajustados; tabla val vs test.
- [ ] Secciones 1.1, Punto 4, 5.2 y Punto 6 con plantillas y marcadores `[COMPLETAR POR EL ESTUDIANTE]`, sin respuestas redactadas.
- [ ] Al terminar, informar al estudiante qué celdas quedaron pendientes de su autoría y que debe ejecutar todo en Colab con *Entorno de ejecución → Ejecutar todas*.

---

## Referencias para citar en el notebook
- Han, S., Hu, X., Huang, H., Jiang, M., & Zhao, Y. (2022). ADBench: Anomaly Detection Benchmark. *NeurIPS 2022 Datasets and Benchmarks*.
- Woods, K. S., et al. (1993). Comparative evaluation of pattern recognition techniques for detection of microcalcifications in mammography. *IJPRAI*, 7(6).
- Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear dimensionality reduction. *Science*, 290(5500), 2319–2323.
- Hyvärinen, A., & Oja, E. (2000). Independent component analysis: algorithms and applications. *Neural Networks*, 13(4–5), 411–430.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *ICDM 2008*. / (2012) Isolation-based anomaly detection. *ACM TKDD*, 6(1).
- Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. *SIGMOD 2000*.
- Material de clase: MMIA_C2 (pp. 6–10), MMIA_C3 (pp. 6–9, 11–12, 14–15), MMIA_C4 (pp. 8–14).
- scikit-learn: https://scikit-learn.org/stable/modules/outlier_detection.html
