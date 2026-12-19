# Correcciones antes de volver a ejecutar en Colab — `S1_Lab_Int_1_Pilco_Bryan.ipynb`

**Contexto:** el notebook ya se ejecutó una vez en Colab (≈ 3 min, sin errores). La revisión encontró que la metodología es correcta (sin fuga de datos, ganador elegido solo con validación), pero hay **tres problemas de documentación/presentación** y algunos textos con cifras desactualizadas. Este archivo lista exactamente qué cambiar.

## Reglas para Claude Code
1. **NO EJECUTES NADA** (ni Python, ni celdas, ni `pip`). El estudiante volverá a ejecutar todo en Google Colab (*Entorno de ejecución → Reiniciar y ejecutar todo*).
2. Edita **solo** `S1_Lab_Int_1_Pilco_Bryan.ipynb` (no toques `UL_Lab_Int_1.ipynb`). Usa NotebookEdit o edición cuidadosa del JSON; el notebook debe quedar válido.
3. Modifica únicamente lo indicado aquí. No cambies la lógica de particiones, reductores, detectores, umbral ni selección del ganador.
4. Puedes vaciar las salidas de las celdas que edites; Colab las regenerará.
5. No redactes las secciones del estudiante (1.1, Punto 4, 5.2, Punto 6).

Los números de celda corresponden al notebook **ejecutado actual** (45 celdas).

---

## Corrección 1 — Ruido de advertencias de Colab en la tabla de configuraciones (OBLIGATORIA)

**Problema:** en la celda 15 (Isomap), `warnings.catch_warnings(record=True)` + `simplefilter("always")` captura un `DeprecationWarning: datetime.datetime.utcnow()` que proviene de `jupyter_client` (Colab), no de Isomap. Por eso la columna *Observaciones* de ISO-1…ISO-4 en `tabla_configuraciones.csv` muestra ese aviso y parece que Isomap tuvo problemas. La rúbrica exige reportar advertencias **reales** de conectividad/convergencia.

**Cambio en la celda 15** — filtrar los avisos registrados para quedarse solo con los emitidos por scikit-learn o SciPy:
```python
    # justo después del bloque "with warnings.catch_warnings(record=True) as avisos: ..."
    avisos = [a for a in avisos
              if any(p in str(a.filename) for p in ("sklearn", "scipy"))]
```
Colocar esta línea **antes** de construir `obs` y del bucle que imprime `[ADVERTENCIA]`. Si la lista queda vacía, `obs` debe ser `"Sin advertencias"` (ya lo hace el código actual).

**Cambio en la celda 19 (FastICA)** — aplicar el mismo filtro a los avisos registrados (si la celda usa `catch_warnings(record=True)`), para que el criterio sea idéntico en ambos métodos. La detección de `ConvergenceWarning` debe seguir funcionando (proviene de `sklearn`, así que pasa el filtro).

**Cambio en la celda 3 (Setup)** — silenciar el ruido de librerías del entorno en las salidas, añadiendo después de `warnings.simplefilter("default")`:
```python
# Silenciar avisos internos del entorno Colab que no provienen del experimento
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"jupyter_client.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"matplotlib.*")   # PyparsingDeprecationWarning
warnings.filterwarnings("ignore", message=r".*utcnow\(\) is deprecated.*")
```
No silenciar `ConvergenceWarning`, `UserWarning` ni `RuntimeWarning` de scikit-learn/SciPy.

**Resultado esperado tras reejecutar:** ISO-1…ISO-4 con *Observaciones = "Sin advertencias"* (con `n_neighbors=10` el grafo tiene 1 componente), salvo que scikit-learn emita un aviso real.

---

## Corrección 2 — Ficha del dataset con los valores finales (OBLIGATORIA)

**Problema:** la celda 8 conserva los valores de referencia (11 183 / 10 923 / 260) con la nota "confirmar". La ejecución mostró que se eliminaron **3 334 filas duplicadas exactas** (solo 6 eran anomalías) y existe **1 vector X duplicado con etiquetas en conflicto**.

**Cambio en la celda 8** — reemplazar estas filas de la tabla:

| Campo | Nuevo contenido |
|---|---|
| N.º total de observaciones y características | Versión de referencia: 11 183 × 6. Conjunto de trabajo tras eliminar duplicados exactos: **7 849 × 6**. |
| N.º y porcentaje de normales (0) | Referencia: 10 923 (97,68 %). Trabajo: **7 595 (96,76 %)**. |
| N.º y porcentaje de anomalías (1) | Referencia: 260 (2,32 %). Trabajo: **254 (3,24 %)**. |
| Adaptación, tratamiento de faltantes y exclusiones | Sin valores faltantes. Se eliminaron **3 334 filas duplicadas exactas (X + y)** antes de particionar (`DROP_DUPLICATES=True`) para evitar que una misma observación aparezca en ajuste y en test; de ellas, 3 328 eran normales y 6 anomalías, por lo que la prevalencia experimental sube de 2,32 % a 3,24 % (sigue cumpliendo ≤ 10 %). Se detectó 1 vector X repetido con etiquetas en conflicto (se conservan ambas filas por tener distinta etiqueta). No se excluyen variables. |

Eliminar la frase final *"Los valores finales se confirman en la salida de la celda de carga"* y sustituirla por: *"Cifras verificadas con la salida de la celda de carga (sección 1.3)."*

> Nota para Claude Code: verifica en el código de la celda 9 cómo se trató el vector con etiquetas en conflicto; si el código lo elimina, ajusta la frase en consecuencia (no inventes el tratamiento).

---

## Corrección 3 — Documentar la prevalencia usada en el umbral (OBLIGATORIA, solo texto)

**Problema:** `CONTAMINATION_REF = 0.0232` (prevalencia de ADBench **antes** de quitar duplicados), mientras el conjunto de trabajo tiene **3,24 %**. No es fuga de datos y **no afecta al AP** (que usa scores continuos), pero el umbral marca menos alertas que anomalías reales, lo que reduce Recall/F1. Debe quedar declarado.

**Decisión: mantener `CONTAMINATION_REF = 0.0232`** (no cambiar el código), porque es una tasa externa documentada que no depende de las etiquetas de las particiones, y cambiarla ahora sería ajustar el umbral después de ver resultados.

**Cambios:**
- **Celda 3:** ampliar el comentario de la constante:
  ```python
  CONTAMINATION_REF = 0.0232   # prevalencia documentada en ADBench (Han et al., 2022) para la versión completa.
                               # Tras eliminar duplicados la prevalencia de trabajo es ~3,24 %; se mantiene 2,32 %
                               # como tasa externa fijada a priori (no se usa la prevalencia de val/test).
  ```
- **Celda 24 (notas del detector), viñeta "Umbral":** añadir una frase: *"La tasa de referencia (2,32 %) es menor que la prevalencia del conjunto de trabajo tras deduplicar (3,24 %); por diseño, el umbral es conservador y prioriza Precision sobre Recall. AP no depende del umbral."*

---

## Corrección 4 — Cifras y comentarios desactualizados (RECOMENDADA)

| Celda | Texto actual | Cambiar por |
|---|---|---|
| 11 | `print(... "(esperado ≈ 42)" ... "(esperado ≈ 52)")` | Quitar los "esperado ≈ …" fijos; imprimir solo los conteos reales de anomalías en validación y test. |
| 15 | Comentario: *"Con ~7 000 puntos esto tarda del orden de minutos por configuración"* | *"Con ~5 000 puntos de ajuste (tras deduplicar) tarda ~10 s por configuración en Colab; ISOMAP_FIT_MAX = None → se usa todo el ajuste, sin submuestreo."* |
| 38 | *"El test tiene ≈ 52 anomalías"* | *"El test tiene 51 anomalías"* (o, mejor, una frase sin cifra fija: "El test tiene pocas anomalías (ver tabla de particiones)…"). |
| 14 (borrador Isomap) | Si menciona "~7 000 puntos" | Actualizar a "~5 000 puntos de ajuste". |

Buscar también en todo el notebook (markdown y comentarios) otras menciones a "11 183", "260", "2,32 %", "≈ 42", "≈ 52" o "7 000" que se refieran al **conjunto de trabajo** y corregirlas; las que se refieren a la **versión de referencia** de ADBench se mantienen.

---

## Corrección 5 — Declaración de IA (RECOMENDADA)

En la celda 41, viñeta *"Propósito y secciones/celdas"*, añadir al final: *"…y revisión del notebook ejecutado y correcciones de documentación (filtro de advertencias, ficha del dataset)."* El resto sigue siendo `[COMPLETAR POR EL ESTUDIANTE]`.

---

## Qué NO cambiar
- Semilla, particiones, `StandardScaler`, `K_VALUES`, `ISOMAP_NEIGHBORS_GRID`, `N_NEIGHBORS`, hiperparámetros de FastICA, Isolation Forest y LOF.
- Regla de umbral y criterio de selección del ganador (AP → Recall → menor k).
- `ISOMAP_FIT_MAX = None` (Isomap ya usa todo el ajuste y corre rápido).

---

## Después de reejecutar en Colab — verificar (tarea del estudiante)
- [ ] Celda 15: tabla de conectividad igual (n_neighbors = 10) y **sin** `[ADVERTENCIA] DeprecationWarning`.
- [ ] Tabla de configuraciones: ISO-1…ISO-4 con "Sin advertencias".
- [ ] Los resultados numéricos deben ser **idénticos** a la ejecución anterior (misma semilla): ganador ISO-2 + Isolation Forest, AP val = 0,2217, AP test = 0,2222. Si cambian, avisar antes de redactar la discusión.
- [ ] Copiar las tablas Markdown impresas a las celdas 21 (configuraciones), 27 (resultados) y 36 (validación vs test).
- [ ] Redactar 1.1, reescribir borradores 2.1 / 2.2 / notas del detector, Punto 4, 5.2 (sin IA) y completar Punto 6.
- [ ] Descargar el `.ipynb` ejecutado desde Colab y subirlo a D2L como `S1_Lab_Int_1_Pilco_Bryan.ipynb`.
