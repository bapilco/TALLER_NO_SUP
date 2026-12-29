# Correcciones para Claude Code — `S2_Lab_Int_2_Pilco_Bryan.ipynb`

**Estado revisado:** el notebook (45 celdas) se ejecutó en Colab de principio a fin, sin errores, con contadores 1–18. Los datos, las 126 evaluaciones, la regla de k y las tablas son correctos. Las correcciones buscan que el resultado sea reproducible y que las tablas no induzcan a errores de lectura.

## Reglas
1. **No ejecutes nada.** Bryan volverá a ejecutar en Colab.
2. Edita solo `S2_Lab_Int_2_Pilco_Bryan.ipynb`, por **id de celda**. No toques `UL_Lab_Int_2.ipynb`.
3. **No cambies** semilla, partición, escalado, arquitectura, λ, épocas, Ward, covarianza full, parámetros de EM, regla de k, `EPS_SIL` ni `MIN_PCT`. Cambiarlos tras ver los resultados invalidaría el protocolo.
4. **No edites** `8bd1efb6`, `e4d29616`, `ea7d06ea` ni `d3566b60` (Puntos 4 y 5, sin IA). Tampoco reescribas el texto de 1.1 (`e0461a71`).
5. El código no debe imprimir interpretaciones. No escribas a mano resultados de los AE ni del clustering: cambiarán al reejecutar.
6. Vacía las salidas de **todas** las celdas de código (`outputs: []`, `execution_count: null`), para no mezclar resultados de dos ejecuciones.

| # | Celda | Corrección | Prioridad |
|---:|---|---|---|
| 1 | `2fee907b` + metadatos | Ejecutar en CPU con operaciones deterministas | Obligatoria |
| 2 | `efb6e48d`, `e246ee6c` | Señalar BIC/AIC afectados por componentes casi singulares | Obligatoria |
| 3 | `b518f648` | Añadir perfiles de soluciones con clusters ≥ 5 % | Obligatoria |
| 4 | `35ba7aff` | Texto cortado en la tabla 7 y resumen por variable | Obligatoria |
| 5 | `0ef4b177` | Completar la ficha con los conteos reales | Obligatoria |
| 6 | `c3b7d1ef`, `7cbd2ed7` | Indicar dónde están las tablas generadas por código | Recomendada |
| 7 | `c5e3320c`, `e05b9f05` | Etiqueta z3 cortada y leyenda sobre el dendrograma | Recomendada |
| 8 | `54e7a931` | Actualizar la declaración de IA | Obligatoria |

---

## 1. Reproducibilidad: CPU y determinismo

**Problema:** la celda de setup dice que se debe usar CPU, pero el notebook se ejecutó con GPU T4 (está en sus metadatos). Los espacios latentes cambian según el hardware, sobre todo AE-01 y AE-02.

**Metadatos del notebook:** elimina `"accelerator": "GPU"` y `"gpuType": "T4"` (dentro de `colab`). Conserva el resto.

**Celda `2fee907b`:** añade esta línea **antes** de `keras.utils.set_random_seed(SEED)`:

```python
tf.config.experimental.enable_op_determinism()   # mismas operaciones => mismos resultados
```

Al final de la celda, después de imprimir las versiones:

```python
gpus = tf.config.list_physical_devices("GPU")
print("Dispositivo:", "GPU" if gpus else "CPU")
if gpus:
    print("[ADVERTENCIA] Cambie a CPU: Entorno de ejecución > Cambiar tipo de entorno de ejecución.")
```

---

## 2. BIC/AIC con componentes casi singulares

**Problema:** una componente gaussiana casi singular (varianza próxima a `reg_covar`) dispara la verosimilitud y baja artificialmente BIC/AIC. En la ejecución actual, el mínimo de AE-01 (BIC y AIC, k = 7) y el de AIC en AE-04 (k = 8) caen en ajustes con esa advertencia, pero el resumen los muestra sin señalarlo.

**Celda `efb6e48d`:** define esta función antes del bucle que llena `filas`:

```python
def k_criterio(t, criterio, excluir_singulares=False):
    """k con menor BIC/AIC; opcionalmente ignora ajustes con componente casi singular."""
    if excluir_singulares:
        t = t[~t["Observaciones"].str.contains("casi singular")]
    return int(t.loc[t[criterio].idxmin(), "k"]) if len(t) else "—"
```

Conserva las columnas `k según BIC` y `k según AIC`, y añade justo después de ellas, en el mismo diccionario:

```python
                      "k BIC (sin singulares)": k_criterio(t, "BIC", True) if es_gmm else "—",
                      "k AIC (sin singulares)": k_criterio(t, "AIC", True) if es_gmm else "—",
```

**Celda `e246ee6c`:** en el grid BIC/AIC, después del `for crit, color ...` y antes de `k = int(seleccionar_k(t)["k"])`:

```python
    sing = t[t["Observaciones"].str.contains("casi singular")]
    for crit in ["BIC", "AIC"]:
        ax.scatter(sing["k"], sing[crit], s=260, facecolors="none", edgecolors="red", zorder=6,
                   label="casi singular" if crit == "BIC" and len(sing) else None)
```

La regla de selección de k no cambia, porque no usa BIC/AIC.

---

## 3. Perfiles de soluciones con tamaños suficientes

**Problema:** los perfiles latentes mostrados son los de mayor Silhouette, y ambos tienen un cluster menor al 5 % (61 y 23 vinos). Falta el perfil de una alternativa con grupos de tamaño suficiente para poder compararlas en el Punto 4.

**Celda `b518f648`:** añade después del bucle que muestra los dos mejores latentes y antes de `print("Tamaños de las 18 soluciones...")`:

```python
# Mejor latente por algoritmo entre soluciones con cluster menor >= MIN_PCT (misma regla)
for alg in ["GMM", "Aglomerativo"]:
    t = tabla_total[(tabla_total["Espacio"] != "Original") & (tabla_total["Algoritmo"] == alg)
                    & (tabla_total["pct_min"] >= MIN_PCT)]
    if t.empty:
        print(f"{alg}: ninguna solución latente cumple el tamaño mínimo.")
        continue
    por_espacio = [seleccionar_k(g) for _, g in t.groupby("Espacio", observed=True)]
    alt = seleccionar_k(pd.DataFrame(por_espacio))
    print(f"\n[Con cluster menor ≥ {MIN_PCT:g} %] {alg}")
    perfil_clusters(alt["Espacio"], alg, int(alt["k"]))
```

---

## 4. Tabla 7 de evidencia

**Problema:** la columna `variables con |z| > 3` aparece cortada con `...`, y la tabla de 163 filas es difícil de leer.

**Celda `35ba7aff`:** en `mostrar_y_guardar`, reemplaza la línea `with pd.option_context(...)` por:

```python
    with pd.option_context("display.max_rows", None, "display.max_columns", None,
                           "display.max_colwidth", None):
```

Al final de la celda añade un resumen:

```python
# 7b. Resumen: en cuántos vinos del cluster menor cada variable supera |z| > 3
filas = []
for (esp, alg), s in seleccion.items():
    if s["pct_min"] >= MIN_PCT:
        continue
    lab = etiquetas[(esp, alg, s["k"])]
    ids, tam = np.unique(lab, return_counts=True)
    m = lab == ids[np.argmin(tam)]
    filas.append({"Espacio": esp, "Algoritmo": alg, "n cluster": int(m.sum()),
                  **{f: int(c) for f, c in zip(FEATURES, (np.abs(Xs[m]) > 3).sum(axis=0))}})
mostrar_y_guardar(pd.DataFrame(filas), "cluster_menor_resumen",
                  "7b. Vinos del cluster menor con |z| > 3, por variable")
```

---

## 5. Ficha del dataset (`0ef4b177`)

Estos valores provienen de la celda de carga y no dependen del AE ni del hardware. Reemplaza solo el contenido de dos filas:

| Campo | Nuevo contenido |
|---|---|
| Número de observaciones y características originales | Original: 1 599 × 11 (más `quality`). Conjunto de trabajo tras eliminar duplicados: **1 359 × 11** (1 087 de entrenamiento y 272 de validación del AE) |
| Tratamiento de faltantes, duplicados y outliers | Sin valores faltantes (verificado). Se eliminaron **240 filas** con las 11 variables repetidas. Según la regla 1,5·IQR, 340 de 1 359 observaciones tienen al menos un valor atípico, sobre todo en azúcar residual (126; 9,3 %) y cloruros (87; 6,4 %). Se conservan porque pueden ser composiciones reales |

---

## 6. Tablas de plantilla vacías

No borres las tablas del enunciado. Añade debajo de cada una:
- `c3b7d1ef`: *"Tabla completada por código en la celda siguiente (`resumen_autoencoders.csv`)."*
- `7cbd2ed7`: al final de la celda, *"Las 126 evaluaciones y el resumen de 18 filas se generan por código en la celda siguiente (`resultados_126.csv` y `resumen_18.csv`)."*

---

## 7. Figuras

**Celda `c5e3320c`:** en `dibujar_espacio`, dentro de `if len(nombres) == 3:`, añade después de `set_zlabel`:

```python
        ax.set_box_aspect(None, zoom=0.85)      # evita que se corte la etiqueta z3
```

**Celda `e05b9f05`:** en `dibujar_dendrograma`, antes de `ax.legend(fontsize=8)`:

```python
    ax.set_ylim(top=1.2 * L[-1, 2])             # espacio para la leyenda
```

---

## 8. Declaración de IA (`54e7a931`)

En *"Secciones y propósito de uso"*, añade al final: *"; revisión del notebook ejecutado y corrección de reproducibilidad, tablas y figuras."* No completes los demás marcadores ni la confirmación personal.

---

## Informe al terminar
Lista las celdas modificadas, confirma que las cuatro celdas de los Puntos 4 y 5 siguen idénticas y que el JSON es válido, y recuerda a Bryan los pendientes.

---

## Pendiente de Bryan

**En Colab**
- [ ] Elegir **CPU** en *Entorno de ejecución → Cambiar tipo de entorno de ejecución*, y luego *Reiniciar sesión y ejecutar todo*.
- [ ] Comprobar que el setup imprima `Dispositivo: CPU` y que los contadores vayan de 1 a 18.
- [ ] **Esperar cifras distintas** en los 8 AE. Las del espacio original no deben cambiar: GMM k = 2, Silhouette 0,2244; aglomerativo k = 2, Silhouette 0,2040.
- [ ] Quedarse con esa ejecución, sea cual sea el resultado, y no repetirla para buscar mejores métricas.

**Después de reejecutar**
- [ ] Revisar 1.1 y quitar la marca `[BORRADOR — ...]`.
- [ ] Escribir los Puntos 4 y 5 **sin IA**, solo con las cifras nuevas.
- [ ] Completar fecha, consultas, verificación y confirmación personal del Punto 6.
- [ ] Buscar `[COMPLETAR`, `[CONFIRMAR`, `[FECHA]` y `[BORRADOR` para que no quede ninguno.
- [ ] Entregar en D2L como `S2_Lab_Int_2_Pilco_Bryan.ipynb`.
