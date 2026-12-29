# Correcciones finales para Claude Code — `S2_Lab_Int_2_Pilco_Bryan.ipynb`

**Estado:** las 8 correcciones anteriores están aplicadas y el notebook corre sin errores. No hay errores en datos, métricas, tablas ni figuras.

**Lo único que falta:** el notebook volvió a ejecutarse con GPU, y su salida muestra `[ADVERTENCIA] Cambie a CPU`. Las dos ejecuciones con GPU dieron los mismos resultados (difieren solo desde la sexta cifra, aproximadamente), con idénticos k y tamaños de cluster. Por eso **se adopta la GPU T4 como entorno oficial** y se corrige el texto que pide CPU. Esto reemplaza la corrección 1 del archivo anterior.

## Reglas
1. **No ejecutes nada.** Bryan ejecutará en Colab.
2. Edita solo `S2_Lab_Int_2_Pilco_Bryan.ipynb`, por id de celda, y solo lo indicado aquí.
3. No cambies parámetros, semilla, lógica ni figuras. Conserva `enable_op_determinism()`.
4. No edites `e0461a71` (1.1), `8bd1efb6`, `e4d29616`, `ea7d06ea`, `d3566b60` (Puntos 4 y 5, sin IA) ni `54e7a931` (Punto 6). Si Bryan ya escribió en ellas, conserva su texto exacto.

---

## 1. Metadatos del notebook
Para que Colab abra con el entorno correcto, añade `"accelerator": "GPU"` en `metadata` y `"gpuType": "T4"` dentro de `metadata.colab`. Conserva lo demás.

## 2. Setup (`2fee907b`)

Reemplaza la primera línea (`# Ejecutar con entorno de CPU: ...`) por:

```python
# Entorno de referencia: Google Colab con GPU T4 y operaciones deterministas.
# Con otro hardware (p. ej. CPU) los pesos del AE, y por tanto los espacios latentes, pueden cambiar.
```

Reemplaza el bloque final, desde `gpus = ...` hasta el `print` de la advertencia, por:

```python
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    detalle = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "modelo no disponible")
    print("Dispositivo: GPU -", detalle)
else:
    print("Dispositivo: CPU")
    print("[ADVERTENCIA] Los resultados de referencia se obtuvieron con GPU T4; con CPU pueden cambiar.")
```

## 3. Descripción del AE (`0b56a818`)
Añade al final de la lista:

> - **Reproducibilidad:** semilla 42 y operaciones deterministas de TensorFlow, en Google Colab con GPU T4. Los espacios latentes pueden variar si se entrena con otro hardware.

## 4. Salidas
Vacía las salidas de todas las celdas de código (`outputs: []`, `execution_count: null`).

---

## Informe al terminar
Confirma que el JSON es válido, que solo cambiaron las celdas `2fee907b` y `0b56a818` y los metadatos (además de las salidas vaciadas), y que no se tocaron las celdas de autoría de Bryan.

---

## Pendiente de Bryan

**Última ejecución en Colab** (los 8 AE tardan unos 12 minutos)
- [ ] Comprobar que el entorno sea **GPU T4**.
- [ ] Usar **Entorno de ejecución → Reiniciar sesión y ejecutar todo**. La última vez no se reinició la sesión: los contadores van de 19 a 36 y deben ir de 1 a 18.
- [ ] Verificar que se mantengan estos valores:

| Espacio | Algoritmo | k | Silhouette | Tamaños |
|---|---|---:|---:|---|
| Original | GMM | 2 | 0,2244 | 1105 / 254 |
| Original | Aglomerativo | 2 | 0,2040 | 1022 / 337 |
| AE-01 | Aglomerativo | 3 | 0,3801 | 846 / 359 / 154 |
| AE-03 | Aglomerativo | 2 | 0,4435 | 1111 / 248 |
| AE-05 | GMM | 2 | 0,5902 | 1239 / 120 |
| AE-06 | Aglomerativo | 2 | 0,8155 | 1336 / 23 |

Si coinciden, no hace falta ejecutar más. Si no, revisar primero la línea `Dispositivo` del setup.

**Texto propio**
- [ ] Revisar 1.1 y quitar `[BORRADOR — ...]`.
- [ ] Punto 4 y Punto 5, **sin IA**.
- [ ] Fecha en la primera celda; consultas, verificación, confirmación y fecha en el Punto 6.
- [ ] Buscar `[COMPLETAR`, `[CONFIRMAR`, `[FECHA]` y `[BORRADOR`: no debe quedar ninguno.
- [ ] Entregar en D2L como `S2_Lab_Int_2_Pilco_Bryan.ipynb`.
