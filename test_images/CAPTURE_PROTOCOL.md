# Protocolo de Captura y Validación en Condiciones Reales

Este documento describe exactamente cómo se recolectaron las fotografías de prueba en condiciones reales, el flujo de preprocesamiento implementado en `preprocessing/` (sin modificar el código base de `src/`) y los resultados obtenidos al evaluar el modelo final (`MobileNetV3-Large`, run `mobilenet_v3_large_20261130_200646`).

## 1. Objetivo de la prueba
Medir el desempeño del modelo fuera del dataset de entrenamiento (Kaggle) sobre fotografías reales tomadas en condiciones controladas domésticas, evaluando la precisión en clases individuales, la precisión en las canecas objetivo (Resolución 2184 de 2019) y el efecto de aplicar una política de descarte seguro hacia la caneca negra cuando la confianza del modelo sea baja.

## 2. Montaje físico y configuración de captura
* **Dispositivo:** Cámara principal de teléfono móvil.
* **Iluminación:** Luz artificial interior de vivienda (sin flash directo).
* **Escenario y soporte:** Tabla de madera de **1 × 1 m** recubierta con papel blanco como fondo uniforme, con un trípode ubicado en una de las esquinas de la tabla para estabilizar las tomas.
* **Formato y nomenclatura:** 33 archivos `.jpeg` nombrados como `<Clase><Indice>.jpeg` (ej. `Biological1.jpeg`, `WhiteGlass2.jpeg`), a partir de los cuales `preprocessing/evaluate_real.py` genera automáticamente `test_images/labels.csv`.
* **Ajuste de encuadre:** Se recortaron únicamente `Biological2.jpeg` y `Biological3.jpeg` debido a que en esas dos tomas hubo un leve desplazamiento de la cámara que dejó el objeto demasiado alejado en el encuadre.
* **Orientación:** `preprocessing/pipeline.py` corrige automáticamente los metadatos EXIF (`ImageOps.exif_transpose`) antes del redimensionamiento.

## 3. Composición del conjunto de prueba (`test_images/photos/`)
Se evaluaron **11 de las 12 clases** con **3 fotografías por clase** (33 fotos en total). La clase `battery` (caneca roja / posconsumo) se omitió intencionalmente porque las pilas no estarán presentes en el entorno operativo de la IA.

| Caneca (Res. 2184) | Clases incluidas | N.º de fotos |
|---|---|---:|
| ⚪ **Blanco** (Aprovechables) | `plastic`, `paper`, `cardboard`, `metal`, `white-glass`, `green-glass`, `brown-glass`, `clothes`, `shoes` (3 c/u) | 27 |
| 🟢 **Verde** (Orgánicos) | `biological` | 3 |
| ⚫ **Negro** (No aprovechables) | `trash` | 3 |
| 🔴 **Peligro** (Posconsumo) | `battery` *(omitida por alcance operativo)* | 0 |
| **Total** | **11 clases evaluadas** | **33** |

## 4. Pipeline de preprocesamiento (`preprocessing/pipeline.py`)
Cada fotografía pasa por las mismas transformaciones matemáticas que el conjunto de validación durante el entrenamiento:
1. **Corrección EXIF y espacio de color:** Ajuste de rotación EXIF y conversión explícita a `RGB` (o conversión `BGR -> RGB` para frames en tiempo real de OpenCV mediante `preprocess_bgr_frame`).
2. **Redimensionamiento:** `Resize(256)` manteniendo relación de aspecto seguido de `CenterCrop(224)` (`224 × 224` píxeles).
3. **Normalización:** Conversión a tensor `float32` en `[0, 1]` y normalización por canal con estadísticas de ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).

## 5. Resultados de la evaluación real (`test_images/results/`)

| Métrica | Kaggle `val` (2,324 imgs) | Fotos reales (33 imgs) | Observación |
|---|---:|---:|---|
| **Accuracy (clases)** | 96.9% | **51.5%** (17/33) | Caída esperada por *domain shift* frente a imágenes web. |
| **Macro F1** | 0.965 | **0.509** (11 clases) | `green-glass` (1.00), `white-glass` (0.80), `brown-glass` (0.80) y `biological` (0.80) lideran. |
| **Bin Accuracy (asignación directa)** | 99.1% | **87.9%** (29/33) | 12 de los 16 errores de clase permanecen dentro de la caneca blanca. |
| **Errores de contaminación (directo)** | — | **4 / 33** | `Biological3` y `Trash1`–`Trash3` enviados erróneamente a caneca blanca. |
| **Bin Accuracy (descarte seguro < 0.75)** | — | **63.6%** (21/33) | 11 capturas con confianza `< 0.75` se redirigen a caneca negra. |
| **Errores de contaminación (descarte < 0.75)** | — | **2 / 33** | Reduce la contaminación a la mitad (`Biological3` y `Trash2` salvados). |

## 6. Análisis y conclusiones para despliegue real
* **Errores intra-caneca sin impacto operativo:** Confusiones como `cardboard → paper`, `metal → cardboard`, `clothes → shoes` y `white-glass → plastic` se deben a superficies claras y brillos similares sobre el fondo blanco, pero todas corresponden a la **caneca blanca**, manteniendo una precisión directa por caneca del **87.9%**.
* **Sesgo de dominio en `trash`:** En el dataset de Kaggle, `trash` está compuesto mayoritariamente por tapabocas y desechos web específicos, por lo que residuos reales distintos tienden a asociarse con `paper` o `cardboard` (caneca blanca).
* **Compromiso (*trade-off*) de la política de descarte seguro (`predict_with_safe_fallback`):** Redirigir automáticamente las predicciones de baja confianza hacia la **caneca negra (`trash`)** evita contaminar las canecas de reciclaje (`blanco`) y orgánicos (`verde`) con objetos desconocidos o dudosos, reduciendo los errores de contaminación de 4 a 2. Sin embargo, con un umbral estricto de `0.75`, 9 objetos reciclables/orgánicos correctamente clasificados (con confianzas entre `0.37` y `0.74`, como `Plastic1` con `0.7355` o `paper2` con `0.7401`) se desvían a descarte. En producción se recomienda recalibrar el umbral de descarte alrededor de `0.45–0.50` o mostrar una alerta de confirmación al usuario antes de descartar.
