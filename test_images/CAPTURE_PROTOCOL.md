# Protocolo de Captura y Validación en Condiciones Reales

Este documento describe exactamente cómo se recolectaron las fotografías de prueba en condiciones reales, el flujo de preprocesamiento implementado en `preprocessing/` (sin modificar el código base de `src/`) y los resultados obtenidos al evaluar el modelo final (`MobileNetV3-Small`, run `mobilenet_v3_small_20261201_184135`). Elegimos MobileNetV3-Small porque el sistema debe poder correr en hardware embebido. Como referencia, se reporta también el resultado de MobileNetV3-Large (run `mobilenet_v3_large_20261130_200646`), el modelo final anterior.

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

## 5. Resultados de la evaluación real

Resultados del modelo final en `test_images/results_mobilenet_v3_small/`; los de MobileNetV3-Large, en `test_images/results/`.

```bash
python preprocessing/evaluate_real.py   # usa por defecto el modelo final
```

| Métrica | Kaggle `val`, Small (2.324 imgs) | **Fotos reales, Small (final)** | Fotos reales, Large (referencia) |
|---|---:|---:|---:|
| **Accuracy (clases)** | 95.1% | **45.5%** (15/33) | 51.5% (17/33) |
| **Macro F1** | 0.939 | **0.440** (11 clases) | 0.509 |
| **Bin Accuracy (asignación directa)** | 98.9% | **75.8%** (25/33) | 87.9% (29/33) |
| **Errores de contaminación (directo)** | — | **7 / 33** | 4 / 33 |
| **Bin Accuracy (descarte seguro < 0.75)** | — | **72.7%** (24/33) | 63.6% (21/33) |
| **Capturas desviadas a caneca negra** | — | **10** | 11 |
| **Errores de contaminación (descarte < 0.75)** | — | **2 / 33** | 2 / 33 |

Errores de caneca de MobileNetV3-Small con asignación directa (8):

| Foto | Predicción (confianza) | Caneca real → predicha |
|---|---|---|
| `Biological2`, `Biological3` | plastic (0.93, 0.90) | verde → blanco |
| `Trash1`, `Trash2`, `Trash3` | paper / brown-glass / paper (0.36–0.60) | negro → blanco |
| `Brownglass3`, `CardBoard2` | battery (0.43, 0.39) | blanco → peligro (falsa alarma) |
| `paper2` | trash (0.71) | blanco → negro |

## 6. Análisis y conclusiones para despliegue real
* **Caída por *domain shift*:** la exactitud por clase baja de 95.1% en Kaggle a 45.5% en fotos reales, y la exactitud por caneca de 98.9% a 75.8%. El modelo pequeño pierde más que MobileNetV3-Large (87.9% por caneca) en el dominio real: es el costo de elegir un modelo apto para hardware embebido. Con solo 33 fotos, cada foto equivale a 3 puntos, así que la diferencia entre los dos modelos (4 fotos) es indicativa, no definitiva.
* **Errores intra-caneca sin impacto operativo:** 10 de los 18 errores de clase quedan dentro de la caneca blanca (p. ej. `cardboard → paper`, `metal → paper`, `shoes → plastic`, `plastic → brown-glass`).
* **Sesgo de dominio en `trash`:** en Kaggle, `trash` está compuesto mayoritariamente por tapabocas y desechos web específicos, por lo que los residuos reales de esta clase se asocian con `paper` o `brown-glass` (caneca blanca). Los tres `trash` tienen confianza baja (< 0.75) y el descarte seguro los envía correctamente a la caneca negra.
* **Orgánicos confundidos con alta confianza:** `Biological2` y `Biological3` se predicen como `plastic` con 0.90–0.93; el umbral no los atrapa. Son los 2 errores de contaminación que quedan con descarte seguro.
* **Falsas alarmas de pila:** MobileNetV3-Small predice `battery` para un vidrio café y un cartón, ambos con confianza baja (< 0.45), por lo que el descarte seguro los desvía.
* **Compromiso (*trade-off*) del descarte seguro (`predict_with_safe_fallback`):** para MobileNetV3-Small, el umbral de 0.75 reduce la contaminación de 7 a 2 errores, a costa de desviar 10 capturas a la caneca negra; 4 de ellas estaban bien asignadas (`Clothes3`, `Metal2`, `WhiteGlass2`, `shoes2`), y en cambio se corrigen los 3 `trash`. A diferencia de MobileNetV3-Large, aquí el descarte seguro casi no cuesta exactitud por caneca (75.8% → 72.7%) y elimina 5 contaminaciones, por lo que conviene mantenerlo para el modelo final.
