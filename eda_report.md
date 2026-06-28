# Informe de EDA — Claim Vision Dataset

## 1. Resumen del dataset

| Característica | Valor |
|---|---|
| **Total de registros** | 7,200 |
| **Total de imágenes** | 7,200 |
| **Número de clases** | 6 |
| **Tipo de problema** | Clasificación multiclase (una etiqueta por imagen) |
| **Columnas en CSV** | `image_id`, `filename`, `label` |
| **Sin nulos** | ✅ 100% |

### Clases

| ID | Clase | Conteo | Porcentaje | % Acumulado |
|---|---|---|---|---|
| 2 | Scratch | 2,349 | 32.6% | 32.6% |
| 4 | Dent | 2,079 | 28.9% | 61.5% |
| 5 | Glass shatter | 1,185 | 16.5% | 78.0% |
| 6 | Lamp broken | 882 | 12.2% | 90.2% |
| 3 | Flat tire | 534 | 7.4% | 97.6% |
| 1 | Crack | 171 | 2.4% | 100.0% |

---

## 2. Calidad de datos

| Verificación | Resultado |
|---|---|
| **Labels inválidos** (fuera de rango 1-6) | 0 |
| **Archivos corruptos** | 0 |
| **Archivos faltantes** (en CSV pero no en disco) | 0 |
| **Archivos huérfanos** (en disco pero no en CSV) | 0 |

El dataset está **completamente limpio**: no hay datos faltantes, etiquetas inválidas, ni imágenes corruptas.

---

## 3. Dimensiones de imágenes

| Métrica | Ancho (px) | Alto (px) |
|---|---|---|
| **Mínimo** | 800 | 600 |
| **Máximo** | 1,500 | 1,125 |
| **Media** | 1,077 | 807 |
| **Desviación estándar** | 240 | 180 |
| **Relación de aspecto** | 1.33 (4:3) constante en todas | |

Todas las imágenes están en modo **RGB**. La relación de aspecto es **constante (4:3)** en las 7,200 imágenes, lo que simplifica el preprocesamiento (no se requiere padding adaptativo). Sin embargo, las dimensiones varían significativamente (800-1500 px de ancho), por lo que se requerirá un resize homogéneo.

---

## 4. Análisis de color RGB promedio por clase

(Calculado sobre 100 imágenes por clase)

La intensidad RGB promedio es **similar entre todas las clases**, lo que sugiere que el color por sí solo no es un factor discriminante. Las diferencias entre clases están en las formas, texturas y patrones de los daños, no en el color predominante.

---

## 5. Hallazgos clave

### 5.1 Desbalanceo severo de clases

La distribución de clases es **altamente desbalanceada**:

- **Clase mayoritaria:** Scratch (32.6%) y Dent (28.9%) — juntas representan el **61.5%** del dataset.
- **Clase minoritaria:** Crack con solo **171 imágenes (2.4%)**.
- La clase Crack tiene **13.7× menos muestras** que Scratch.

**Impacto:** Un modelo entrenado sin manejar el desbalanceo estará fuertemente sesgado hacia Scratch y Dent, ignorando casi por completo los casos de Crack.

**Posibles soluciones:**
- **Data augmentation** específico para clases minoritarias
- **Weighted loss** (dar mayor peso a clases con pocas muestras)
- **Oversampling** de la clase Crack (ej. SMOTE adaptado a imágenes)
- **Undersampling** de Scratch y Dent
- **Transfer learning** con pesos pre-entrenados y fine-tuning

### 5.2 Dataset limpio y sin errores

No se detectaron:
- Etiquetas inválidas
- Imágenes corruptas
- Archivos faltantes o huérfanos

Esto indica que el dataset fue curado cuidadosamente y está listo para la fase de modelado sin necesidad de limpieza adicional.

### 5.3 Relación de aspecto constante (4:3)

Todas las imágenes comparten la misma relación de aspecto (4:3), lo que simplifica el pipeline de preprocesamiento. Sin embargo, las dimensiones absolutas varían, por lo que se aplicará un resize a una resolución fija (ej. 224×224 o 256×256 para modelos como ResNet, EfficientNet, etc.).

### 5.4 El color no es discriminante

Los perfiles RGB promedio son muy similares entre clases, lo que sugiere que el modelo deberá enfocarse en características de forma, textura y patrones estructurales de los daños.

---

## 6. Recomendaciones para la siguiente fase

1. **Implementar estrategias contra el desbalanceo** antes de entrenar.
2. **Redimensionar imágenes** a una resolución uniforme respetando el aspect ratio 4:3.
3. **Normalizar los canales RGB** (mean/std de ImageNet) si se usa transfer learning.
4. **Considerar partición train/validation/test estratificada** para mantener la proporción de clases en cada split.
5. **Evaluar con métricas apropiadas** para datos desbalanceados: F1-score, precisión y recall por clase, matriz de confusión, AUC ROC por clase.
