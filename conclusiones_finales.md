# Conclusiones Finales: Análisis Exploratorio de Datos (EDA) y Clustering
**Proyecto:** Clasificación de Daños en Vehículos (Claim Vision Dataset)

Este documento recopila de manera cronológica y detallada todas las observaciones, hallazgos y decisiones tomadas durante la fase de exploración y análisis de los datos.

---

### 1. Ineficacia de los Píxeles Crudos (Raw Pixels)
En los primeros experimentos, al aplicar K-Means directamente sobre los píxeles aplanados de las imágenes, se observó que clases distintas (como *Crack* y *Scratch*) se confundían o eran absorbidas por otras. 
* **Motivo:** Aplanar una imagen destruye su contexto espacial. K-Means mide distancias matemáticas exactas entre píxeles, por lo que agrupó las imágenes basándose en colores globales (fondo, pavimento, color del auto) y no en la anomalía semántica (el daño), que suele ser una porción mínima de la imagen.

### 2. Significado del Análisis PCA
Al aplicar Análisis de Componentes Principales (PCA) sobre las imágenes, descubrimos que podíamos conservar el **95% de la varianza original utilizando solo 527 a 541 componentes** (reduciendo desde más de 12,000 dimensiones). 
* **Observación:** Esto demuestra que los píxeles crudos tienen altísima redundancia visual (áreas inmensas con el mismo color o textura vacía). El 5% de información descartada suele ser ruido visual. Sin embargo, aunque el PCA comprime bien los datos, sigue careciendo de comprensión semántica (no "entiende" qué forma tiene un rayón).

### 3. Distribución Homogénea de Brillo y Color (RGB)
Para validar si existían sesgos de iluminación, reemplazamos la fase de píxeles crudos por un análisis directo de Brillo y Canales RGB. 
* **Hallazgo Clave:** Los *Boxplots* revelaron que **absolutamente todas las clases** comparten rangos idénticos tanto de brillo general como de intensidades en los canales Rojo, Verde y Azul (promedios entre 90 y 150).
* **Implicación:** Estas son **excelentes noticias**. Significa que el dataset no está sesgado; no hay "trampas" visuales (por ejemplo, que las fotos de llantas ponchadas sean siempre oscuras). Obliga a cualquier modelo predictivo a aprender la estructura real del daño y no atajos basados en la iluminación.

### 4. Fracaso del Clustering No Supervisado vs Éxito Supervisado
Avanzamos a la extracción manual de características de textura y forma (HOG, LBP, Histogramas).
* **Clustering (K-Means / DBSCAN):** Incluso con mejores características, las métricas de clustering fueron casi nulas (ARI cercano a 0). 
* **Modelos Supervisados (Random Forest / SVM):** Al pasar estas mismas características a modelos que sí conocen las etiquetas, la precisión (Accuracy) saltó repentinamente al **~77%**.
* **Observación:** La información para distinguir los daños *sí existe* en los datos, pero es demasiado compleja y sutil para que un algoritmo no supervisado la descubra "a ciegas".

### 5. Confirmación Visual en 3D y Matriz de Contingencia
Para estar absolutamente seguros, forzamos a K-Means a separar los datos en exactamente 6 clusters (ya que sabíamos que existen 6 categorías reales) y los visualizamos cruzando las componentes principales (PC1, PC2, PC3).
* **Hallazgo Visual:** En la gráfica 3D interactiva, notamos que puntos pertenecientes a la **misma etiqueta real estaban pintados de diferentes colores** (es decir, asignados a distintos clusters). 
* **Implicación:** Esto confirmó que en el espacio matemático, las clases están altamente traslapadas y solapadas. K-Means trazó fronteras arbitrarias que dividieron clases puras.

---

### 6. CONCLUSIÓN DEFINITIVA Y SIGUIENTE PASO
Todo el Análisis Exploratorio nos lleva a una justificación irrefutable: **Es matemáticamente imposible separar o clasificar estos tipos de daño utilizando enfoques clásicos no supervisados o métricas globales de color.**

Dado que tenemos la restricción académica de no utilizar *Transfer Learning* (redes pre-entrenadas por terceros), el camino a seguir obligatorio y lógico es:
**Construir, diseñar y entrenar desde cero nuestra propia arquitectura de Red Neuronal Convolucional (CNN).** Esta arquitectura supervisada será la única capaz de ignorar el ruido global y aprender jerarquías de patrones espaciales (bordes, curvas, texturas locales) exclusivos para diferenciar entre abolladuras, grietas y rayones.
