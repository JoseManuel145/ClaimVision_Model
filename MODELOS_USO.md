# Guía de Uso de Modelos — ClaimVision

---

## 1. EDA (Proyecto EDA/)

### Modelo: Random Forest + SVM

**Qué hace**: Clasificación de daños vehiculares sobre features extraídos manualmente (Color Histogram, HOG, LBP). Se utiliza para análisis exploratorio y comparación de modelos clásicos de ML.

**Cómo se usa**:

```bash
cd EDA/
python run_pipeline.py
```

**Configuración** (`config.yaml`):

```yaml
classification:
  rf:
    n_estimators: 200
    max_depth: null
    min_samples_split: 5
    class_weight: balanced
  svm:
    C: 1.0
    kernel: rbf
    class_weight: balanced
  cv_folds: 5
  test_size: 0.2
```

**Dependencias**: scikit-learn, scikit-image, numpy, pandas, PIL

**Archivos generados en `models/`**:

| Archivo | Descripción |
|---------|-------------|
| `rf_model.pkl` | Modelo Random Forest entrenado |
| `svm_model.pkl` | Modelo SVM entrenado |
| `scaler.pkl` | StandardScaler para normalización |
| `pca.pkl` | PCA (95% varianza, ~527 componentes) |
| `classification_metrics.json` | Métricas de evaluación |

**Resultado**: SVM F1-Score = 0.804, ROC-AUC = 0.947

### Flujo

```
run_pipeline.py
  → Fase 1: Lee train.csv + lista imágenes del directorio
  → Fase 2: Carga y redimensiona imágenes a 64x64 (PIL + LANCZOS)
  → Fase 3: Extrae features por imagen:
      → Color Histogram: 32 bins × 3 canales = 96 features
      → HOG: pixels_per_cell=(8,8), cells_per_block=(2,2) = 1764 features
      → LBP: P=24, R=3, uniform = 26 features
      → Total: 1886 features
  → Fase 4: StandardScaler → PCA (95% varianza) → ~527 componentes
  → Fase 5: Split 80/20 stratified (train=5760, test=1440)
  → Fase 6: Entrena Random Forest + SVM (class_weight='balanced')
  → Fase 7: Evalúa → Accuracy, Precision, Recall, F1-Score, ROC-AUC
  → Fase 8: Guarda modelos (.pkl), scaler, PCA, métricas (.json)
```

---

## 2. Supervised (ClaimVision_IAService/)

### Modelo: ResNet18 (PyTorch)

**Qué hace**: Clasificación profunda de daños vehiculares en 7 clases (incluyendo "Sin Daño"). Utiliza una red neuronal convolucional pre-entrenada en ImageNet y fine-tuneada sobre el dataset de ClaimVision.

### Flujo de predicción

```
POST /supervised/predict (imagen JPG/PNG, max 10MB)
  │
  ▼
presentation/routes.py
  → Valida: content_type image/jpeg|image/png, no vacío, ≤10MB
  │
  ▼
presentation/dependencies.py
  → Inyecta: SupervisedPreprocessor + ResNetClassifierService + V2PredictionRepository
  │
  ▼
application/predict_use_case.py — V2PredictUseCase.execute()
  │
  ├─→ infra/ml/preprocessor.py — SupervisedPreprocessor.preprocess()
  │     → Resize(256) → CenterCrop(224) → ToTensor → Normalize(ImageNet mean/std)
  │     → Retorna tensor [1, 3, 224, 224]
  │
  ├─→ infra/ml/classifier_service.py — ResNetClassifierService.predict(tensor)
  │     → ResNet18 (pretrained ImageNet, FC reemplazado: 512 → num_classes)
  │     → Forward pass → softmax → (class_id, confidence, prob_dist)
  │
  ├─→ Resuelve nombre de clase vía class_mapping.json
  │
  ├─→ Deriva severidad:
  │     → confidence ≥ 0.8 → "Bajo"
  │     → confidence ≥ 0.5 → "Medio"
  │     → confidence < 0.5 → "Alto"
  │
  └─→ infra/db/repository.py — PostgresV2PredictionRepository.save()
        → INSERT en tabla v2_predictions (PostgreSQL)
  │
  ▼
Retorna V2PredictResponse
  { id, filename, class_id, tipo_dano, severidad, confianza, prob_dist, created_at }
```

### Flujo de re-entrenamiento

```
POST /supervised/retrain (labels JSON + imágenes, epochs=40, lr=0.001)
  │
  ▼
presentation/routes.py
  → Valida: al menos 7 imágenes, epochs 1-100
  │
  ▼
application/retrain_use_case.py — V2RetrainUseCase.start_retrain()
  │
  ├─→ Crea RetrainJob (status=pending) en DB
  │
  ├─→ Escribe labels.json + guarda imágenes en directorio temporal
  │
  ├─→ Lanza entrenamiento en background thread:
  │     │
  │     ▼
  │   infra/ml/classifier_service.py — ResNetClassifierService.retrain()
  │     → Data augmentation: RandomHorizontalFlip, RandomRotation(10), ColorJitter
  │     → Optimizer: Adam (lr configurable)
  │     → Loss: CrossEntropyLoss
  │     → Scheduler: ReduceLROnPlateau (patience=3, factor=0.5)
  │     → Early stopping: patience=5 sobre training accuracy
  │     → Guarda classifier_best.pth + class_mapping.json
  │     → on_epoch_end callback → actualiza progreso en DB
  │
  └─→ Retorna job_id inmediatamente (cliente hace poll)
  │
  ▼
GET /supervised/retrain/{job_id}
  → Retorna: status, current_epoch, best_accuracy, loss_history, error
```

**Archivos del modelo**:

| Archivo | Descripción |
|---------|-------------|
| `classifier_best.pth` | Pesos del ResNet18 fine-tuneado |
| `class_mapping.json` | Mapeo de índices a nombres de clase |

**Entrenamiento offline**:

```bash
python scripts/train_classifier.py \
  --data-dir /path/to/images \
  --labels /path/to/labels.csv \
  --output-dir /path/to/output \
  --epochs 50 \
  --lr 0.001 \
  --batch-size 16 \
  --early-stop 5
```

---

## 3. NoSupervised (ClaimVision_IAService/)

### Modelo: Autoencoder + K-Means

**Qué hace**: Clustering no supervisado de daños vehiculares. Un autoencoder convolucional extrae vectores latentes de 128 dimensiones, y K-Means agrupa las imágenes en clusters que se mapean a tipos de daño.

### Flujo de predicción

```
POST /nosupervised/predict (imagen JPG/PNG, max 10MB)
  │
  ▼
presentation/routes.py
  → Valida: content_type image/jpeg|image/png, no vacío, ≤10MB
  │
  ▼
presentation/dependencies.py
  → Inyecta: TorchImagePreprocessor + TorchEncoderService
           + SklearnClusteringService + JsonClusterMapper + PostgresInferenceRepository
  │
  ▼
application/predict_use_case.py — PredictUseCase.execute()
  │
  ├─→ infra/ml/preprocessor.py — TorchImagePreprocessor.preprocess()
  │     → Resize(224) → ToTensor
  │     → Retorna tensor [1, 3, 224, 224]
  │
  ├─→ infra/ml/encoder_service.py — TorchEncoderService.encode()
  │     → Encoder CNN personalizado:
  │       → 4 capas Conv: (3→32→64→128→256) + BatchNorm + ReLU
  │       → FC: flat_dim → 512 → latent_dim(128)
  │     → Retorna vector latente [128-d]
  │
  ├─→ infra/ml/clustering_service.py — SklearnClusteringService.predict()
  │     → KMeans.predict(vector) → cluster_id
  │     → KMeans.transform(vector) → distancia al centroide
  │
  ├─→ infra/mapping/cluster_mapper.py — JsonClusterMapper.map()
  │     → Busca cluster_id en cluster_mapping.json
  │     → Calcula ratio = distancia / max_distance
  │     → Severidad: Bajo (<0.33), Medio (0.33-0.66), Alto (>0.66)
  │     → Confianza: 1.0 - ratio (clamped a 0.0 mínimo)
  │     → Tipo de daño: del mapping o "Desconocido"
  │
  └─→ infra/db/repository.py — PostgresInferenceRepository.save()
        → INSERT en tabla inferences (PostgreSQL)
  │
  ▼
Retorna PredictResponse
  { id, filename, tipo_dano, severidad, confianza, distancia_centroide, created_at }
```

### Flujo de re-entrenamiento

```
POST /nosupervised/retrain (K=2-20 + imágenes)
  │
  ▼
presentation/routes.py
  → Valida: K entre 2-20, al menos K imágenes
  │
  ▼
application/retrain_use_case.py — RetrainUseCase.execute()
  │
  ├─→ Preprocessa + encodea todas las imágenes → vectores latentes
  │
  ├─→ infra/ml/clustering_service.py — SklearnClusteringService.retrain()
  │     → KMeans(n_clusters=k, n_init=10, random_state=42).fit(vectors)
  │     → Calcula: silhouette_score, davies_bouldin_score, inertia_
  │
  ├─→ Guarda kmeans.pkl (modelo K-Means actualizado)
  │
  ├─→ Actualiza cluster_mapping.json:
  │     → bump versión, actualiza k, clusters, silhouette, timestamp
  │
  └─→ Retorna TrainingMetrics (k, silhouette, davies_bouldin, inertia, mapping)
```

**Archivos del modelo**:

| Archivo | Descripción |
|---------|-------------|
| `encoder_config.json` | Hiperparámetros del encoder (latent_dim, img_size) |
| `encoder_best.pth` | Pesos del encoder entrenado |
| `kmeans.pkl` | Modelo K-Means serializado |
| `cluster_mapping.json` | Mapeo cluster → tipo de daño (con versión) |

---

## 4. NLP (ClaimVision_IAService/)

### Modelos: Whisper (STT) + Ollama qwen2.5:3b (LLM)

**Qué hace**: Convierte grabaciones de audio en español (descripciones de daños vehiculares por conductores) en entidades de daño estructuradas. Pipeline: audio → transcripción → extracción de entidades.

### Flujo de transcripción (async)

```
POST /nlp/transcribir (audio upload, max 25MB)
  │
  ▼
presentation/routes.py
  → Valida: content_type audio/*, no vacío, ≤25MB
  │
  ▼
presentation/dependencies.py
  → Inyecta: WhisperSTTService + OllamaExtractor + PostgresVozRepository
  │
  ▼
application/transcripcion_job_use_case.py — TranscripcionJobUseCase.start_job()
  │
  ├─→ Crea TranscripcionJob (status=pending, progress=0) en DB
  │
  ├─→ Lanza asyncio.Task en background:
  │     │
  │     ├─→ infra/stt/whisper_stt.py — WhisperSTTService.transcribir()
  │     │     → Si no es WAV: convierte vía ffmpeg subprocess
  │     │     → faster-whisper: modelo "tiny", device "cpu", language="es"
  │     │     → Retorna (texto_transcrito, duracion_segundos)
  │     │     → progress → 60%
  │     │
  │     ├─→ infra/llm/ollama_extractor.py — OllamaExtractor.extraer_danos()
  │     │     → Envía prompt estructurado en español a Ollama API
  │     │     → Modelo: qwen2.5:3b (POST /api/generate, format="json")
  │     │     → Prompt incluye catálogo de daños:
  │     │       Motor, Transmisión, Suspensión/Dirección,
  │     │       Frenos, Eléctrico, Escape, Carrocería
  │     │     → Parsea JSON → lista de DamageEntity:
  │     │       (tipo_dano, severidad, parte_afectada, sintoma, confianza)
  │     │     → progress → 90%
  │     │
  │     └─→ infra/db/repository.py — PostgresVozRepository.save()
  │           → INSERT en nlp_transcripciones + nlp_damage_entities
  │           → progress → 100%, status=completed
  │
  └─→ Retorna job_id inmediatamente (cliente hace poll)
  │
  ▼
GET /nlp/transcribir/status/{job_id}
  → Retorna: status, progress, result (cuando completed), error (si falló)
```

### Flujo de análisis directo

```
POST /nlp/analizar (texto plano en JSON)
  │
  ▼
presentation/routes.py
  → Recibe: { "texto": "El carro tiene un golpe en el parachoques..." }
  │
  ▼
application/ — OllamaExtractor.extraer_danos(texto)
  → Mismo flujo LLM que la transcripción (sin STT)
  → Retorna lista de DamageEntity
  │
  ▼
Retorna AnalizarResponse { entidades: [...] }
```

**Dependencias externas**:

| Componente | Tecnología | Detalles |
|------------|-----------|----------|
| Speech-to-Text | `faster-whisper` (OpenAI Whisper) | Modelo "tiny", CPU, int8, español |
| LLM | Ollama + `qwen2.5:3b` | Servidor local en `http://ollama:11434` |
| HTTP Client | `httpx` (async) | Timeout 60s para llamadas a Ollama |
| Base de datos | PostgreSQL | SQLAlchemy async (asyncpg) |

**Archivos del modelo**:

| Archivo | Descripción |
|---------|-------------|
| Whisper "tiny" | Descargado automáticamente por faster-whisper |
| Ollama `qwen2.5:3b` | Servido por Ollama server (configurable vía `OLLAMA_MODEL`) |

---

## 5. OCR (ClaimVision_IAService/)

### Modelos: PyMuPDF + Tesseract + Ollama LLM

**Qué hace**: Procesamiento de documentos de seguros mexicanos. Extrae texto de PDFs/imágenes mediante OCR de 3 pasos, luego usa un LLM para convertir el texto crudo en datos estructurados de pólizas vehiculares y credenciales INE. Incluye validación cruzada entre ambos documentos.

### Flujo de extracción de póliza

```
POST /ocr/extract-poliza (PDF, max 10MB)
  │
  ▼
presentation/routes.py
  → Valida: content_type application/pdf, no vacío, ≤10MB
  │
  ▼
presentation/dependencies.py
  → Inyecta: PyMuPDFOCRService + OllamaDocumentExtractor + PostgresOCRDocumentRepository
  │
  ▼
application/extract_poliza_use_case.py — ExtractPolizaUseCase.execute()
  │
  ├─→ infra/ocr/pymupdf_ocr_service.py — PyMuPDFOCRService.extract()
  │     │
  │     ├─→ Pass 1: PyMuPDF (fitz) extrae texto directo del PDF
  │     │     → Si texto ≥ 20 chars → USA ESTE RESULTADO
  │     │
  │     ├─→ Pass 2: Extrae imágenes embebidas del PDF
  │     │     → Tesseract OCR (lang="spa+eng", psm=6)
  │     │
  │     └─→ Pass 3: Renderiza cada página a 400 DPI
  │           → Tesseract OCR (lang="spa+eng", psm=6)
  │
  │     _ocr_best_method(): compara dos variantes de Tesseract:
  │       → Simple: grayscale → Tesseract
  │       → Mejorado: upscale 2x → grayscale → sharpen → contraste 2x → binarización → Tesseract
  │       → Selecciona la que produce más texto
  │
  │     → Retorna texto crudo
  │
  ├─→ infra/llm/ollama_document_extractor.py — OllamaDocumentExtractor.extract_poliza()
  │     → Envía POLIZA_PROMPT a Ollama API (qwen2.5:3b)
  │     → Prompt pide 11 campos:
  │       numero_poliza, aseguradora, nombre_asegurado,
  │       vehiculo_marca, vehiculo_modelo, vehiculo_anio,
  │       vehiculo_placas, vehiculo_vin, vehiculo_color,
  │       vigencia_inicio, vigencia_fin
  │     → Retorna PolizaData
  │
  └─→ infra/db/repository.py — PostgresOCRDocumentRepository.save()
        → INSERT en ocr_documents
  │
  ▼
Retorna PolizaExtractedResponse (11 campos estructurados)
```

### Flujo de extracción de INE

```
POST /ocr/extract-ine (imagen o PDF, max 10MB)
  │
  ▼
presentation/routes.py
  → Valida: content_type image/jpeg|image/png|image/jpg|application/pdf, ≤10MB
  │
  ▼
application/extract_ine_use_case.py — ExtractIneUseCase.execute()
  │
  ├─→ Verifica content_type:
  │     │
  │     ├─→ Si imagen/ → infra/ocr/tesseract_image_service.py
  │     │     → TesseractImageOCRService.extract_from_image()
  │     │     → PIL abre imagen → pytesseract.image_to_string(img, lang="spa+eng")
  │     │
  │     └─→ Si PDF → PyMuPDFOCRService.extract() (mismo flujo que póliza)
  │
  ├─→ infra/llm/ollama_document_extractor.py — OllamaDocumentExtractor.extract_ine()
  │     → Envía INE_PROMPT a Ollama API (qwen2.5:3b)
  │     → Extrae: nombre_completo, domicilio, rfc, numero_credencial
  │
  │     Post-procesamiento con regex:
  │       → _extract_curp_from_text(): CURP ([A-Z]{4}\d{6}[HM][A-Z]{2}[A-Z]{3}[A-Z0-9]{2})
  │       → _extract_sexo_from_text(): H/M
  │       → _extract_clave_elector_from_text(): 18 caracteres
  │       → _infer_sexo_from_curp(): posición 10 del CURP
  │       → _extract_fecha_from_curp(): posiciones 4-9 (YYMMDD)
  │       → _clean_curp(): corrige errores OCR comunes:
  │         O→0, I→1, S→5, Z→2, G→6, B→8, L→1
  │
  │     → Retorna IneData (8 campos)
  │
  └─→ infra/db/repository.py — save()
  │
  ▼
Retorna IneExtractedResponse
  { nombre_completo, curp, rfc, fecha_nacimiento, sexo, domicilio, clave_elector, numero_credencial }
```

### Flujo de validación cruzada

```
POST /ocr/extract-and-validate (póliza PDF + INE imagen/PDF)
  │
  ▼
presentation/routes.py
  → Recibe 2 archivos: poliza (PDF) + ine (imagen/PDF)
  │
  ▼
application/extract_and_validate_use_case.py — ExtractAndValidateUseCase.execute()
  │
  ├─→ Ejecuta ExtractPolizaUseCase.execute() → PolizaData
  │
  ├─→ Ejecuta ExtractIneUseCase.execute() → IneData
  │
  └─→ _cross_validate():
        → Compara poliza.nombre_asegurado vs ine.nombre_completo
        → Case-insensitive, stripped de espacios
        → Retorna nombre_match (bool)
  │
  ▼
Retorna ExtractAndValidateResponse
  { poliza: {...}, ine: {...}, validacion: { nombre_match: true/false } }
```

**Dependencias externas**:

| Componente | Tecnología | Detalles |
|------------|-----------|----------|
| PDF parsing | PyMuPDF (`fitz`) | Extracción de texto + imágenes + renderizado 400 DPI |
| OCR | Tesseract (`pytesseract`) | Idiomas: spa+eng, PSM mode 6 |
| LLM | Ollama + `qwen2.5:3b` | Extracción de campos estructurados |
| HTTP Client | `httpx` (async) | Timeout 60s para llamadas a Ollama |
| Base de datos | PostgreSQL | SQLAlchemy async (asyncpg) |

---

## Resumen comparativo

| Módulo | Modelo | Tipo | Entrada | Salida | API Principal |
|--------|--------|------|---------|--------|---------------|
| **EDA** | RF + SVM | Supervisado (clásico) | Imagenes 64x64 | Clase de daño | `run_pipeline.py` |
| **Supervised** | ResNet18 | Supervisado (deep learning) | Imagen JPG/PNG | Clase + severidad + confianza | `POST /supervised/predict` |
| **NoSupervised** | Autoencoder + K-Means | No supervisado | Imagen JPG/PNG | Cluster → tipo de daño | `POST /nosupervised/predict` |
| **NLP** | Whisper + qwen2.5:3b | STT + LLM | Audio español | Entidades de daño | `POST /nlp/transcribir` |
| **OCR** | PyMuPDF + Tesseract + Ollama | OCR + LLM | PDF/Imagen docs mexicanos | Datos estructurados póliza/INE | `POST /ocr/extract-poliza` |
