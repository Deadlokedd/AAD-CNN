# Práctica Lab03: Clasificación de Género mediante CNN (`AAD-CNN`)

Implementación en PyTorch de la aplicación de clasificación de género humano (`0 = Men`, `1 = Women`) sobre imágenes faciales RGB (`200x200x3`) utilizando los conjuntos `Lab03-(Faces)` y `Lab03-(UTKFace)`.

---

## 1. Convención de etiquetas, entorno y reproducibilidad

- **Etiquetas de clase**:
  - `0 = Men` (masculino)
  - `1 = Women` (femenino)
  - En los nombres de archivo UTKFace (`[age]_[gender]_[race]_[date&time].jpg`), el segundo campo coincide exactamente con esta codificación.
- **Entorno de ejecución**: todos los entrenamientos y mediciones de tiempo se ejecutaron en **CPU** (`device = torch.device("cpu")`, `Intel Core i5-8365U @ 1.60GHz`, 4 núcleos / 8 hilos, `torch.set_num_threads(4)`, 7.6 GiB RAM).
- **Dependencias fijadas**: recogidas en [requirements.txt](requirements.txt) (`torch==2.14.1+cpu`, `torchvision==0.29.2+cpu`, `scikit-learn==1.7.2`, `numpy==2.2.6`, `pillow==12.3.0`, `matplotlib==3.10.9`, `pandas==2.3.3`).
- **Reproducibilidad**: `set_seed()` en [src/engine.py](src/engine.py) fija `random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all` (si se usa GPU), `cudnn.deterministic=True`, `cudnn.benchmark=False` y `torch.use_deterministic_algorithms(True, warn_only=True)`, complementado en [05_multiseed_validation.py](05_multiseed_validation.py) con `seed_worker` y `torch.Generator` en los `DataLoader`.

---

## 2. Estructura del proyecto

- [src/datasets.py](src/datasets.py): parseo de nombres UTKFace, carga de `Lab03-(Faces)` y `Lab03-(UTKFace)`, deduplicación por hash SHA256 (`deduplicate_by_hash`), verificación de disjunción por nombre y por SHA256 (`verify_disjoint_splits`), particionado estratificado y aumentación de datos (`RandomHorizontalFlip`, `RandomAffine`, `ColorJitter`).
- [src/models.py](src/models.py): definición de arquitecturas CNN para `200x200x3` -> `2` salidas.
- [src/engine.py](src/engine.py): bucle de entrenamiento y validación, guardado/restauración del **mejor checkpoint por accuracy de validación**, cálculo de `Accuracy`, `Precision`, `Recall`, `F1-score` (macro y por clase), matrices de confusión y gráficas.
- [02_gender_preselected_experiments.py](02_gender_preselected_experiments.py): ablaciones arquitectónicas y de regularización sobre `Lab03-(Faces)`.
- [03_gender_utkface_scaling.py](03_gender_utkface_scaling.py): experimentos de escalado (`4,000` y `19,409` imágenes de entrenamiento).
- [04_evaluate_and_report.py](04_evaluate_and_report.py): evaluación detallada sobre los tests disjuntos (incluyendo filtrado estricto por hash SHA256) y análisis por grupos de edad.
- [05_multiseed_validation.py](05_multiseed_validation.py): validación multi-semilla (`seeds = [42, 43, 44]`) con particiones deduplicadas por SHA256 y reporte de media ± desviación estándar.
- [infer.py](infer.py): aplicación CLI de inferencia sobre imagen o carpeta, con manejo de errores por archivo (`UnidentifiedImageError`, `OSError`, `ValueError`) para continuar ante archivos dañados o no soportados.

---

## 3. Arquitecturas CNN implementadas

| Modelo | Capas convolucionales (`Conv -> BN -> ReLU -> Pool`) | Cabeza clasificadora (MLP) | Parámetros | Nota de diseño |
| :--- | :--- | :--- | ---: | :--- |
| `TemplateGenderCNN` | 3 etapas: `3->16 (3x3, Pool2)`, `16->32 (3x3, Pool2)`, `32->64 (3x3)` | `Flatten(64x50x50)` -> `Linear(160000, 2)` | 343,698 | Adaptación funcional de la plantilla de 3 etapas a `200x200x3`. Mantiene `BatchNorm` en convoluciones, pero concentra `160,000` entradas en la capa lineal sin `Dropout` ni capa oculta MLP. |
| `BiggerKernelDecimationCNN` | 3 etapas: `3->16 (5x5, Pool4)`, `16->32 (5x5, Pool4)`, `32->64 (3x3, Pool2)` | `Flatten(64x6x6)` -> `Dropout(0.3)` -> `Linear(2304, 2)` | 37,266 | Kernels iniciales mayores (`5x5`) y decimación agresiva (`Pool 4x4`), reduciendo casi 10× los parámetros respecto a la plantilla. |
| `OptimizedGenderCNN` | 5 etapas (`5x5` en las 2 primeras, `3x3` en el resto, `Pool2` en todas): `3->8->16->32->64->128` | `Flatten(128x6x6)` -> `Dropout(0.4)` -> `Linear(4608, 128)` -> `ReLU` -> `Dropout(0.4)` -> `Linear(128, 2)` | 691,274 | Menos filtros iniciales (`8`), más etapas convolucionales y capa oculta MLP adicional. |
| `FastDeepGenderCNN` | 5 etapas: `3->16 (5x5 stride=2, Pool2)`, `16->32 (3x3, Pool2)`, `32->64 (2×3x3, Pool2)`, `64->128 (2×3x3, Pool2)`, `128->256 (3x3)` -> `AdaptiveAvgPool(2x2)` | `Flatten(256x2x2)` -> `Dropout` -> `Linear(1024, 128)` -> `ReLU` -> `Dropout` -> `Linear(128, 2)` | 710,034 | Decimación temprana `4×` (`200 -> 50`) en etapa 1 con pocos filtros iniciales (`16`), bloques dobles `3x3` en capas profundas y cabeza MLP de 2 capas. |

---

## 4. Auditoría del dataset, particiones y deduplicación

### Verificación de integridad de `UTKFace` (`23,705` imágenes válidas)

El repositorio incluye `23,708` archivos en `files/Lab03-(UTKFace)/UTKFace`: **23,705** cumplen el formato `[age]_[gender]_[race]_[date&time].jpg` (`200x200` RGB, 0 corruptas) y **3** se excluyen automáticamente por faltarles el campo de raza (`39_1_20170116174525125.jpg.chip.jpg`, `61_1_20170109142408075.jpg.chip.jpg`, `61_1_20170109150557335.jpg.chip.jpg`). Comando de comprobación:

```bash
.venv/bin/python -c "
from src.datasets import load_preselected_faces, load_utkface_records, verify_image_integrity
print('Preselected Faces:', verify_image_integrity(load_preselected_faces('files/Lab03-(Faces)/Faces')))
print('Valid UTKFace:', verify_image_integrity(load_utkface_records('files/Lab03-(UTKFace)/UTKFace')))
"
```

Además, `make_face_transforms(image_size=200)` aplica siempre `transforms.Resize((image_size, image_size))` para garantizar un tamaño homogéneo de lote incluso ante imágenes externas con otra resolución.

### Construcción de particiones en experimentos `02` y `03` (`seed=42`)

Todas las 737 imágenes de `Lab03-(Faces)` (`309` hombres 18–21 años, `428` mujeres 18–20 años) están presentes en `Lab03-(UTKFace)`:

1. De `Lab03-(Faces)` (`737`) se extrae primero un **20% estratificado** como `faces_test` (`148` imágenes). El **80% restante** (`589`) se divide estratificadamente en **75% `faces_train` (`441`)** y **25% `faces_val` (`148`)**.
2. De `UTKFace` se eliminan por **nombre de archivo** las `737` imágenes de `Lab03-(Faces)` (`22,968` restantes) y se extraen `2,000` imágenes estratificadas para `utk_test`.
3. Del remanente (`20,968` imágenes no pertenecientes a `Faces`, excluyendo `faces_val`, `faces_test` y `utk_test`) se extraen primero `2,000` imágenes estratificadas como `utk_val`, quedando `18,968` muestras de entrenamiento extra (`utk_train_extra`).
4. **Particiones de escalado**:
   - `utk_train_4k` (`4,000`): `faces_train` (`441`) + `3,559` muestras estratificadas tomadas de `utk_train_extra` (disjunto de `utk_val`, `utk_test`, `faces_val` y `faces_test`).
   - `utk_train_full` (`19,409`): `faces_train` (`441`) + las `18,968` imágenes de `utk_train_extra`.

### Auditoría por hash de contenido (SHA256)

La deduplicación inicial en los scripts `02` y `03` se realizó por **nombre de archivo**. Una comprobación posterior por **hash SHA256** de archivo detectó que el dataset público UTKFace contiene algunas imágenes idénticas en bytes bajo nombres de archivo distintos (p. ej. `50` duplicados exactos entre `utk_train_extra` y `utk_test`, y `6` dentro de `Lab03-(Faces)`). Para garantizar rigor completo:
- En [04_evaluate_and_report.py](04_evaluate_and_report.py) se evaluó también `03c_fastdeep_full_19k` tras eliminar de los tests cualquier imagen cuyo SHA256 apareciese en train o val, **y asegurando además disjunción mutua por SHA256 entre ambos tests limpios** mediante `verify_disjoint_splits(..., check_hash=True)` (`141/148` en `clean_faces_test` y `1,945/2,000` en `clean_utk_test`), confirmando que el rendimiento se mantiene prácticamente idéntico (**94.33%** y **92.08%**).
- En [05_multiseed_validation.py](05_multiseed_validation.py) se activó `dedup_by_hash=True` antes de partir los datos y se verificó `verify_disjoint_splits(..., check_hash=True)` en las 3 semillas (`0` solapamientos por nombre y `0` por SHA256).

---

## 5. Resultados experimentales

> **Nota sobre métricas**: `Final Train Acc` corresponde a la última época de entrenamiento; `Best Val Acc`, `Faces Test` y `UTK Test` se evalúan siempre sobre el **mejor checkpoint de validación** restaurado al finalizar el entrenamiento.

### 5.1. Experimentos con partición `seed=42` (`02` y `03`)

| Experimento | Train | Épocas | Tiempo CPU | Final Train Acc | Best Val Acc | Faces Test Acc (n=148) | Faces Test F1 | UTK Test Acc (n=2,000) | UTK Test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `02a_template_sgd` | 441 | 15 | 120.7s | 97.51% | 87.16% (ep 13) | 84.46% | 0.8375 | 74.45% | 0.7445 |
| `02b_bigger_kernel_pool4` | 441 | 20 | 99.9s | 100.00% | 93.24% (ep 7) | 86.49% | 0.8591 | 78.30% | 0.7829 |
| `02c_optimized_5stage_noaug` | 441 | 25 | 126.5s | 100.00% | 89.86% (ep 18) | 83.78% | 0.8318 | 76.45% | 0.7643 |
| `02d_optimized_5stage_aug` | 441 | 30 | 179.0s | 90.25% | 92.57% (ep 19) | 81.76% | 0.8040 | 73.30% | 0.7323 |
| `03a_template_4k` | 4,000 | 10 | 724.9s (72.5s/ep) | 99.85% | 85.70% (ep 5) | 81.76% | 0.8080 | 84.65% | 0.8460 |
| `03b_fastdeep_4k` | 4,000 | 15 | 630.0s (42.0s/ep) | 92.67% | 88.35% (ep 15) | **93.24%** | **0.9291** | 87.65% | 0.8761 |
| `03c_fastdeep_full_19k` | 19,409 | 14 | 2447.9s (174.9s/ep) | 93.69% | **92.10%** (ep 11) | **94.59%** | **0.9433** | **92.15%** | **0.9213** |

*(Tiempo medido en CPU incluyendo lectura de disco/DataLoader, aumentación cuando aplica y validación en cada época).*

### 5.2. Evaluación detallada del mejor modelo (`03c_fastdeep_full_19k`)

- **Test disjunto `Faces` (`n=148`)**: Accuracy **94.59%** | Precision macro `0.9574` | Recall macro `0.9355` | F1 macro `0.9433` (`Men`: P `1.0000`, R `0.8710`, F1 `0.9310`, `n=62`; `Women`: P `0.9149`, R `1.0000`, F1 `0.9556`, `n=86`).
  - **Subconjunto estrictamente disjunto por SHA256 (`n=141`)**: Accuracy **94.33%** | F1 macro **0.9395**.
- **Test disjunto `UTKFace` (`n=2,000`)**: Accuracy **92.15%** | Precision macro `0.9211` | Recall macro `0.9217` | F1 macro `0.9213` (`Men`: P `0.9315`, R `0.9183`, F1 `0.9248`, `n=1,052`; `Women`: P `0.9107`, R `0.9251`, F1 `0.9178`, `n=948`).
  - **Subconjunto estrictamente disjunto por SHA256 (`n=1,945`)**: Accuracy **92.08%** | F1 macro **0.9207**.
- **Desglose por edad en `UTKFace` Test (`n=2,000`)**:
  - `0–5` (Infantes, `n=227`): `66.08%`
  - `6–17` (Jóvenes, `n=138`): `80.43%`
  - `18–30` (Adultos jóvenes, `n=625`): **96.96%**
  - `31–60` (Adultos, `n=777`): **97.81%**
  - `61+` (Mayores, `n=233`): **92.70%**

### 5.3. Repeticiones multi-semilla con particiones re-muestreadas (`05_multiseed_validation.py`)

Resultados sobre **3 repeticiones multi-semilla (`seeds = 42, 43, 44`)** con **particiones estratificadas re-muestreadas** del mismo dataset tras deduplicación previa por SHA256 (`faces_train=438`, `faces_val=146`, `faces_test=147`, `utk_val=2,000`, `utk_test=2,000`; verificación explícita en cada semilla de 0 solapamientos por nombre y por SHA256 entre train/val/test). Estas repeticiones miden sensibilidad a la semilla y al re-muestreado del split (no equivalen a tres conjuntos externos independientes). El entrenamiento completo de `19k` (`03c`) se ejecutó con 1 semilla (`seed=42`) por su coste en CPU (~41 min):

| Configuración | Faces Test Acc (mean ± std) | Faces Test F1 (mean ± std) | UTK Test Acc (mean ± std) | UTK Test F1 (mean ± std) |
| :--- | ---: | ---: | ---: | ---: |
| `Template (Faces)` (`n_train=438`) | 83.90% ± 3.49% | 0.8351 ± 0.0345 | 72.18% ± 1.70% | 0.7201 ± 0.0177 |
| `BiggerKernelPool4 (Faces)` (`n_train=438`) | 88.89% ± 3.93% | 0.8849 ± 0.0409 | 78.25% ± 2.28% | 0.7819 ± 0.0232 |
| `FastDeep (Faces)` (`n_train=438`) | 86.62% ± 2.83% | 0.8624 ± 0.0280 | 76.23% ± 2.76% | 0.7614 ± 0.0292 |
| `FastDeep (4k UTKFace)` (`n_train=4,000`) | **91.84% ± 2.97%** | **0.9159 ± 0.0302** | **88.50% ± 0.13%** | **0.8846 ± 0.0013** |

Con `4,000` muestras se reduce drásticamente la desviación en `UTKFace Test` (`±0.13%`), pero el promedio en `UTKFace` (`88.50%`) aún queda por debajo del `91%`. En la ejecución observada sobre el conjunto completo de entrenamiento (`19,409` muestras, `seed=42`), `03c_fastdeep_full_19k` sí supera el `91%` en ambos conjuntos de test (`94.59%` en `Faces` / `94.33%` limpio por SHA256 y `92.15%` en `UTKFace` / `92.08%` limpio por SHA256), aunque confirmar esa estabilidad promedio a escala `19k` requeriría repetir también ese entrenamiento con múltiples semillas.

---

## 6. Ejecución e inferencia

```bash
# Crear entorno virtual e instalar dependencias (requirements.txt incluye el índice CPU de PyTorch)
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# Experimentos sobre el conjunto preseleccionado Lab03-(Faces)
.venv/bin/python 02_gender_preselected_experiments.py

# Escalado en UTKFace (4k y conjunto completo 19,409)
.venv/bin/python 03_gender_utkface_scaling.py --stage all

# Evaluación final (incluyendo verificación estricta por SHA256)
.venv/bin/python 04_evaluate_and_report.py

# Repeticiones multi-semilla (3 semillas, particiones SHA256-disjuntas)
.venv/bin/python 05_multiseed_validation.py

# Inferencia CLI sobre una imagen o directorio
.venv/bin/python infer.py ruta/a/imagen_o_carpeta
```
