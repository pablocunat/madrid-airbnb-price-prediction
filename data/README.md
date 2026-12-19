# Entrenamiento local

Esta adaptación conserva el pipeline de scikit-learn y los hiperparámetros del TFM. Los modelos incluidos en `models/` siguen siendo los originales. Los experimentos nuevos se escriben en `artifacts/`, fuera del control de versiones.

## Probarlo sin datos ni GPU

Desde la raíz, en el entorno de Python 3.11 de la demo, ejecuta

```bash
python -m pip install -r requirements-training.txt
python -m src.training_pipeline
python -m src.training_pipeline --benchmark --segment private
```

El primer entrenamiento usa 600 filas ficticias generadas con semilla 42. Ajusta CatBoost para apartamentos y LightGBM para habitaciones. El segundo entrenamiento compara cinco modelos para habitaciones con la mediana de precio por distrito. Si un distrito no aparece en el entrenamiento, se usa la mediana del segmento. Elimina `--segment private` para comparar los dos segmentos. El modo opcional `--gpu` requiere soporte de GPU en los algoritmos de boosting y controladores compatibles.

Las métricas sintéticas solo permiten comprobar el funcionamiento. No son resultados del TFM.

## Con datos propios

```bash
python -m src.training_pipeline --data data/df_model_nlp_zero_shot.csv --benchmark
```

Se necesita un CSV **ya preprocesado**. El fichero de anuncios original de Kaggle requiere preparación previa. La entrada de entrenamiento contiene las siguientes columnas numéricas.

- Las 64 variables de `feature_cols` de [entire.json](../models/entire.json) y [private.json](../models/private.json), incluidas las cinco puntuaciones semánticas. Solo se reutilizan los nombres y su orden.
- `price`, precio por noche en euros.
- `room_type_Private room` y `room_type_Otros`, indicadores binarios. Ambos a cero representan apartamentos completos. Los anuncios de otros tipos se excluyen.

Se descartan filas incompletas en estas columnas. Para las categorías de referencia, Arganzuela y apartamento completo, el grupo correspondiente de indicadores se deja a cero. Las distancias calculadas por `add_distances` en [feature_engineering.py](../src/feature_engineering.py) pertenecen al experimento geográfico y no se añaden al modelo final.

## Validación y resultados

En el estudio original, el percentil 95 tras limitar los precios a 700 € dio 250 €. Aquí se declara ese límite antes de dividir, sin estimar percentiles sobre el conjunto de prueba. Puedes fijar otro umbral con `--price-cap`. Mantener el límite histórico permite comparar el mismo segmento, pero no aporta una validación independiente sobre otra fecha.

La partición es 80/20 por segmento. Cada uno de los cinco pliegues ajusta su propio escalador sobre 23 variables numéricas. El resto de columnas pasa sin modificar. El modelo aprende sobre `log1p(price)`. Se mide R² en escala logarítmica y se invierte la transformación para los errores en euros.

## Benchmark y ajuste de hiperparámetros

```bash
python -m src.training_pipeline --benchmark --tune --eda --plots
```

Por defecto, `--benchmark` compara configuraciones fijas. Con `--tune`, el pipeline usa `RandomizedSearchCV` para probar 15 configuraciones de cada modelo de árboles. En cada uno de los cinco pliegues externos se repite la búsqueda con cinco pliegues internos. Después se vuelve a ajustar sobre todo el entrenamiento. Para una prueba corta, añade `--segment private --n-iter 1`. La regresión lineal y la mediana se evalúan en las mismas particiones externas con parámetros fijos.

El criterio de ajuste y selección es el menor MAE en euros. Con `--metric r2` se maximiza el R² logarítmico. La columna `selected` de `metrics.csv` identifica el modelo de aprendizaje automático elegido por validación cruzada antes de evaluar el 20 % de prueba. La mediana sirve de referencia.

## Archivos generados

Los resultados se guardan en `artifacts/synthetic/` o `artifacts/local/`. Con `--tune` se usa la subcarpeta `tuned/`. Cada ejecución reemplaza los archivos del mismo nombre.

- `metrics.csv` y `log.txt` recogen métricas, tiempos y parámetros ajustados. El informe de errores por distrito corresponde al modelo seleccionado. Un sesgo positivo indica que el modelo subestima el precio.
- `--eda` genera resúmenes, correlaciones y precios por distrito solo con datos de entrenamiento. El percentil 95 del gráfico es descriptivo.
- `--plots` guarda gráficos PNG de validación, residuos e importancia de variables. Las importancias nativas usan métodos distintos y solo se interpretan dentro de cada modelo.
- Para mantener la arquitectura del TFM se exportan CatBoost para apartamentos y LightGBM para habitaciones, junto con su escalador y su importancia SHAP global, aunque otro modelo gane la comparación. Los JSON de entrenamiento carecen de los metadatos de interfaz y las huellas de la demo. Los resultados en CPU pueden diferir de los históricos en GPU.

## NLP opcional

Si ya tienes las puntuaciones de texto, omite este paso. Con un CSV preparado que incluya `description_es_v2` en español, puedes generar las cinco puntuaciones mediante mDeBERTa.

```bash
python -m pip install -r requirements-nlp.txt
python -m src.zero_shot_pipeline data/descripciones.csv
python -m src.training_pipeline --data artifacts/enriched.csv
```

La primera ejecución descarga el modelo de Hugging Face si no está en caché. La inferencia se realiza localmente. El script procesa hasta 1.000 caracteres por anuncio, omite textos de menos de 20 caracteres y conserva las demás columnas salvo `description_es_v2`. Revisa la procedencia de tus datos y mantén los CSV fuera de Git.
