# Entrenamiento local

Esta adaptación conserva el pipeline de scikit-learn y los hiperparámetros del TFM. Los modelos incluidos en `models/` siguen siendo los originales. Los experimentos nuevos se escriben en `artifacts/`, fuera del control de versiones.

## Probarlo sin datos ni GPU

Desde la raíz, en el entorno de Python 3.11 de la demo, ejecuta

```bash
python -m pip install -r requirements-training.txt
python -m src.training_pipeline
python -m src.training_pipeline --benchmark --segment private
```

El primer entrenamiento usa 600 filas ficticias generadas con semilla 42. Ajusta CatBoost para apartamentos y LightGBM para habitaciones. El segundo comando añade regresión lineal, Random Forest y XGBoost al comparar los cinco modelos para habitaciones. Elimina `--segment private` para comparar los dos segmentos. El modo opcional `--gpu` requiere soporte de GPU en los algoritmos de boosting y controladores compatibles.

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

El informe `metrics.csv` compara las configuraciones fijas. El modelo exportado por segmento es el elegido en el TFM, sin utilizar el error de prueba para elegirlo de nuevo. El entrenamiento en CPU puede producir cifras distintas a la ejecución histórica en GPU.

En `artifacts/synthetic/` o `artifacts/local/` se generan las métricas, árboles nativos, parámetros del escalador e importancia SHAP global. Cada ejecución reemplaza los resultados homónimos. Los JSON de entrenamiento no incluyen los metadatos de interfaz ni las huellas de la demo.

## NLP opcional

Si ya tienes las puntuaciones de texto, omite este paso. Con un CSV preparado que incluya `description_es_v2` en español, puedes generar las cinco puntuaciones mediante mDeBERTa.

```bash
python -m pip install -r requirements-nlp.txt
python -m src.zero_shot_pipeline data/descripciones.csv
python -m src.training_pipeline --data artifacts/enriched.csv
```

La primera ejecución descarga el modelo de Hugging Face si no está en caché. La inferencia se realiza localmente. El script procesa hasta 1.000 caracteres por anuncio, omite textos de menos de 20 caracteres y conserva las demás columnas salvo `description_es_v2`. Revisa la procedencia de tus datos y mantén los CSV fuera de Git.
