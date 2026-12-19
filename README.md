# 🏠 Madrid Airbnb Price Prediction

### Business Analytics · Data Engineering · Machine Learning · Artificial Intelligence

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/HuggingFace-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

Proyecto desarrollado conjuntamente por **Pablo Cuñat y Sara El Bachouti** como Trabajo Fin de Máster (TFM) del **Máster en Business Analytics e Inteligencia de Negocios**.

El objetivo del proyecto es estimar el precio por noche de alojamientos de Airbnb en Madrid mediante diferentes técnicas de Machine Learning, combinando datos estructurados, información geográfica y características semánticas extraídas de las descripciones de los alojamientos mediante Inteligencia Artificial.

Durante el desarrollo del proyecto trabajamos en las distintas etapas de un problema de ciencia de datos, desde la extracción, limpieza y transformación de los datos hasta el entrenamiento, evaluación e interpretación de modelos predictivos.

Como resultado final, desarrollamos una aplicación interactiva en Streamlit que permite realizar predicciones y analizar qué características influyen en las estimaciones de precio.

---

## 🖥️ Aplicación

![Madrid Airbnb Price Prediction](reports/demo.png)

La aplicación permite introducir las características de un alojamiento, seleccionar su ubicación y obtener una estimación del precio por noche, junto con una explicación de los factores que han influido en la predicción.

Los modelos utilizan datos históricos correspondientes a abril de 2021.

## 📊 Project Overview

| Indicador | Resultado |
|---|---:|
| Registros originales | 19.618 |
| Registros procesados | 19.293 |
| Variables predictivas finales | 64 |
| Distritos analizados | 21 |
| Variables generadas mediante NLP | 5 |
| Algoritmos comparados en el benchmark final | 5 |
| Modelos especializados finales | 2 |
| Observaciones de test | 3.337 |
| Estrategia de validación | 5-Fold Cross Validation |
| Interpretabilidad | SHAP |

## 📑 Índice

- [Objetivos del proyecto](#1-objetivos-del-proyecto)
- [Tecnologías utilizadas](#2-tecnologías-utilizadas)
- [Arquitectura y flujo de trabajo](#3-arquitectura-y-flujo-de-trabajo)
- [Data Engineering y preparación de datos](#4-data-engineering-y-preparación-de-datos)
- [Inteligencia Artificial y NLP](#5-inteligencia-artificial-y-nlp)
- [Machine Learning y Training Pipeline](#6-machine-learning-y-training-pipeline)
- [Evaluación y selección de modelos](#7-evaluación-y-selección-de-modelos)
- [Explainable AI e interpretabilidad](#8-explainable-ai-e-interpretabilidad)
- [Análisis de errores](#9-análisis-de-errores)
- [Aplicación Streamlit](#10-aplicación-streamlit)
- [Estructura del repositorio](#11-estructura-del-repositorio)
- [Instalación y ejecución](#12-instalación-y-ejecución)
- [Principales aprendizajes](#13-principales-aprendizajes)
- [Limitaciones y futuras mejoras](#14-limitaciones-y-futuras-mejoras)
- [Fuentes de datos](#15-fuentes-de-datos)
- [Autores y agradecimientos](#16-autores-y-agradecimientos)

---

## 1. Objetivos del proyecto

La determinación del precio de un alojamiento turístico depende de múltiples factores relacionados con su ubicación, capacidad, características físicas, reputación y posicionamiento comercial.

Desde una perspectiva de Business Analytics, el proyecto busca estudiar cómo utilizar los datos para comprender estas relaciones y proporcionar información que pueda servir de apoyo a la toma de decisiones.

Las principales preguntas que planteamos durante la investigación fueron las siguientes.

- ¿Qué características tienen mayor influencia en el precio de un alojamiento?
- ¿Qué importancia tiene la ubicación geográfica?
- ¿Podemos obtener información útil de las descripciones mediante modelos de Inteligencia Artificial?
- ¿Existen diferencias relevantes entre apartamentos completos y habitaciones privadas?
- ¿Qué algoritmos ofrecen un mejor equilibrio entre precisión y capacidad de generalización?
- ¿Cómo podemos interpretar las predicciones de los modelos?
- ¿Qué limitaciones encontramos al trasladar un modelo predictivo a una aplicación interactiva?

---

## 2. Tecnologías utilizadas

Las siguientes tecnologías se utilizaron durante las diferentes fases de investigación, experimentación y desarrollo del proyecto.

| Área | Tecnologías |
|---|---|
| **Lenguaje de programación** | Python |
| **Data Engineering** | Pandas, NumPy, CSV, JSON |
| **Análisis estadístico** | Statsmodels, VIF |
| **Machine Learning** | Scikit-learn |
| **Gradient Boosting** | XGBoost, CatBoost, LightGBM |
| **Inteligencia Artificial** | PyTorch, Hugging Face Transformers |
| **Natural Language Processing** | mDeBERTa, Zero-Shot Classification |
| **Aprendizaje no supervisado** | K-Means, PCA |
| **Optimización de hiperparámetros** | GridSearchCV, RandomizedSearchCV |
| **Aceleración por GPU** | CUDA, OpenCL |
| **Visualización** | Matplotlib, Seaborn |
| **Análisis geográfico** | Geopy, Folium |
| **Explainable AI** | SHAP |
| **Aplicación interactiva** | Streamlit |
| **Testing e integración continua** | Pytest, Ruff, GitHub Actions |
| **Control de versiones** | Git, GitHub |

---

## 3. Arquitectura y flujo de trabajo

El proyecto se desarrolló de forma incremental, comenzando con modelos sencillos de regresión e incorporando progresivamente nuevas variables, técnicas de procesamiento de datos y algoritmos más complejos.

```mermaid
flowchart TD
    A[(Airbnb Dataset)] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Feature Engineering]

    D --> E[Structured Data]
    D --> F[Geospatial Data]
    D --> G[Text Descriptions]

    G --> H[Text Preprocessing]
    H --> I[Transformer mDeBERTa]
    I --> J[Zero-Shot Classification]

    E --> K[(Enriched Dataset)]
    F --> K
    J --> K

    K --> L[Training Pipeline]

    L --> M[Cross Validation]
    M --> N[Model Benchmark]

    N --> O[CatBoost]
    N --> P[LightGBM]

    O --> Q[SHAP Analysis]
    P --> Q

    Q --> R[Model Export]
    R --> S[Streamlit Application]

    style I fill:#fef3c7,stroke:#d97706,color:#111827
    style J fill:#fef3c7,stroke:#d97706,color:#111827
    style K fill:#dbeafe,stroke:#2563eb,color:#111827
    style L fill:#ede9fe,stroke:#7c3aed,color:#111827
    style O fill:#dcfce7,stroke:#16a34a,color:#111827
    style P fill:#dcfce7,stroke:#16a34a,color:#111827
    style S fill:#fee2e2,stroke:#dc2626,color:#111827
```

El diagrama representa las principales etapas del TFM, incluyendo las diferentes líneas de experimentación.

Este repositorio público contiene la versión preparada para ejecutar la aplicación, los modelos finales, los parámetros de preprocesamiento, los resultados de evaluación y las pruebas automatizadas.

---

## 4. Data Engineering y preparación de datos

### 4.1. Extracción de datos

El proyecto parte de un conjunto de datos reales de alojamientos turísticos de Madrid obtenido a través de Kaggle y generado originalmente por Inside Airbnb.

| Característica | Descripción |
|---|---|
| Dataset | Madrid Airbnb Data |
| Fuente original | Inside Airbnb |
| Distribución | Kaggle |
| Fecha de referencia | 13 de abril de 2021 |
| Localización | Madrid, España |
| Registros originales | 19.618 |
| Registros procesados | 19.293 |
| Variable objetivo | `price` |

El conjunto de datos contiene información sobre alojamientos, anfitriones, precios, disponibilidad, valoraciones, ubicación y descripciones.

### 4.2. Data Cleaning & Transformation

Una parte importante del trabajo consistió en preparar los datos antes de comenzar el entrenamiento de los modelos.

Durante esta fase realizamos diferentes tareas.

- Análisis de la estructura y calidad del dataset.
- Tratamiento de valores ausentes.
- Conversión de tipos de datos.
- Normalización de formatos monetarios.
- Análisis de distribuciones y valores extremos.
- Transformación de variables booleanas.
- Codificación de variables categóricas mediante One-Hot Encoding.
- Limpieza y procesamiento de descripciones.
- Generación de conjuntos de datos intermedios para las diferentes fases de experimentación.

### 4.3. Feature Engineering

A partir de la información original generamos nuevas variables con el objetivo de representar características relevantes de los alojamientos y sus anfitriones.

| Variable | Descripción |
|---|---|
| `host_years` | Antigüedad del anfitrión |
| `n_amenities` | Número de comodidades disponibles |
| `n_host_verifications` | Número de verificaciones del anfitrión |
| `bathrooms_num` | Número de baños |
| `private_bath` | Disponibilidad de baño privado |
| `has_reviews` | Existencia de valoraciones |
| `score_lujo` | Puntuación semántica relacionada con el lujo |
| `score_economico` | Puntuación semántica relacionada con el posicionamiento económico |
| `score_ideal_para_familias` | Orientación del alojamiento a familias |
| `score_viaje_de_negocios` | Orientación a viajes de negocios |
| `score_ubicacion_centrica` | Percepción de ubicación céntrica en la descripción |

Estas transformaciones permitieron integrar información de diferentes formatos dentro de un mismo conjunto de datos preparado para el entrenamiento de modelos de Machine Learning.

### 4.4. Geospatial Feature Engineering

Durante la investigación también exploramos la influencia de la ubicación geográfica sobre el precio de los alojamientos.

Para ello experimentamos con variables de distancia respecto a diferentes puntos de interés de Madrid.

- Puerta del Sol.
- Gran Vía.
- Estación de Atocha.
- Aeropuerto Adolfo Suárez Madrid-Barajas.
- IFEMA.
- Estadio Santiago Bernabéu.

También analizamos las coordenadas geográficas y la distribución de los alojamientos entre los 21 distritos de Madrid.

Los modelos seleccionados finalmente utilizan latitud, longitud y variables categóricas de distrito. Las distancias a puntos de interés formaron parte de la experimentación previa.

---

## 5. Inteligencia Artificial y NLP

### 5.1. Extracción de información de datos no estructurados

Una de las partes más interesantes del proyecto fue investigar cómo aprovechar las descripciones de los alojamientos mediante técnicas de procesamiento del lenguaje natural.

Las descripciones contienen información comercial y contextual que resulta difícil representar mediante las variables tradicionales del dataset.

Por ejemplo, dos apartamentos con características físicas similares pueden anunciarse de forma muy diferente dependiendo del público al que están dirigidos, los servicios que ofrecen o la percepción que el anfitrión quiere transmitir.

Para explorar esta información utilizamos **Zero-Shot Classification**, una técnica que permite clasificar textos utilizando categorías definidas previamente sin necesidad de entrenar un clasificador específico con ejemplos etiquetados de nuestro dataset.

### 5.2. Modelo Transformer

Utilizamos el siguiente modelo preentrenado de Hugging Face.

**[MoritzLaurer/mDeBERTa-v3-base-mnli-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)**

El procesamiento se implementó mediante Hugging Face Transformers y PyTorch.

Entre las características del proceso se encuentran el procesamiento de textos en diferentes idiomas, la limpieza y traducción de descripciones, la clasificación multietiqueta, la inferencia acelerada mediante GPU, el procesamiento por lotes (*batch processing*) y el guardado progresivo de resultados.

### 5.3. Pipeline de procesamiento NLP

```mermaid
flowchart LR
    A[Raw Text] --> B[Text Cleaning]
    B --> C[Language Processing]
    C --> D[Translation]
    D --> E[mDeBERTa]
    E --> F[Zero-Shot Classification]
    F --> G[Semantic Features]

    style E fill:#fef3c7,stroke:#d97706,color:#111827
    style F fill:#ede9fe,stroke:#7c3aed,color:#111827
    style G fill:#dcfce7,stroke:#16a34a,color:#111827
```

### 5.4. Ejemplo de funcionamiento

Consideremos la siguiente descripción ficticia.

> Moderno apartamento de lujo situado en pleno centro de Madrid, completamente equipado y perfecto para viajes de negocios.

El modelo permite obtener una puntuación para cada una de las categorías seleccionadas.

| Categoría | Ejemplo de puntuación |
|---|---:|
| Lujo | 0.94 |
| Económico | 0.08 |
| Ideal para familias | 0.32 |
| Viaje de negocios | 0.89 |
| Ubicación céntrica | 0.97 |

*Los valores anteriores son ilustrativos.*

La clasificación multietiqueta permite que un mismo alojamiento presente simultáneamente varias características semánticas.

### 5.5. Ejemplo simplificado de implementación

```python
from transformers import pipeline

classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    device=0
)

labels = [
    "lujo",
    "económico",
    "ideal para familias",
    "viaje de negocios",
    "ubicación céntrica"
]

results = classifier(
    descriptions,
    candidate_labels=labels,
    multi_label=True,
    batch_size=32
)
```

Las puntuaciones obtenidas se incorporaron al dataset como cinco variables numéricas adicionales para el entrenamiento de los modelos de regresión.

Uno de los resultados interesantes fue que `score_economico` apareció entre las diez características con mayor importancia global según SHAP en el modelo final de apartamentos completos.

Para cuantificar la mejora predictiva atribuible a estas variables sería necesario realizar una comparación controlada entre modelos equivalentes con y sin información NLP.

> El procesamiento NLP se realizó durante la preparación del dataset de entrenamiento. La aplicación pública utiliza las medias de estas puntuaciones por segmento para simplificar la inferencia y evitar la necesidad de ejecutar el Transformer localmente.

---

## 6. Machine Learning y Training Pipeline

### 6.1. Experimentación con diferentes algoritmos

Comenzamos utilizando modelos de regresión lineal para establecer una referencia inicial y comprender las relaciones existentes entre las variables y el precio.

Posteriormente incorporamos algoritmos capaces de capturar relaciones no lineales e interacciones entre características.

| Algoritmo | Objetivo |
|---|---|
| Linear Regression | Establecer un modelo baseline |
| Random Forest | Capturar relaciones no lineales |
| XGBoost | Explorar técnicas de Gradient Boosting |
| LightGBM | Evaluar eficiencia computacional y generalización |
| CatBoost | Evaluar rendimiento y estabilidad |

Durante la investigación también realizamos experimentos con técnicas de aprendizaje no supervisado mediante K-Means y PCA para analizar posibles agrupaciones de alojamientos.

### 6.2. Construcción del pipeline de entrenamiento

**[Ver el pipeline en Python](src/training_pipeline.py)** · [Comparativa de modelos](src/model_benchmark.py) · [Clasificación de texto](src/zero_shot_pipeline.py)

Para comparar los cinco modelos con la mediana por distrito en CPU, instala las [dependencias de entrenamiento](requirements-training.txt) y ejecuta el benchmark con datos sintéticos.

```bash
python -m src.training_pipeline --benchmark --eda --plots
```

Añade `--tune` para probar los [hiperparámetros del TFM](src/hyperparameter_tuning.py) con validación cruzada anidada. La [guía de entrenamiento](data/README.md) explica cómo usar un CSV propio e interpretar los resultados.

Uno de los aprendizajes más importantes del TFM fue aprender a estructurar correctamente el proceso de entrenamiento y evaluación de los modelos.

Con la orientación de nuestra tutora, trabajamos en la construcción de un pipeline utilizando las herramientas de Scikit-learn, con el objetivo de aplicar las transformaciones de manera consistente, reducir la duplicación de código y facilitar la comparación entre diferentes algoritmos.

Para ello utilizamos principalmente los siguientes componentes.

| Componente | Función |
|---|---|
| `Pipeline` | Encadenar las etapas de preprocesamiento y entrenamiento |
| `ColumnTransformer` | Aplicar diferentes transformaciones según el tipo de variable |
| `StandardScaler` | Estandarizar las variables numéricas |
| `train_test_split` | Separar los datos de entrenamiento y prueba |
| `KFold` | Generar las particiones de validación cruzada |
| `cross_validate` | Evaluar el rendimiento del pipeline |
| `GridSearchCV` | Explorar combinaciones de hiperparámetros |
| `RandomizedSearchCV` | Realizar búsquedas aleatorias de hiperparámetros |

### 6.3. Arquitectura del Training Pipeline

```mermaid
flowchart TD
    A[(Prepared Dataset)] --> B[Train / Test Split]

    B --> C[Training Set 80%]
    B --> D[Test Set 20%]

    C --> E[5-Fold Cross Validation]

    subgraph Pipeline
        F[ColumnTransformer]
        F --> G[Numerical Features]
        F --> H[Binary Features]
        F --> I[One-Hot Encoded Features]

        G --> J[StandardScaler]
        J --> K[ML Model]
        H --> K
        I --> K
    end

    E --> F
    K --> L[Validation Metrics]
    L --> M[Model Selection]
    M --> N[Final Training]

    N --> O[Final Evaluation]
    D --> O

    style E fill:#ede9fe,stroke:#7c3aed,color:#111827
    style F fill:#dbeafe,stroke:#2563eb,color:#111827
    style M fill:#fef3c7,stroke:#d97706,color:#111827
    style O fill:#dcfce7,stroke:#16a34a,color:#111827
```

### 6.4. Ejemplo de implementación del pipeline

El siguiente fragmento muestra una versión simplificada del pipeline utilizado durante el entrenamiento de CatBoost.

```python
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate
)

from catboost import CatBoostRegressor

# Target transformation
y = np.log1p(df_clean["price"])
X = df_clean[all_features]

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Feature preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("bin", "passthrough", binary_features),
        ("nbh", "passthrough", neighbourhood_features),
        ("pty", "passthrough", property_features),
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

# Model configuration
model = CatBoostRegressor(
    iterations=600,
    depth=6,
    learning_rate=0.03,
    l2_leaf_reg=5,
    random_state=42,
    verbose=0
)

# Training pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Cross validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = cross_validate(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="r2",
    return_train_score=True
)

# Final training
pipeline.fit(X_train, y_train)

# Test predictions
predictions_log = pipeline.predict(X_test)

# Convert predictions back to euros
predictions_eur = np.expm1(predictions_log)
```

Esta estructura nos permitió reutilizar el mismo proceso de preprocesamiento con diferentes algoritmos y comparar sus resultados bajo condiciones similares.

Al incluir `StandardScaler` dentro del pipeline, los parámetros de estandarización se calculan utilizando únicamente los datos de entrenamiento correspondientes a cada partición de la validación cruzada.

Esto ayuda a prevenir problemas de *data leakage* durante esta etapa del preprocesamiento.

### 6.5. Cross Validation

Una única división entre entrenamiento y test puede producir resultados diferentes dependiendo de las observaciones seleccionadas.

Por ello utilizamos una estrategia de validación cruzada con cinco particiones sobre el conjunto de entrenamiento.

```text
              Fold 1   Fold 2   Fold 3   Fold 4   Fold 5

Iteration 1    VALID    TRAIN    TRAIN    TRAIN    TRAIN
Iteration 2    TRAIN    VALID    TRAIN    TRAIN    TRAIN
Iteration 3    TRAIN    TRAIN    VALID    TRAIN    TRAIN
Iteration 4    TRAIN    TRAIN    TRAIN    VALID    TRAIN
Iteration 5    TRAIN    TRAIN    TRAIN    TRAIN    VALID
```

Esta metodología nos permitió analizar el rendimiento medio de cada modelo, la variabilidad entre particiones, las diferencias entre entrenamiento y validación, los posibles problemas de sobreajuste y el comportamiento de diferentes configuraciones de hiperparámetros.

### 6.6. Transformación de la variable objetivo

Debido a la distribución asimétrica de los precios, aplicamos una transformación logarítmica mediante `np.log1p()`.

$$
y = \log(1 + price)
$$

Una vez obtenidas las predicciones, utilizamos `np.expm1()` para recuperar la escala monetaria original.

$$
\widehat{price} = e^{\hat{y}} - 1
$$

De esta forma pudimos entrenar los modelos sobre la variable transformada y comunicar los errores en euros por noche.

---

## 7. Evaluación y selección de modelos

Debido a las diferencias existentes entre apartamentos completos y habitaciones privadas, decidimos entrenar modelos especializados para cada tipo de alojamiento.

Para evaluar los resultados utilizamos las siguientes métricas.

| Métrica | Descripción |
|---|---|
| **R²** | Coeficiente de determinación |
| **MAE** | Error absoluto medio |
| **RMSE** | Raíz del error cuadrático medio |
| **MAPE** | Error porcentual absoluto medio |
| **Overfit Gap** | Diferencia entre el rendimiento medio de entrenamiento y validación |

### 7.1. Apartamentos completos

| Modelo | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Linear Regression | 0.359 | 0.378 | 26.5 € | 38.5 € |
| Random Forest | 0.446 | 0.456 | 24.7 € | 35.6 € |
| XGBoost | 0.509 | 0.520 | 23.0 € | 33.7 € |
| LightGBM | 0.497 | 0.508 | 23.3 € | 34.0 € |
| **CatBoost ✓** | **0.494** | **0.512** | **23.2 €** | **33.9 €** |

Aunque XGBoost obtuvo un error ligeramente inferior, seleccionamos CatBoost por su menor diferencia entre el rendimiento de entrenamiento y validación.

| Modelo | Train R² | CV R² | Overfit Gap |
|---|---:|---:|---:|
| XGBoost | 0.683 | 0.509 | 0.174 |
| CatBoost | 0.582 | 0.494 | 0.088 |

Esta comparación formó parte de nuestra decisión de buscar un equilibrio entre rendimiento predictivo y capacidad de generalización.

### 7.2. Habitaciones privadas

| Modelo | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Linear Regression | 0.241 | 0.216 | 17.0 € | 36.9 € |
| Random Forest | 0.271 | 0.266 | 16.3 € | 33.5 € |
| XGBoost | 0.370 | 0.376 | 15.2 € | 32.0 € |
| **LightGBM ✓** | **0.378** | **0.386** | **15.2 €** | **31.7 €** |
| CatBoost | 0.354 | 0.362 | 15.3 € | 32.2 € |

LightGBM obtuvo el mejor resultado de validación cruzada y R² de test en este segmento.

> El R² se calcula sobre la escala logarítmica. MAE y RMSE se expresan en euros por noche tras invertir la transformación.

### 7.3. ¿Cuánto mejora la predicción frente a la mediana del distrito?

Como referencia, calculamos la [mediana por distrito](src/baseline.py) con los precios de entrenamiento de cada segmento. La comparamos con las predicciones originales del TFM para los mismos 3.337 anuncios de prueba.

| Segmento | MAE de la mediana | MAE del modelo del TFM | Reducción del MAE |
|---|---:|---:|---:|
| Apartamentos completos | 33,97 € | 23,25 € (CatBoost) | 31,55 % |
| Habitaciones privadas | 18,04 € | 15,15 € (LightGBM) | 15,99 % |

📄 [Consultar el benchmark completo](reports/benchmark.csv)

---

## 8. Explainable AI e interpretabilidad

### SHAP — SHapley Additive exPlanations

Una vez seleccionados los modelos finales, utilizamos SHAP para entender cómo influyen las diferentes variables en sus predicciones.

Este análisis nos permitió estudiar el comportamiento de los modelos desde dos perspectivas.

- **Interpretabilidad global.** Identificamos las características que tienen mayor importancia en el conjunto de predicciones.
- **Interpretabilidad local.** Analizamos qué variables contribuyen a aumentar o disminuir una predicción individual respecto a su valor de referencia.

### Principales variables por importancia global

| Posición | Apartamentos completos | Habitaciones privadas |
|---|---|---|
| 1 | Capacidad | Capacidad |
| 2 | Número de habitaciones | Reseñas mensuales |
| 3 | Reseñas mensuales | Disponibilidad anual |
| 4 | Número de baños | Latitud |
| 5 | Latitud | Baño privado |
| 6 | Número de anuncios del anfitrión | Tasa de aceptación |
| 7 | Puntuación NLP de alojamiento económico | Tasa de respuesta |

### Principales observaciones

- La capacidad del alojamiento es la característica con mayor importancia global en ambos modelos.
- Las características físicas adquieren especial relevancia en apartamentos completos.
- Las reseñas y la disponibilidad tienen mayor presencia entre las principales variables de habitaciones privadas.
- El modelo de apartamentos utiliza información semántica procedente de las descripciones.

Los valores SHAP permiten interpretar las asociaciones aprendidas por los modelos, aunque no demuestran relaciones de causalidad.

**Resultados disponibles**

- [SHAP — CatBoost Entire Home](models/entire_shap.csv)
- [SHAP — LightGBM Private Room](models/private_shap.csv)

---

## 9. Análisis de errores

Uno de los principales aprendizajes del proyecto fue comprender las limitaciones de las métricas globales.

Al analizar los errores por rangos de precio, observamos que los modelos presentan mayores dificultades para estimar el precio de los alojamientos más caros.

![Error medio absoluto por rango de precio](reports/error_by_price.png)

Este comportamiento resulta especialmente visible en las habitaciones privadas, donde aproximadamente el 83 % de las observaciones de test tiene un precio inferior o igual a 50 €.

### Distribución del error en habitaciones privadas

| Rango de precio | Observaciones | MAE |
|---|---:|---:|
| Hasta 50 € | 1.071 | 7,75 € |
| 51–100 € | 161 | 23,24 € |
| 101–150 € | 32 | 74,31 € |
| 151–250 € | 33 | 158,52 € |

La menor representación de alojamientos de precio elevado constituye una de las limitaciones del conjunto de datos.

Desde una perspectiva de negocio, este análisis resulta especialmente relevante para determinar en qué segmentos las estimaciones pueden ser más útiles y en qué situaciones deben interpretarse con mayor precaución.

---

## 10. Aplicación Streamlit

Una vez finalizado el entrenamiento, desarrollamos una aplicación interactiva para facilitar el uso y la interpretación de los modelos.

### Funcionalidades

- Predicción del precio por noche.
- Selección automática del modelo según el tipo de alojamiento.
- Introducción de características físicas y comerciales.
- Geolocalización mediante coordenadas o búsqueda de lugares.
- Visualización de la ubicación mediante mapas interactivos.
- Estimación del distrito por proximidad geográfica.
- Explicabilidad local y global mediante SHAP.
- Inferencia en CPU sin necesidad de GPU.

### 10.1. Del entrenamiento a la aplicación

Uno de los retos del proyecto fue adaptar un modelo entrenado con 64 variables a una interfaz que resultase sencilla de utilizar.

Algunas de las variables empleadas durante el entrenamiento pueden ser desconocidas para el usuario, especialmente aquellas relacionadas con el historial del anfitrión, las reseñas o las características semánticas del anuncio.

Para resolver este problema, la aplicación utiliza estadísticas calculadas sobre el conjunto de entrenamiento para completar las variables que no se solicitan directamente.

```mermaid
flowchart LR
    A[User Input] --> B[Input Validation]
    B --> C[Feature Preparation]
    D[(Training Statistics)] --> C

    C --> E{Room Type}

    E --> F[CatBoost]
    E --> G[LightGBM]

    F --> H[Price Prediction]
    G --> H

    H --> I[SHAP Explanation]
    I --> J[Streamlit Dashboard]

    style D fill:#dbeafe,stroke:#2563eb,color:#111827
    style H fill:#dcfce7,stroke:#16a34a,color:#111827
    style J fill:#ede9fe,stroke:#7c3aed,color:#111827
```

### 10.2. Evaluación del formulario simplificado

Para la preparación de la versión pública del proyecto se evaluó también el impacto de esta simplificación simulando el formulario sobre las 3.337 observaciones originales de test.

| Modelo | MAE con datos completos | MAE simulando el formulario |
|---|---:|---:|
| CatBoost | 23,25 € | **27,34 €** |
| LightGBM | 15,15 € | **19,50 €** |

Esta comparación permite cuantificar cómo afecta la disponibilidad de información al rendimiento del sistema.

También pone de manifiesto uno de los retos habituales al trasladar un modelo de Machine Learning a una aplicación utilizada por usuarios finales.

### 10.3. Exportación de los modelos

Para facilitar la ejecución de la aplicación, los modelos se distribuyen en sus formatos nativos.

| Archivo | Contenido |
|---|---|
| `entire.cbm` | Modelo CatBoost |
| `private.txt` | Modelo LightGBM |
| `entire.json` | Parámetros de preprocesamiento de apartamentos |
| `private.json` | Parámetros de preprocesamiento de habitaciones |
| `entire_shap.csv` | Importancia global de variables de CatBoost |
| `private_shap.csv` | Importancia global de variables de LightGBM |

Tras la conversión a los formatos nativos, se verificó la equivalencia de las 3.337 predicciones originales de test.

---

## 11. Estructura del repositorio

```text
madrid-airbnb-price-prediction/
│
├── .github/
│   ├── workflows/
│   │   └── demo.yml
│   └── dependabot.yml
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── entire.cbm
│   ├── entire.json
│   ├── entire_shap.csv
│   ├── private.txt
│   ├── private.json
│   └── private_shap.csv
│
├── reports/
│   ├── benchmark.csv
│   ├── demo.png
│   └── error_by_price.png
│
├── src/
├── data/README.md
├── tests/
│   ├── test_training.py
│   └── test_pricing.py
│
├── app.py
├── pricing.py
├── requirements.txt
├── requirements-dev.txt
├── requirements-training.txt
├── requirements-nlp.txt
├── pyproject.toml
├── documentacion_tfm_app_streamlit.md
├── .gitattributes
├── .gitignore
└── README.md
```

| Componente | Descripción |
|---|---|
| [`app.py`](app.py) | Interfaz de usuario desarrollada con Streamlit |
| [`pricing.py`](pricing.py) | Preparación de variables, carga de modelos e inferencia |
| [`models/`](models/) | Modelos entrenados y parámetros de preprocesamiento |
| [`reports/`](reports/) | Resultados de evaluación y visualizaciones |
| [`tests/`](tests/) | Pruebas automatizadas |
| [Documentación técnica](documentacion_tfm_app_streamlit.md) | Metodología, funcionamiento y limitaciones |

El repositorio incluye la demo y una adaptación del entrenamiento del TFM. Los datos originales se mantienen fuera del repositorio.

---

## 12. Instalación y ejecución

### Requisitos

- Python 3.11.
- Git.
- Conexión a Internet para la instalación de dependencias y los servicios cartográficos.

La aplicación puede ejecutarse en CPU y utiliza los modelos preentrenados incluidos en el repositorio.

### 12.1. Clonar el repositorio

```bash
git clone https://github.com/pablocunat/madrid-airbnb-price-prediction.git
cd madrid-airbnb-price-prediction
```

### 12.2. Crear un entorno virtual

```bash
python -m venv .venv
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux y macOS**

```bash
source .venv/bin/activate
```

### 12.3. Instalar dependencias

```bash
python -m pip install --upgrade pip setuptools
python -m pip install -r requirements.txt
```

### 12.4. Ejecutar la aplicación

```bash
streamlit run app.py
```

La aplicación estará disponible en [http://localhost:8502](http://localhost:8502).

### 12.5. Ejecutar las pruebas

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Para comprobar la calidad del código, ejecuta el siguiente comando.

```bash
ruff check app.py pricing.py tests
```

### Testing e integración continua

Durante la preparación del repositorio público se incorporaron diferentes herramientas para mejorar la calidad del código y facilitar su mantenimiento.

| Herramienta | Funcionalidad |
|---|---|
| Pytest | Pruebas automatizadas |
| Ruff | Análisis y formato del código |
| GitHub Actions | Integración continua |
| Pip-Audit | Detección de vulnerabilidades conocidas en dependencias |
| Dependabot | Actualización de dependencias |
| SHA-256 | Comprobación de integridad de los modelos |

Las pruebas incluyen la validación de las variables de entrada, la integridad de los modelos, la coherencia de las contribuciones SHAP y el funcionamiento del formulario para ambos segmentos.

---

## 13. Principales aprendizajes

Este TFM nos ha permitido poner en práctica conocimientos de diferentes áreas de Business Analytics, Data Engineering e Inteligencia Artificial.

### Data Engineering

- Preparación y transformación de datos reales.
- Tratamiento de información estructurada y no estructurada.
- Integración de diferentes tipos de variables en un mismo dataset.
- Procesamiento por lotes y almacenamiento de resultados intermedios.

### Machine Learning

- Construcción de pipelines de entrenamiento reutilizables con Scikit-learn.
- Aplicación de validación cruzada y optimización de hiperparámetros.
- Identificación de posibles problemas de *data leakage*.
- Análisis del sobreajuste y la capacidad de generalización de los modelos.
- Comparación de algoritmos mediante diferentes métricas.

### Inteligencia Artificial

- Utilización de modelos Transformer preentrenados.
- Clasificación de textos mediante Zero-Shot Classification.
- Aprovechamiento de la GPU para acelerar tareas de procesamiento.
- Integración de características semánticas en modelos predictivos tabulares.

### Business Analytics

- Interpretación de resultados desde una perspectiva de negocio.
- Identificación de las variables más relevantes para las predicciones.
- Análisis del rendimiento por segmentos de mercado.
- Comunicación de las limitaciones de un modelo predictivo.

### Desarrollo de aplicaciones

- Integración de modelos entrenados en una aplicación interactiva.
- Preparación de datos durante la inferencia.
- Adaptación de modelos complejos a interfaces sencillas.
- Evaluación de la pérdida de precisión asociada a la simplificación del formulario.

---

## 14. Limitaciones y futuras mejoras

El proyecto tiene una finalidad académica y experimental.

### Limitaciones actuales

- Los datos corresponden a abril de 2021.
- El modelo estima precios anunciados, que pueden diferir de los precios finales de reserva.
- La evaluación se limita a alojamientos con precios de hasta 250 € por noche.
- El filtrado estadístico de precios se realizó antes de la separación entre entrenamiento y test.
- La partición aleatoria no garantiza la independencia entre anuncios de un mismo anfitrión.
- Los modelos presentan mayores dificultades en alojamientos de precio elevado.
- La aplicación aproxima el distrito mediante centroides geográficos.
- La aplicación simplifica algunas de las variables empleadas durante el entrenamiento.
- No se incorporan variables dinámicas de demanda, eventos o estacionalidad.

Por estos motivos, las estimaciones deben interpretarse dentro del contexto histórico y experimental del proyecto.

### Posibles líneas de mejora

- [ ] Incorporar conjuntos de datos más recientes.
- [ ] Automatizar las etapas de extracción y transformación de datos.
- [ ] Explorar el almacenamiento y procesamiento mediante SQL y PostgreSQL.
- [ ] Evaluar los modelos mediante una separación temporal.
- [ ] Mejorar la metodología de tratamiento de valores extremos.
- [ ] Comparar el rendimiento de los modelos con y sin las variables NLP.
- [ ] Experimentar con embeddings semánticos.
- [ ] Incorporar el procesamiento de descripciones en tiempo real.
- [ ] Explorar el seguimiento de experimentos mediante MLflow.
- [ ] Implementar una API de inferencia con FastAPI.
- [ ] Contenerizar la aplicación mediante Docker.

---

## 15. Fuentes de datos

El proyecto utiliza como referencia el conjunto de datos **Madrid Airbnb Data**, publicado por *rusiano* en Kaggle a partir de información generada por Murray Cox y el proyecto Inside Airbnb.

| Información | Referencia |
|---|---|
| Dataset | Madrid Airbnb Data |
| Versión | 2 |
| Fecha | 13 de abril de 2021 |
| Archivo de referencia | `listings_detailed.csv` |
| Fuente original | Inside Airbnb |

### Referencias y recursos

- [Madrid Airbnb Data — Kaggle](https://www.kaggle.com/datasets/rusiano/madrid-airbnb-data)
- [Inside Airbnb — Murray Cox](https://insideairbnb.com/)
- [Inside Airbnb — Data Policies](https://insideairbnb.com/data-policies/)
- [Hugging Face — mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)
- [Scikit-learn](https://scikit-learn.org/)
- [SHAP](https://shap.readthedocs.io/)
- [OpenStreetMap](https://www.openstreetmap.org/copyright)
- [Nominatim](https://operations.osmfoundation.org/policies/nominatim/)

Los datos originales fueron procesados y transformados durante el desarrollo del TFM. Los anuncios individuales y sus descripciones se han excluido del repositorio público.

Las visualizaciones cartográficas utilizan datos © colaboradores de OpenStreetMap.

---

## 16. Autores y agradecimientos

### 👥 Autores

| Autor | Participación |
|---|---|
| [Pablo Cuñat](https://github.com/pablocunat) | Coautor del TFM |
| Sara El Bachouti | Coautora del TFM |

Proyecto desarrollado conjuntamente como **Trabajo Fin de Máster del Máster en Business Analytics e Inteligencia de Negocios**.

### Agradecimientos

Queremos agradecer especialmente a nuestra tutora su orientación y acompañamiento durante el desarrollo del TFM, en particular su ayuda para estructurar el pipeline de entrenamiento y mejorar la metodología de evaluación de los modelos.

Su orientación nos permitió comprender mejor la importancia de construir procesos de entrenamiento consistentes, aplicar correctamente las técnicas de validación y analizar de forma crítica los resultados obtenidos.

---

*Este proyecto forma parte de nuestro aprendizaje y desarrollo profesional en las áreas de Business Analytics, Data Engineering, Machine Learning e Inteligencia Artificial.*
