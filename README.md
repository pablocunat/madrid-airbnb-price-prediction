# ¿Cuánto cuesta una noche en Madrid?

Aplicación de **Machine Learning** para estimar el precio anunciado de un apartamento o una habitación privada en Madrid. Los modelos reflejan el mercado de **abril de 2021**. Elige un tipo de alojamiento, indica su ubicación y comprueba qué características influyen más en la estimación.

**Python 3.11 · Streamlit · CatBoost · LightGBM · SHAP**

![Estimación de un apartamento junto a la Puerta del Sol en la aplicación Streamlit](reports/demo.png)

Mapa © [colaboradores de OpenStreetMap](https://www.openstreetmap.org/copyright).

## Ejecutar la demo

Desde la raíz del proyecto, crea un entorno con Python 3.11.

```bash
python -m venv .venv
```

Actívalo con `.\.venv\Scripts\Activate.ps1` en PowerShell o `source .venv/bin/activate` en macOS y Linux. Después ejecuta lo siguiente.

```bash
python -m pip install --upgrade pip setuptools
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abre [localhost:8502](http://127.0.0.1:8502). La predicción funciona en CPU con los modelos incluidos. Puedes usar las coordenadas iniciales de la Puerta del Sol y cambiar la capacidad de dos a cuatro personas. Pulsa **Predecir precio** y abre **Ver explicabilidad avanzada** para comparar las contribuciones de cada variable.

## Datos

El TFM parte de [Madrid Airbnb Data, versión 2](https://www.kaggle.com/datasets/rusiano/madrid-airbnb-data/versions/2), publicado por rusiano en Kaggle a partir de datos de Murray Cox y [Inside Airbnb](https://insideairbnb.com/). La versión corresponde al 13 de abril de 2021. La demo utiliza modelos entrenados y estadísticas agregadas. Los anuncios originales no se incluyen en el paquete de la demo.

## Resultados del TFM

El formulario pide solo una parte de las 64 variables. Para estimar el efecto de esa simplificación, se simuló el formulario sobre los mismos 3.337 anuncios de prueba. El error medio absoluto (MAE) se expresa en euros por noche.

| Alojamiento | Modelo | Anuncios de prueba | MAE con datos completos | MAE simulando la demo |
| --- | --- | ---: | ---: | ---: |
| Apartamento completo | CatBoost | 2.040 | 23,25 € | **27,34 €** |
| Habitación privada | LightGBM | 1.297 | 15,15 € | **19,50 €** |

En apartamentos, XGBoost obtuvo un MAE ligeramente inferior (23,0 €). Se eligió CatBoost por su menor diferencia entre R² de entrenamiento y validación cruzada (0,088 frente a 0,174). En habitaciones, LightGBM obtuvo el mayor R² de validación de los cinco modelos. Consulta la [comparativa completa](reports/benchmark.csv).

### ¿Dónde falla la estimación?

![Error absoluto medio por tramo de precio y tipo de alojamiento](reports/error_by_price.png)

El gráfico usa los anuncios con datos completos. El 83 % de las habitaciones de prueba cuesta hasta 50 €. En ese grupo el error medio es de 7,75 €. En las 33 habitaciones por encima de 150 € el modelo subestima el precio en 158,52 € de media. El error agregado oculta esta diferencia, especialmente importante al valorar alojamientos de gama alta.

## Cómo funciona

1. La app elige el modelo según el tipo de alojamiento y estima el distrito por proximidad a los centros de los 21 distritos.
2. El modelo recibe 64 variables. Entre ellas hay características del alojamiento, indicadores de reseñas y cinco puntuaciones obtenidas mediante clasificación *zero-shot* de las descripciones. La demo completa los campos desconocidos con medias de entrenamiento.
3. Los árboles estiman el logaritmo del precio. La aplicación transforma el resultado a euros y calcula las contribuciones SHAP locales bajo demanda.

La muestra histórica llega hasta 250 € por noche. La estimación no incorpora fechas de viaje ni demanda actual.

[Metodología, privacidad y limitaciones](documentacion_tfm_app_streamlit.md) · [Código de inferencia](pricing.py) · [Pruebas](tests/test_pricing.py)

## Verificación local

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check app.py pricing.py tests
```

Las pruebas comprueban la integridad de los modelos, la preparación de variables, la suma de las contribuciones SHAP y el recorrido del formulario para ambos segmentos.
