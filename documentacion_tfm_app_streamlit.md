# Ficha técnica de los modelos de Madrid

## Datos y evaluación

La fuente identificada es [Madrid Airbnb Data, versión 2](https://www.kaggle.com/datasets/rusiano/madrid-airbnb-data/versions/2), publicada por rusiano en Kaggle con datos de Murray Cox y [Inside Airbnb](https://insideairbnb.com/), del 13 de abril de 2021. El proyecto seleccionó variables, codificó categorías y calculó indicadores de texto. La demo puede ejecutarse sin descargar anuncios.

El archivo de referencia `listings_detailed.csv` contiene 19.618 filas. Las 19.293 filas procesadas tienen una coincidencia en latitud, longitud y capacidad. Al añadir camas, precio, noches mínimas, disponibilidad anual y número de reseñas, coinciden 18.910. El cotejo verifica la presencia de combinaciones de valores, sin establecer una correspondencia única entre anuncios.

Kaggle indica «Other (specified in description)» y remite al proyecto original. La [política actual de Inside Airbnb](https://insideairbnb.com/data-policies/) indica [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) para sus descargas públicas. La ficha de Kaggle no especifica una licencia concreta para esta copia histórica. El paquete de la demo excluye los datos individuales.

El entrenamiento histórico limitó el precio a 700 € y aplicó el percentil 95 de esa muestra (250 €). A continuación separó apartamentos y habitaciones, descartó filas incompletas y reservó un 20 % de cada grupo para prueba con semilla 42. Quedaron 8.157 apartamentos y 5.185 habitaciones para entrenamiento. Los modelos finales no usan los clusters experimentales basados en el precio.

El percentil se calculó **antes** de dividir los datos. El conjunto de prueba intervino en ese filtro. Para una evaluación independiente habría que fijar el criterio de inclusión de antemano y validar en anuncios de otra fecha. La partición aleatoria tampoco garantiza que un mismo anfitrión esté ausente de otros conjuntos.

## Evaluación del formulario

La simulación conserva las coordenadas y el tipo de propiedad de cada anuncio de prueba, adapta las cifras a los límites y pasos del formulario y completa los campos ocultos con medias del conjunto de entrenamiento. El distrito se aproxima con el centro de los anuncios de entrenamiento más cercano entre los 21 distritos. Esta aproximación puede fallar cerca de los límites. Arganzuela y apartamento completo son las categorías de referencia y se representan con ceros en sus respectivos grupos de indicadores.

La demo muestra el error medio absoluto de esa simulación. La tabla comparativa de los cinco algoritmos y el gráfico por tramos corresponden al experimento original con datos completos. El R² se mide sobre `log1p(price)`. MAE y RMSE se calculan en euros tras invertir la transformación.

## Inferencia y explicaciones

Los árboles originales se guardan en los formatos nativos de CatBoost y LightGBM. Cada JSON conserva el orden de las 64 variables, los parámetros de estandarización de las 23 numéricas, los valores medios de entrenamiento y los centroides por distrito. La valoración de 1 a 5 se multiplica por 20 para reproducir la escala de 20 a 100 del conjunto original.

Las cinco puntuaciones de texto describen lujo, economía, idoneidad para familias, viajes de negocios y ubicación céntrica. En la aplicación se usan sus medias por segmento. La demo no procesa textos de los usuarios.

Se contrastaron las predicciones de los modelos nativos con los 3.337 resultados guardados en el TFM, con una tolerancia absoluta de una millonésima de euro. La demo reproduce la inferencia. El entrenamiento histórico requiere los datos originales y herramientas adicionales.

Los valores SHAP locales se suman al valor base en escala logarítmica. Los porcentajes representan el peso absoluto de cada contribución sobre el total. La tabla local muestra diez factores y la global muestra doce. Las asociaciones aprendidas no permiten deducir que modificar una característica vaya a causar una variación del precio.

## Uso y privacidad

La aplicación escucha en la interfaz local. Las coordenadas y la predicción se conservan temporalmente en la sesión. Al cambiar de segmento se descarta la estimación anterior. El mapa utiliza teselas de [OpenStreetMap](https://www.openstreetmap.org/copyright) y recursos web de Folium. Estas solicitudes pueden revelar la zona visualizada y la dirección IP del navegador.

Por defecto se usan coordenadas manuales. Si eliges buscar un lugar, el texto se envía al servicio público [Nominatim](https://operations.osmfoundation.org/policies/nominatim/). Utiliza referencias públicas. Para un despliegue multiusuario hay que revisar el proveedor y limitar las solicitudes entre todas las instancias.

El código contrasta cada archivo de inferencia con una huella SHA-256 antes de usarlo. La comprobación permite detectar cambios respecto a esta versión. Utiliza únicamente modelos y código de procedencia conocida.
