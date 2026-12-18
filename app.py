from __future__ import annotations

from html import escape
from typing import Any

import folium
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostError
from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
from lightgbm.basic import LightGBMError
from streamlit_folium import st_folium

import pricing

MODELS = {"Apartamento completo": "entire", "Habitación privada": "private"}
MADRID_BOUNDS = {
    "lat_min": 40.30,
    "lat_max": 40.60,
    "lon_min": -3.90,
    "lon_max": -3.50,
}


st.set_page_config(
    page_title="Valorador Airbnb Madrid",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --primary: #6d28d9;
          --primary-soft: #ede9fe;
          --ink: #111827;
          --muted: #6b7280;
          --line: #e5e7eb;
          --panel: #ffffff;
          --bg: #f8fafc;
        }
        .stApp {
          background: var(--bg);
          color: var(--ink);
        }
        [data-testid="stHeader"] {
          background: rgba(248, 250, 252, 0.86);
        }
        .block-container {
          padding-top: 4.2rem;
          max-width: 1240px;
        }
        h1, h2, h3 {
          letter-spacing: 0;
        }
        .app-title {
          display: flex;
          align-items: end;
          justify-content: space-between;
          gap: 1rem;
          margin-bottom: 1rem;
        }
        .app-title h1 {
          padding: 0;
          margin: 0;
          font-size: 2.2rem;
          line-height: 1.05;
        }
        .app-title p {
          margin: .35rem 0 0;
          color: var(--muted);
        }
        .pill {
          border: 1px solid #ddd6fe;
          background: var(--primary-soft);
          color: #4c1d95;
          border-radius: 999px;
          padding: .45rem .75rem;
          font-size: .86rem;
          white-space: nowrap;
        }
        [data-testid="stForm"] {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 1.1rem;
          box-shadow: 0 12px 32px rgba(15, 23, 42, .06);
        }
        .result-card {
          background: linear-gradient(135deg, #5b21b6 0%, #7c3aed 58%, #a855f7 100%);
          border-radius: 8px;
          color: white;
          padding: 1.4rem;
          margin-bottom: 1rem;
          box-shadow: 0 18px 42px rgba(109, 40, 217, .26);
        }
        .result-label {
          opacity: .82;
          font-size: .9rem;
          margin-bottom: .2rem;
        }
        .result-price {
          font-size: 3rem;
          line-height: 1;
          font-weight: 800;
          margin-bottom: .45rem;
        }
        .result-range {
          font-size: 1.05rem;
          opacity: .9;
        }
        .small-metric {
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: .85rem;
          background: #fff;
        }
        .small-metric span {
          display: block;
          color: var(--muted);
          font-size: .78rem;
          margin-bottom: .2rem;
        }
        .small-metric strong {
          font-size: .98rem;
        }
        div.stButton > button {
          background: var(--primary);
          border: 1px solid var(--primary);
          color: #fff;
          border-radius: 8px;
          font-weight: 700;
          width: 100%;
          min-height: 2.8rem;
        }
        div.stButton > button:hover {
          background: #5b21b6;
          border-color: #5b21b6;
          color: #fff;
        }
        .privacy-note {
          color: var(--muted);
          font-size: .84rem;
          line-height: 1.35;
        }
        .small-metric strong {overflow-wrap: anywhere;}
        @media (max-width: 700px) {
          .app-title {align-items: start; flex-direction: column; gap: .35rem;}
          .app-title h1 {font-size: 1.75rem;}
          .pill {display: none;}
          .block-container {padding-inline: 1rem;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_model(segment: str) -> pricing.PriceModel:
    return pricing.load_model(segment)


@st.cache_resource(show_spinner=False)
def get_geocoder() -> RateLimiter:
    client = Nominatim(user_agent="madrid_airbnb_portfolio_local", timeout=5)
    return RateLimiter(
        client.geocode, min_delay_seconds=1.1, max_retries=0, swallow_exceptions=False
    )


def is_in_madrid(lat: float, lon: float) -> bool:
    return (
        MADRID_BOUNDS["lat_min"] <= lat <= MADRID_BOUNDS["lat_max"]
        and MADRID_BOUNDS["lon_min"] <= lon <= MADRID_BOUNDS["lon_max"]
    )


def geocode_address(address: str) -> tuple[float | None, float | None, str | None]:
    clean_address = " ".join(address.strip().split())[:120]
    if not clean_address:
        return None, None, "Introduce una dirección o usa coordenadas manuales."

    query = clean_address
    if "madrid" not in query.lower():
        query = f"{query}, Madrid, Spain"

    try:
        location = get_geocoder()(query, exactly_one=True, addressdetails=False)
    except (GeocoderTimedOut, GeocoderServiceError):
        return (
            None,
            None,
            "No se pudo consultar el geocodificador. Usa coordenadas manuales.",
        )
    except (ValueError, OSError):
        return None, None, "La geocodificación no está disponible ahora mismo."

    if location is None:
        return None, None, "No se encontró la dirección. Usa coordenadas manuales."

    lat, lon = float(location.latitude), float(location.longitude)
    if not is_in_madrid(lat, lon):
        return None, None, "La ubicación detectada queda fuera del área de Madrid."

    return lat, lon, None


def readable_feature_name(feature: str) -> str:
    labels = {
        "accommodates": "Capacidad",
        "bedrooms": "Habitaciones",
        "beds": "Camas",
        "bathrooms_num": "Baños",
        "availability_365": "Disponibilidad anual",
        "review_scores_rating": "Valoración",
        "host_years": "Años como anfitrión",
        "n_amenities": "Comodidades",
        "latitude": "Latitud",
        "longitude": "Longitud",
        "private_bath": "Baño privado",
        "instant_bookable": "Reserva inmediata",
        "property_type_Entire apartment": "Apartamento completo",
        "property_type_Entire condominium": "Apartamento completo en edificio residencial",
        "property_type_Entire house": "Casa completa",
        "property_type_Entire loft": "Loft completo",
        "property_type_Entire serviced apartment": "Apartamento con servicios",
        "property_type_Other": "Otro tipo de propiedad",
        "property_type_Private room in apartment": "Habitación privada en apartamento",
        "property_type_Private room in bed and breakfast": "Habitación privada en alojamiento con desayuno",
        "property_type_Private room in condominium": "Habitación privada en edificio residencial",
        "property_type_Private room in guest suite": "Habitación privada en suite",
        "property_type_Private room in hostel": "Habitación privada en hostal",
        "property_type_Private room in house": "Habitación privada en casa",
        "property_type_Private room in townhouse": "Habitación privada en casa adosada",
        "property_type_Room in boutique hotel": "Habitación en hotel boutique",
        "property_type_Room in hostel": "Habitación en hostal",
        "property_type_Room in hotel": "Habitación en hotel",
        "property_type_Shared room in apartment": "Habitación compartida en apartamento",
    }
    if feature in labels:
        return labels[feature]
    return (
        feature.replace("neighbourhood_group_cleansed_", "Distrito: ")
        .replace("property_type_", "Tipo: ")
        .replace("_", " ")
        .strip()
        .title()
    )


def validate_coordinates(lat: float, lon: float) -> str | None:
    if not is_in_madrid(lat, lon):
        return "Las coordenadas deben estar dentro del área aproximada de Madrid."
    return None


def make_map(lat: float, lon: float, label: str) -> folium.Map:
    fmap = folium.Map(
        location=[lat, lon],
        zoom_start=15,
        control_scale=False,
        tiles=None,
        zoom_control=True,
    )
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Mapa claro",
        control=False,
    ).add_to(fmap)
    folium.Circle(
        location=[lat, lon],
        radius=260,
        color="#7c3aed",
        weight=1,
        fill=True,
        fill_color="#8b5cf6",
        fill_opacity=0.13,
    ).add_to(fmap)
    folium.CircleMarker(
        location=[lat, lon],
        radius=9,
        color="#ffffff",
        weight=3,
        fill=True,
        fill_color="#6d28d9",
        fill_opacity=1,
        tooltip=f"Ubicación estimada · {label}",
    ).add_to(fmap)
    folium.Marker(
        [lat, lon],
        tooltip=f"{label} ({lat:.5f}, {lon:.5f})",
        icon=folium.DivIcon(
            html="""
            <div style="
              width: 34px;
              height: 34px;
              transform: translate(-17px, -17px);
              border-radius: 18px 18px 18px 4px;
              background: #6d28d9;
              border: 3px solid white;
              box-shadow: 0 10px 24px rgba(79, 70, 229, .32);
              rotate: -45deg;
            ">
              <div style="
                width: 10px;
                height: 10px;
                border-radius: 50%;
                background: white;
                margin: 9px auto;
              "></div>
            </div>
            """
        ),
    ).add_to(fmap)
    return fmap


def predict_price(pipe: Any, input_df: pd.DataFrame) -> float:
    prediction_log = float(pipe.predict(input_df)[0])
    return max(0.0, float(np.expm1(prediction_log)))


def shap_local_table(pipe: pricing.PriceModel, input_df: pd.DataFrame) -> pd.DataFrame:
    feature_names = pipe.metadata["feature_cols"]
    # Both libraries put the expected value in the last column.
    row_values = pipe.contributions(input_df)[0, :-1]
    impact = pd.DataFrame(
        {
            "Factor": [readable_feature_name(str(c)) for c in feature_names],
            "Impacto": np.where(row_values >= 0, "Sube el precio", "Baja el precio"),
            "Contribución": row_values,
        }
    )
    impact["abs"] = impact["Contribución"].abs()
    total_abs = impact["abs"].sum()
    impact["Contribución (%)"] = np.where(
        total_abs > 0,
        impact["abs"] / total_abs * 100,
        0.0,
    )
    impact = impact.sort_values("abs", ascending=False).head(10)
    return impact[["Factor", "Impacto", "Contribución (%)"]]


def render_title() -> None:
    st.markdown(
        """
        <div class="app-title">
          <div>
            <h1>Valorador Airbnb Madrid</h1>
            <p>Estimación por noche basada en anuncios de Madrid de abril de 2021.</p>
          </div>
          <div class="pill">Ejecución local · Madrid</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(price: float, mae: float) -> None:
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-label">Precio estimado por noche</div>
          <div class="result-price">{price:,.0f} €</div>
          <div class="result-range">Error medio absoluto del formulario simulado · {mae:.2f} €</div>
        </div>
        """.replace(".", ","),
        unsafe_allow_html=True,
    )


def render_metric_grid(district: str, lat: float, lon: float, model_label: str) -> None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="small-metric"><span>Distrito aproximado</span><strong>{escape(district)}</strong></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="small-metric"><span>Coordenadas</span><strong>{lat:.5f}, {lon:.5f}</strong></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="small-metric"><span>Modelo activo</span><strong>{model_label}</strong></div>',
            unsafe_allow_html=True,
        )


def render_inputs(model_label: str, metadata: dict[str, Any]) -> dict[str, Any]:
    # Show only categories observed during training, including the omitted baseline.
    property_options = [
        c for c in metadata["property_cols"] if metadata["means"][c] > 0
    ]
    if MODELS[model_label] == "entire":
        property_options.insert(0, "property_type_Entire apartment")
    else:
        property_options.sort(key=lambda c: -metadata["means"][c])

    st.subheader("Características")
    manual_coords = st.checkbox("Usar coordenadas manuales", value=True)
    with st.form("prediction_form"):
        first, second = st.columns(2)
        accommodates = first.slider("Capacidad", 1, 16, 2)

        if MODELS[model_label] == "entire":
            bedrooms = second.slider("Habitaciones", 0, 8, 1)
            bathrooms = first.slider("Baños", 0.5, 6.0, 1.0, step=0.5)
            beds = second.slider("Camas", 1, 12, 1)
            private_bath = 1.0
            instant_bookable = float(metadata["means"].get("instant_bookable", 0.0))
        else:
            bedrooms = float(metadata["means"].get("bedrooms", 1.0))
            bathrooms = float(metadata["means"].get("bathrooms_num", 1.0))
            beds = float(metadata["means"].get("beds", 1.0))
            private_bath = 1.0 if second.toggle("Baño privado", value=True) else 0.0
            instant_bookable = (
                1.0 if first.toggle("Reserva inmediata", value=False) else 0.0
            )

        property_col = st.selectbox(
            "Tipo de propiedad",
            property_options,
            format_func=lambda c: readable_feature_name(c),
        )

        address = ""
        if not manual_coords:
            address = st.text_input(
                "Lugar público de referencia",
                value="Puerta del Sol, Madrid",
                max_chars=120,
                help="Se consulta Nominatim (OpenStreetMap). Evita introducir direcciones personales.",
            )
        lat_manual, lon_manual = None, None
        if manual_coords:
            coord_cols = st.columns(2)
            with coord_cols[0]:
                lat_manual = st.number_input(
                    "Latitud", 40.30, 40.60, 40.4168, step=0.001, format="%.4f"
                )
            with coord_cols[1]:
                lon_manual = st.number_input(
                    "Longitud", -3.90, -3.50, -3.7038, step=0.001, format="%.4f"
                )

        primary, secondary = st.columns(2)
        availability = primary.slider("Disponibilidad anual", 0, 365, 180)
        rating = secondary.slider("Valoración sobre 5", 1.0, 5.0, 4.6, step=0.1)

        if MODELS[model_label] == "entire":
            host_years = primary.slider("Años como anfitrión", 0, 20, 5)
        else:
            host_years = float(metadata["means"].get("host_years", 5.0))

        amenities = secondary.slider("Número de comodidades", 0, 80, 25)

        st.markdown(
            '<div class="privacy-note">La predicción y las coordenadas se mantienen en la sesión. El mapa solicita imágenes a OpenStreetMap.</div>',
            unsafe_allow_html=True,
        )
        submitted = st.form_submit_button(
            "Predecir precio", type="primary", width="stretch"
        )

    return {
        "submitted": submitted,
        "accommodates": float(accommodates),
        "bedrooms": float(bedrooms),
        "bathrooms_num": float(bathrooms),
        "beds": float(beds),
        "private_bath": float(private_bath),
        "instant_bookable": float(instant_bookable),
        "availability_365": float(availability),
        "review_scores_rating": round(rating * 20, 1),
        "host_years": float(host_years),
        "n_amenities": float(amenities),
        "property_col": property_col,
        "address": address,
        "manual_coords": manual_coords,
        "lat_manual": lat_manual,
        "lon_manual": lon_manual,
    }


def run_prediction(
    model_label: str, metadata: dict[str, Any], inputs: dict[str, Any]
) -> None:
    st.session_state.pop("prediction", None)
    if inputs["manual_coords"]:
        lat = float(inputs["lat_manual"])
        lon = float(inputs["lon_manual"])
        error = validate_coordinates(lat, lon)
    else:
        lat, lon, error = geocode_address(inputs["address"])

    if error is not None or lat is None or lon is None:
        st.error(error or "No se pudo resolver la ubicación.")
        return

    district_col = pricing.nearest_district(lat, lon, metadata["district_centroids"])
    if district_col is None:
        st.error("No se pudo asignar un distrito a la ubicación.")
        return

    visible_values = {
        "accommodates": inputs["accommodates"],
        "bedrooms": inputs["bedrooms"],
        "beds": inputs["beds"],
        "bathrooms_num": inputs["bathrooms_num"],
        "private_bath": inputs["private_bath"],
        "instant_bookable": inputs["instant_bookable"],
        "availability_365": inputs["availability_365"],
        "review_scores_rating": inputs["review_scores_rating"],
        "host_years": inputs["host_years"],
        "n_amenities": inputs["n_amenities"],
    }

    input_df = pricing.build_input_row(
        metadata=metadata,
        lat=lat,
        lon=lon,
        district_col=district_col,
        property_col=inputs["property_col"],
        values=visible_values,
    )

    try:
        pipe = load_model(MODELS[model_label])
        price = predict_price(pipe, input_df)
    except (ValueError, OSError, RuntimeError, CatBoostError, LightGBMError):
        st.error(
            "No se pudo cargar el modelo o calcular la predicción. Revisa dependencias y rutas."
        )
        return

    st.session_state["prediction"] = {
        "model_label": model_label,
        "price": price,
        "mae": metadata["demo_mae"],
        "lat": lat,
        "lon": lon,
        "district_col": district_col,
        "district": district_col.replace("neighbourhood_group_cleansed_", ""),
        "property_col": inputs["property_col"],
        "input_df": input_df,
    }


def render_results() -> None:
    st.subheader("Resultados")
    result = st.session_state.get("prediction")
    if not result:
        st.info("Introduce las características y pulsa Predecir precio.")
        return

    render_result_card(result["price"], result["mae"])
    st.caption(
        "Error estimado al simular el formulario con anuncios de prueba de 2021. Puede ser mayor en alojamientos de más de 150 €."
    )
    render_metric_grid(
        district=result["district"],
        lat=result["lat"],
        lon=result["lon"],
        model_label=result["model_label"],
    )

    st_folium(
        make_map(result["lat"], result["lon"], result["district"]),
        height=320,
        use_container_width=True,
        returned_objects=[],
    )

    show_explainability = st.checkbox("Ver explicabilidad avanzada")
    if show_explainability:
        st.caption(
            "SHAP se carga solo en esta sección para mantener rápida la predicción."
        )
        if st.button("Calcular SHAP local"):
            try:
                pipe = load_model(MODELS[result["model_label"]])
                impact = shap_local_table(pipe, result["input_df"])
                st.dataframe(
                    impact.style.format({"Contribución (%)": "{:.1f}%"}),
                    width="stretch",
                    hide_index=True,
                )
            except (ValueError, OSError, RuntimeError, CatBoostError, LightGBMError):
                st.warning(
                    "No se pudo calcular SHAP local. La predicción sigue siendo válida."
                )

        try:
            shap_csv = pricing.verified_file(
                MODELS[result["model_label"]] + "_shap.csv"
            )
            top_global = pd.read_csv(shap_csv)
            total_importance = top_global["mean_abs_shap"].sum()
            if total_importance > 0:
                top_global["Importancia global (%)"] = (
                    top_global["mean_abs_shap"] / total_importance * 100
                )
            else:
                top_global["Importancia global (%)"] = 0.0
            top_global = top_global.rename(columns={"feature": "Factor"})
            top_global["Factor"] = top_global["Factor"].map(readable_feature_name)
            st.markdown("Factores globales más importantes")
            st.dataframe(
                top_global.head(12)[["Factor", "Importancia global (%)"]].style.format(
                    {"Importancia global (%)": "{:.1f}%"}
                ),
                width="stretch",
                hide_index=True,
            )
        except (OSError, ValueError):
            st.warning("No se ha podido verificar la importancia global.")


def main() -> None:
    inject_styles()
    render_title()

    model_label = st.radio(
        "Tipo de alojamiento",
        list(MODELS.keys()),
        horizontal=True,
        label_visibility="collapsed",
    )

    if st.session_state.get("prediction", {}).get("model_label") != model_label:
        st.session_state.pop("prediction", None)
    try:
        metadata = load_model(MODELS[model_label]).metadata
    except (OSError, ValueError) as exc:
        st.error(f"No se pudo verificar el modelo. {exc}")
        return
    st.caption(
        "Estimación para anuncios de hasta 250 € por noche. Las características no solicitadas se aproximan con medias de entrenamiento."
    )

    left, right = st.columns([0.9, 1.35], gap="large")
    with left:
        inputs = render_inputs(model_label, metadata)

    if inputs["submitted"]:
        run_prediction(model_label, metadata, inputs)

    with right:
        render_results()


if __name__ == "__main__":
    main()
