import json
import pickle
import sys

import pandas as pd
import streamlit as st

# La app se lanza desde la raíz del proyecto:  streamlit run app_streamlit/app.py
# Uso las mismas funciones de feature engineering que en el entrenamiento (src/data_processing.py)
sys.path.append("src")
from data_processing import calcular_tendencias, crear_variables, validar_lecturas

st.set_page_config(page_title = "Uptime Guard", layout = "wide")

# 1. Cargar el modelo y su configuración
with open("models/final_model.pkl", "rb") as entrada:
    modelo = pickle.load(entrada)
with open("models/config_modelo.json") as f:
    config = json.load(f)
with open("app_streamlit/valores_tipicos.json") as f:
    tipicos = json.load(f)
columnas = config["features_num"] + config["features_cat"]


def semaforo(riesgo):
    if riesgo >= config["umbral_sustituir"]:
        return "🔴 Sustituir"
    if riesgo >= config["umbral_vigilar"]:
        return "🟠 Vigilar"
    return "🟢 OK"


def a_prevalencia_real(p):
    """Corrección por cambio de prevalencia (notebook 03): de la muestra (10,6 % de fallos) a la flota real (0,09 %)."""
    a = config["prevalencia_real"] / config["prevalencia_muestra"]
    b = (1 - config["prevalencia_real"]) / (1 - config["prevalencia_muestra"])
    return p * a / (p * a + (1 - p) * b)


def predecir(discos):
    """Valida las lecturas y predice solo los discos con datos coherentes."""
    discos = discos.copy()
    discos["problemas"] = validar_lecturas(discos)
    validos = discos["problemas"] == ""
    discos["riesgo"] = float("nan")
    discos["decision"] = "⚪ Datos incoherentes"
    if validos.any():
        discos.loc[validos, "riesgo"] = modelo.predict_proba(discos.loc[validos, columnas])[:, 1]
        discos.loc[validos, "decision"] = discos.loc[validos, "riesgo"].apply(semaforo)
    discos["prob_real_%"] = (a_prevalencia_real(discos["riesgo"]) * 100).round(2)
    return discos


st.title("Uptime Guard")
st.subheader("¿Qué discos de mi centro de datos van a fallar en los próximos 30 días?")
st.caption("Se introducen las lecturas SMART originales del disco (hoy, hace 7 días y hace 30 días). "
           "La app calcula las tendencias con la misma función que el entrenamiento y comprueba que las lecturas sean posibles.")
pestana_csv, pestana_disco = st.tabs(["Revisar varios discos (CSV)", "Revisar un disco"])

# 2. Varios discos: CSV con las lecturas originales de Backblaze (una fila por disco)
with pestana_csv:
    st.markdown("El CSV debe tener `serial_number`, `model`, `capacity_bytes`, `datacenter` y las lecturas "
                "`smart_N_raw` de hoy, con `_hace7` y `_hace30` para las tendencias (como el CSV de ejemplo).")
    archivo = st.file_uploader("CSV con los discos", type = "csv")
    if st.button("Usar el CSV de ejemplo"):
        archivo = "app_streamlit/ejemplo_discos.csv"
    if archivo is not None:
        discos = predecir(crear_variables(pd.read_csv(archivo)))
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("🔴 Sustituir", (discos["decision"] == "🔴 Sustituir").sum())
        col2.metric("🟠 Vigilar", (discos["decision"] == "🟠 Vigilar").sum())
        col3.metric("🟢 OK", (discos["decision"] == "🟢 OK").sum())
        col4.metric("⚪ Datos incoherentes", (discos["decision"] == "⚪ Datos incoherentes").sum())
        st.dataframe(discos[["serial_number", "fabricante", "decision", "riesgo", "prob_real_%", "problemas"]]
                     .sort_values("riesgo", ascending = False), hide_index = True)

# 3. Un disco: lecturas originales de hoy, hace 7 y hace 30 días
with pestana_disco:
    m = tipicos["medianas"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Disco**")
        fabricante = st.selectbox("Fabricante", tipicos["fabricantes"], index = tipicos["fabricantes"].index("Seagate"))
        datacenter = st.selectbox("Centro de datos", tipicos["datacenters"])
        capacidad = st.number_input("Capacidad (TB)", 0.1, 40.0, 16.0, step = 1.0)
    with c2:
        st.markdown("**Hoy**")
        hoy = {
            5: st.number_input("Sectores reasignados (SMART 5)", min_value = 0, value = 0),
            197: st.number_input("Sectores pendientes (SMART 197)", min_value = 0, value = 0),
            198: st.number_input("Sectores ilegibles (SMART 198)", min_value = 0, value = 0),
            1: st.number_input("Errores de lectura (SMART 1)", min_value = 0, value = int(m["smart_1_raw"])),
            9: st.number_input("Horas encendido (SMART 9)", min_value = 0, value = int(m["smart_9_raw"])),
            12: st.number_input("Veces encendido (SMART 12)", min_value = 0, value = int(m["smart_12_raw"])),
            193: st.number_input("Ciclos de carga del cabezal (SMART 193)", min_value = 0, value = int(m["smart_193_raw"])),
        }
    with c3:
        st.markdown("**Hace 7 días**")
        hace7 = {5: st.number_input("Sectores reasignados hace 7 días", min_value = 0, value = hoy[5]),
                 197: st.number_input("Sectores pendientes hace 7 días", min_value = 0, value = hoy[197])}
    with c4:
        st.markdown("**Hace 30 días**")
        nuevo = st.checkbox("No hay lectura de hace 30 días (disco nuevo)")
        hace30 = {5: st.number_input("Sectores reasignados hace 30 días", min_value = 0, value = hace7[5], disabled = nuevo),
                  197: st.number_input("Sectores pendientes hace 30 días", min_value = 0, value = hace7[197], disabled = nuevo),
                  1: st.number_input("Errores de lectura hace 30 días", min_value = 0, value = hoy[1], disabled = nuevo),
                  12: st.number_input("Veces encendido hace 30 días", min_value = 0, value = hoy[12], disabled = nuevo)}

    if st.button("Predecir", type = "primary"):
        fila = {"fabricante": fabricante, "datacenter": datacenter, "capacidad_tb": capacidad}
        for n, valor in hoy.items():
            fila["smart_" + str(n) + "_raw"] = valor
        for n, valor in hace7.items():
            fila["smart_" + str(n) + "_raw_hace7"] = valor
        for n, valor in hace30.items():
            fila["smart_" + str(n) + "_raw_hace30"] = float("nan") if nuevo else valor
        disco = predecir(calcular_tendencias(pd.DataFrame([fila])))
        if disco["problemas"].iloc[0] != "":
            st.error("Revisa las lecturas: " + disco["problemas"].iloc[0] + ".")
        else:
            riesgo = disco["riesgo"].iloc[0]
            st.header(semaforo(riesgo))
            m1, m2 = st.columns(2)
            m1.metric("Puntuación de riesgo (para ordenar los discos)", str(round(riesgo * 100)) + " / 100")
            m2.metric("Probabilidad de fallar en 30 días en una flota real", str(round(a_prevalencia_real(riesgo) * 100, 2)) + " %")
            st.caption("La puntuación sale de una muestra con un 10,6 % de fallos. La probabilidad está recalibrada a una flota real, "
                       "donde fallan unos 0,9 de cada 1.000 discos al mes (un disco medio: 0,09 %).")
            with st.expander("Variables que ha calculado la app"):
                st.dataframe(disco[columnas].T.rename(columns = {0: "valor"}).astype(str))
