"""Dashboard de mantenimiento predictivo e integración de órdenes con Groq."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import streamlit as st
from groq import APIStatusError, Groq


BASE = Path(__file__).resolve().parent
FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
ESTADOS = {0: "Operación normal", 1: "Mantenimiento preventivo", 2: "Fallo crítico"}
CASOS = {
    "Operación estable": (60.0, 1.5, 300, 92.0),
    "Desgaste preventivo": (80.0, 4.5, 2000, 116.0),
    "Sobrecarga crítica": (98.0, 8.8, 4000, 146.0),
}
SYSTEM_PROMPT = """Eres el Jefe de Mantenimiento Industrial de una planta.
Responde en español, en Markdown, basándote en las lecturas y el estado suministrados.
No cambies la clasificación de ML ni inventes mediciones, causas confirmadas,
especificaciones del fabricante, repuestos o intervenciones ya realizadas.
No conocemos límites nominales, rangos permitidos ni umbrales de diseño del equipo.
Nunca afirmes que una lectura supera límites del fabricante o una presión nominal.
Justifica la prioridad por la clase de ML y las lecturas observadas; indica que deben
contrastarse con el manual del equipo durante la inspección.
Presenta las causas como hipótesis que requieren inspección.
Para estado 0 redacta únicamente un párrafo breve de máximo 80 palabras y 3 frases
de monitoreo preventivo: no incluyas folio, listas, acciones técnicas ni orden de trabajo.
Para estado 1 o 2 incluye: Folio (usa exactamente el proporcionado), Diagnóstico,
exactamente 3 Acciones Técnicas numeradas y Equipo de Seguridad (EPP).
Para estado 1 indica revisión programada por personal autorizado.
Para estado 2 exige en la primera acción un paro seguro según el procedimiento de la
planta, bloqueo y etiquetado (LOTO), aislamiento de energías y verificación de energía
cero por personal autorizado antes de intervenir; indica despresurización controlada
cuando corresponda y no reiniciar hasta autorización técnica.
El EPP debe adecuarse al riesgo y al procedimiento de la planta; no sustituye LOTO.
No sugieras tocar maquinaria en movimiento ni intervenir circuitos energizados.
"""


@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE / "modelo_mantenimiento.pkl")


def generar_documento(api_key, estado, lecturas, folio):
    """Consulta el catálogo real y prueba únicamente candidatos activos de texto."""
    with Groq(api_key=api_key, timeout=25.0, max_retries=0) as client:
        descartados = ("whisper", "guard", "tts", "playai", "embed", "orpheus", "audio")
        candidatos = [
            m.id for m in client.models.list().data
            if getattr(m, "active", True) is not False
            and not any(palabra in m.id.lower() for palabra in descartados)
        ]
        def prioridad(nombre):
            nombre = nombre.lower()
            for posicion, familia in enumerate(("llama", "gpt-oss", "qwen", "gemma")):
                if familia in nombre:
                    return posicion, nombre
            return 4, nombre

        candidatos.sort(key=prioridad)
        if not candidatos:
            raise RuntimeError("No hay modelos de chat disponibles para esta cuenta.")
        formato = (
            "Devuelve solo un párrafo de máximo 80 palabras, sin folio, títulos ni listas."
            if estado == 0 else
            "Devuelve una orden Markdown con los encabezados Folio, Diagnóstico, "
            "3 Acciones Técnicas (exactamente tres puntos numerados) y Equipo de Seguridad (EPP)."
        )
        mensaje = (
            f"Estado ML: {estado} ({ESTADOS[estado]}). Folio: {folio}.\n"
            f"Temperatura: {lecturas[0]} °C; vibración: {lecturas[1]} mm/s; "
            f"horas de operación: {lecturas[2]} h; presión: {lecturas[3]} PSI.\n"
            f"Genera el dictamen u orden que corresponde a este estado. {formato} "
            "No se proporcionaron límites nominales del fabricante; no inventes umbrales."
        )
        for modelo_id in candidatos:
            try:
                respuesta = client.chat.completions.create(
                    model=modelo_id,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": mensaje},
                    ],
                    temperature=0.2,
                    max_completion_tokens=1600,
                )
            except APIStatusError as exc:
                # Un modelo activo puede no admitir chat o estar restringido.
                # Las fallas de autenticación y cuota salen al manejador de la interfaz.
                if exc.status_code in (400, 403, 404):
                    continue
                raise
            contenido = respuesta.choices[0].message.content
            if contenido and contenido.strip():
                return contenido.strip(), modelo_id
        raise RuntimeError("Los modelos activos no ofrecieron una respuesta de chat disponible.")


def aplicar_caso():
    valores = CASOS.get(st.session_state["caso"])
    if valores:
        for clave, valor in zip(FEATURES, valores):
            st.session_state[clave] = valor


def main():
    st.set_page_config(page_title="Mantenimiento predictivo | Challenge ML", page_icon="⚙️", layout="wide")
    st.title("⚙️ Mantenimiento predictivo industrial")
    st.caption("Challenge Lab · Sensores → Random Forest → Orden de trabajo con Groq")
    st.info("Simulación académica con datos sintéticos. La salida requiere revisión técnica antes de cualquier uso real.")

    try:
        modelo = cargar_modelo()
    except FileNotFoundError:
        st.error("Falta modelo_mantenimiento.pkl. Ejecuta entrenar.py antes de iniciar la app.")
        st.stop()
    except Exception:
        st.error("No se pudo cargar el modelo. Reentrena con las versiones de requirements.txt.")
        st.stop()

    for clave, valor in zip(FEATURES, CASOS["Operación estable"]):
        st.session_state.setdefault(clave, valor)
    with st.sidebar:
        st.header("Lecturas de sensores")
        st.selectbox("Caso de prueba", ["Personalizado", *CASOS], key="caso", on_change=aplicar_caso)
        temperatura = st.number_input("Temperatura (°C)", min_value=0.0, max_value=200.0, step=0.5, key=FEATURES[0])
        vibracion = st.number_input("Vibración (mm/s)", min_value=0.0, max_value=30.0, step=0.1, key=FEATURES[1])
        horas = st.number_input("Horas de operación", min_value=0, max_value=100000, step=50, key=FEATURES[2])
        presion = st.number_input("Presión (PSI)", min_value=0.0, max_value=300.0, step=0.5, key=FEATURES[3])
        st.caption("Los casos precargan las cuatro lecturas; también puedes modificarlas manualmente.")

    lecturas = (temperatura, vibracion, horas, presion)
    entrada = pd.DataFrame([lecturas], columns=FEATURES)
    try:
        estado = int(modelo.predict(entrada)[0])
        probabilidades = modelo.predict_proba(entrada)[0]
        probabilidad = float(probabilidades[list(modelo.classes_).index(estado)])
        if estado not in ESTADOS:
            raise ValueError("Estado desconocido")
    except Exception:
        st.error("No se pudo evaluar la lectura. Comprueba el modelo y sus cuatro variables.")
        st.stop()

    for columna, etiqueta, valor in zip(
        st.columns(4),
        ["Temperatura", "Vibración", "Operación", "Presión"],
        [f"{temperatura:.1f} °C", f"{vibracion:.1f} mm/s", f"{horas} h", f"{presion:.1f} PSI"],
    ):
        columna.metric(etiqueta, valor)

    st.subheader("Diagnóstico del modelo")
    alerta = {0: st.success, 1: st.warning, 2: st.error}[estado]
    alerta(f"Estado {estado} · {ESTADOS[estado]} · Probabilidad del modelo: {probabilidad:.1%}")
    if estado == 2:
        st.error("Prioridad urgente: solicitar paro seguro y evaluación por personal autorizado según el procedimiento de la planta.")
    st.caption("La probabilidad es una estimación del clasificador sobre estos datos; no representa una garantía de seguridad.")
    with st.expander("Ver probabilidades de los tres estados"):
        st.dataframe(pd.DataFrame({
            "Estado": [ESTADOS[int(c)] for c in modelo.classes_],
            "Probabilidad (%)": [round(float(p) * 100, 2) for p in probabilidades],
        }), hide_index=True, width="stretch")

    # Evita que una orden anterior se muestre bajo nuevas lecturas.
    firma = (*lecturas, SYSTEM_PROMPT)
    if st.session_state.get("firma") != firma:
        st.session_state["firma"] = firma
        st.session_state.pop("documento", None)
        st.session_state.pop("modelo_groq", None)

    st.subheader("Dictamen y orden de trabajo")
    try:
        api_key = st.secrets["GROQ_API_KEY"]
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Clave vacía")
        api_key = api_key.strip()
    except Exception:
        api_key = None
        st.warning('Falta configurar GROQ_API_KEY en .streamlit/secrets.toml o en Secrets de Streamlit Cloud. El diagnóstico de ML sigue disponible.')

    etiqueta = "Generar dictamen con Groq" if estado == 0 else "Generar orden de trabajo con Groq"
    if st.button(etiqueta, type="primary", disabled=not api_key):
        folio = f"OT-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6].upper()}"
        try:
            with st.spinner("Consultando modelos activos y generando documento…"):
                documento, modelo_id = generar_documento(api_key, estado, lecturas, folio)
            st.session_state["documento"] = documento
            st.session_state["modelo_groq"] = modelo_id
        except Exception as exc:
            codigo = getattr(exc, "status_code", None)
            if codigo == 401:
                detalle = "La API Key fue rechazada. Revisa la clave de Groq."
            elif codigo == 429:
                detalle = "Groq alcanzó el límite de peticiones o cuota. Inténtalo más tarde."
            else:
                detalle = "Groq no está disponible o no pudo generar el documento. Puedes reintentarlo."
            st.warning(f"{detalle} El diagnóstico de ML permanece visible.")

    if st.session_state.get("documento"):
        st.caption(f"Generado por Groq · Modelo activo: {st.session_state['modelo_groq']}")
        st.markdown(st.session_state["documento"])
        st.download_button("Descargar documento Markdown", st.session_state["documento"],
                           file_name=f"mantenimiento_estado_{estado}.md", mime="text/markdown")


if __name__ == "__main__":
    main()
